"""Training entrypoint for PCBInspectNet on DeepPCB with leak-free board splits."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pcb_inspect.config import Config, load_config
from pcb_inspect.data import (
    TileDatasetArray,
    build_golden_die_tensor,
    extract_tiles,
    parse_deeppcb_manifest,
    split_boards_leak_free,
)
from pcb_inspect.metrics import compute_full_report, select_operating_thresholds, softmax
from pcb_inspect.model import PCBInspectNet, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class BalancedTrainTileDataset(Dataset):
    """Epoch-resampled training dataset keeping 100% of defect tiles + sampled OK tiles."""

    def __init__(
        self,
        tiles: TileDatasetArray,
        neg_pos_ratio: float = 3.0,
        max_jitter_px: int = 2,
        gain_range: tuple[float, float] = (0.88, 1.12),
        noise_std: float = 0.02,
        seed: int = 42,
    ) -> None:
        self.tiles = tiles
        self.pos_idx = np.where(tiles.labels > 0)[0]
        self.neg_idx = np.where(tiles.labels == 0)[0]
        self.neg_pos_ratio = neg_pos_ratio
        self.max_jitter_px = max_jitter_px
        self.gain_range = gain_range
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)
        self.active_indices = np.array([], dtype=np.int64)
        self.resample_epoch()

    def resample_epoch(self) -> None:
        n_neg = min(len(self.neg_idx), round(len(self.pos_idx) * self.neg_pos_ratio))
        sampled_neg = self.rng.choice(self.neg_idx, size=n_neg, replace=False)
        combined = np.concatenate([self.pos_idx, sampled_neg])
        self.rng.shuffle(combined)
        self.active_indices = combined

    def __len__(self) -> int:
        return len(self.active_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        real_idx = int(self.active_indices[idx])
        x = build_golden_die_tensor(
            self.tiles.temp_tiles[real_idx],
            self.tiles.test_tiles[real_idx],
            rng=self.rng,
            augment=True,
            optical_stress=False,
            max_jitter_px=self.max_jitter_px,
            gain_range=self.gain_range,
            noise_std=self.noise_std,
        )
        y = int(self.tiles.labels[real_idx])
        return torch.from_numpy(x), y


class EvalTileDataset(Dataset):
    """Deterministic full-tile evaluation dataset (zero subsampling)."""

    def __init__(self, tiles: TileDatasetArray) -> None:
        self.tiles = tiles

    def __len__(self) -> int:
        return len(self.tiles.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        x = build_golden_die_tensor(
            self.tiles.temp_tiles[idx],
            self.tiles.test_tiles[idx],
            rng=None,
            augment=False,
            optical_stress=False,
        )
        return torch.from_numpy(x), int(self.tiles.labels[idx])


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: list[np.ndarray] = []
    labels_list: list[np.ndarray] = []
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        out = model(x_batch).cpu().numpy()
        logits_list.append(out)
        labels_list.append(y_batch.numpy())
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def train_model(cfg: Config) -> dict:
    seed_everything(cfg.seed)
    device = resolve_device()
    out_dir = Path(cfg.artifacts.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    trainval_boards = parse_deeppcb_manifest(cfg.data.raw_dir, "trainval.txt")
    test_boards = parse_deeppcb_manifest(cfg.data.raw_dir, "test.txt")
    train_boards, val_boards, _ = split_boards_leak_free(
        trainval_boards,
        test_boards,
        val_ratio=cfg.data.val_board_ratio,
        seed=cfg.seed,
    )
    print(
        f"Board-level split (leak-free): train={len(train_boards)}, "
        f"val={len(val_boards)}, held-out test={len(test_boards)}"
    )

    train_tiles = extract_tiles(
        train_boards,
        tile_size=cfg.data.tile_size,
        stride=cfg.data.stride,
        min_box_overlap_ratio=cfg.data.min_box_overlap_ratio,
    )
    val_tiles = extract_tiles(
        val_boards,
        tile_size=cfg.data.tile_size,
        stride=cfg.data.stride,
        min_box_overlap_ratio=cfg.data.min_box_overlap_ratio,
    )
    print(
        f"Extracted tiles: train={len(train_tiles.labels)} "
        f"(defective={int(np.sum(train_tiles.labels > 0))}), "
        f"val={len(val_tiles.labels)} "
        f"(defective={int(np.sum(val_tiles.labels > 0))})"
    )

    train_ds = BalancedTrainTileDataset(
        train_tiles,
        neg_pos_ratio=cfg.data.train_neg_pos_ratio,
        max_jitter_px=cfg.data.max_alignment_jitter_px,
        gain_range=cfg.data.illumination_gain_range,
        noise_std=cfg.data.gaussian_noise_std,
        seed=cfg.seed,
    )
    val_ds = EvalTileDataset(val_tiles)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=cfg.train.num_workers,
    )

    model = PCBInspectNet(
        base_channels=cfg.model.base_channels,
        num_classes=cfg.model.num_classes,
        dropout=cfg.model.dropout,
    ).to(device)
    n_params = count_parameters(model)
    print(f"Model: PCBInspectNet ({n_params:,} params) on device={device}")

    # Weight defect classes higher than OK to penalize missed defects (escapes)
    class_weights = torch.tensor(
        [1.0] + [2.5] * (cfg.model.num_classes - 1),
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg.train.epochs,
        eta_min=cfg.train.lr * 0.02,
    )

    best_score = -1.0
    best_state = None
    history: list[dict] = []

    for epoch in range(1, cfg.train.epochs + 1):
        train_ds.resample_epoch()
        model.train()
        running_loss = 0.0
        n_samples = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            bs = x_batch.size(0)
            running_loss += float(loss.item()) * bs
            n_samples += bs

        scheduler.step()
        train_loss = running_loss / max(1, n_samples)

        val_logits, val_y = predict_logits(model, val_loader, device)
        val_probs = softmax(val_logits)
        val_p_defect = 1.0 - val_probs[:, 0]
        val_thresholds = select_operating_thresholds(
            val_y,
            val_p_defect,
            escape_cost=cfg.train.escape_cost_weight,
            overkill_cost=cfg.train.overkill_cost_weight,
            target_max_escape_rate=cfg.train.target_max_escape_rate,
        )
        val_report = compute_full_report(
            val_y,
            val_logits,
            thresholds=val_thresholds,
            escape_cost=cfg.train.escape_cost_weight,
            overkill_cost=cfg.train.overkill_cost_weight,
        )

        # Selection metric: combine PR-AUC and 6-class defect macro F1
        score = 0.5 * val_report["pr_auc"] + 0.5 * val_report["defect_macro_f1"]
        op_cost = val_report["operating_points"]["cost_optimal"]
        record = {
            "epoch": epoch,
            "lr": float(scheduler.get_last_lr()[0]),
            "train_loss": train_loss,
            "val_roc_auc": val_report["roc_auc"],
            "val_pr_auc": val_report["pr_auc"],
            "val_defect_macro_f1": val_report["defect_macro_f1"],
            "val_escape_rate_cost_opt": op_cost["escape_rate"],
            "val_overkill_rate_cost_opt": op_cost["overkill_rate"],
            "selection_score": score,
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{cfg.train.epochs} | loss={train_loss:.4f} | "
            f"val PR-AUC={val_report['pr_auc']:.4f} | defect-F1={val_report['defect_macro_f1']:.4f} | "
            f"escape={op_cost['escape_rate']*100:.2f}% | overkill={op_cost['overkill_rate']*100:.2f}%"
        )

        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    # Recompute final frozen validation thresholds on best checkpoint
    val_logits, val_y = predict_logits(model, val_loader, device)
    val_probs = softmax(val_logits)
    frozen_thresholds = select_operating_thresholds(
        val_y,
        1.0 - val_probs[:, 0],
        escape_cost=cfg.train.escape_cost_weight,
        overkill_cost=cfg.train.overkill_cost_weight,
        target_max_escape_rate=cfg.train.target_max_escape_rate,
    )
    final_val_report = compute_full_report(
        val_y,
        val_logits,
        thresholds=frozen_thresholds,
        escape_cost=cfg.train.escape_cost_weight,
        overkill_cost=cfg.train.overkill_cost_weight,
    )

    ckpt_path = out_dir / "best_model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "model_config": {
                "base_channels": cfg.model.base_channels,
                "num_classes": cfg.model.num_classes,
                "dropout": cfg.model.dropout,
            },
            "tile_size": cfg.data.tile_size,
            "n_params": n_params,
            "thresholds": frozen_thresholds,
        },
        ckpt_path,
    )

    (out_dir / "thresholds.json").write_text(json.dumps(frozen_thresholds, indent=2))
    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))

    summary = {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "device": str(device),
        "n_params": n_params,
        "best_selection_score": best_score,
        "frozen_thresholds": frozen_thresholds,
        "val_metrics": {
            "roc_auc": final_val_report["roc_auc"],
            "pr_auc": final_val_report["pr_auc"],
            "accuracy": final_val_report["accuracy"],
            "defect_macro_f1": final_val_report["defect_macro_f1"],
            "operating_points": final_val_report["operating_points"],
        },
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved best checkpoint to {ckpt_path} in {summary['train_seconds']}s.")
    print(f"Frozen validation thresholds: {frozen_thresholds}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PCBInspectNet on DeepPCB.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_model(cfg)


if __name__ == "__main__":
    main()
