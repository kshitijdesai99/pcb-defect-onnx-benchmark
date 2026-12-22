"""Full-image 4-rotation PCB defect CNN: preprocessing, training, and FP32 ONNX export."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from pcb_inspect.data import (
    BoardRecord,
    extract_tiles,
    parse_deeppcb_manifest,
    split_boards_leak_free,
)


def board_images_to_tensor(temp_img: np.ndarray, test_img: np.ndarray) -> np.ndarray:
    """Convert aligned 640x640 grayscale board pair into 4x160x160 float32 input.

    Channels: [reference, inspected, signed_diff (ref - test), abs_diff (|ref - test|)],
    downsampled 4x by 4x4 block averaging so each 10x10 grid cell spans 16x16 pixels.
    """
    a = (temp_img > 127).astype(np.float32)
    b = (test_img > 127).astype(np.float32)
    stacked = np.stack([a, b, a - b, np.abs(a - b)], axis=0)
    return stacked.reshape(4, 160, 4, 160, 4).mean(axis=(2, 4)).astype(np.float32)


def board_to_four_views(temp_img: np.ndarray, test_img: np.ndarray) -> np.ndarray:
    """Create 4 rotated views (0, 90, 180, 270 deg) -> shape (4, 4, 160, 160)."""
    x = board_images_to_tensor(temp_img, test_img)
    return np.stack([np.rot90(x, k, (1, 2)) for k in range(4)], axis=0).astype(np.float32)


def load_board_pair(board: BoardRecord) -> tuple[np.ndarray, np.ndarray]:
    temp_img = np.asarray(Image.open(board.temp_path).convert("L"), dtype=np.uint8)
    test_img = np.asarray(Image.open(board.test_path).convert("L"), dtype=np.uint8)
    return temp_img, test_img


def build_full_image_cnn() -> nn.Sequential:
    """5-block fully convolutional detector scoring every pixel, then MaxPool2d(16) -> 10x10 grid."""
    layers: list[nn.Module] = []
    for i in range(5):
        layers.extend(
            [
                nn.Conv2d(4 if i == 0 else 16, 16, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(),
            ]
        )
    return nn.Sequential(*layers, nn.Conv2d(16, 1, kernel_size=1), nn.MaxPool2d(16))


def _prepare_split(boards: list[BoardRecord]) -> tuple[torch.Tensor, torch.Tensor]:
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for board in boards:
        temp_img, test_img = load_board_pair(board)
        xs.append(board_images_to_tensor(temp_img, test_img))
        tiles = extract_tiles([board])
        ys.append((tiles.labels > 0).astype(np.float32).reshape(1, 10, 10))
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))


def train_and_export(
    raw_dir: str = "data/raw/DeepPCB",
    output_onnx: Path = Path("artifacts/context_cnn.onnx"),
    epochs: int = 24,
    seed: int = 42,
) -> Path:
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    trainval = parse_deeppcb_manifest(raw_dir, "trainval.txt")
    train_boards, _val_boards, _ = split_boards_leak_free(trainval, [], val_ratio=0.15, seed=seed)
    x_train, y_train = _prepare_split(train_boards)
    x_train, y_train = x_train.to(device), y_train.to(device)

    net = build_full_image_cnn().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0002)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0], device=device))

    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = 0.0
        for idx in torch.randperm(len(x_train)).split(16):
            a, b = x_train[idx], y_train[idx]
            rot = int(torch.randint(4, ()).item())
            if torch.rand(()) < 0.5:
                a, b = a.flip(2), b.flip(2)
            optimizer.zero_grad()
            loss = loss_fn(net(torch.rot90(a, rot, (2, 3))), torch.rot90(b, rot, (2, 3)))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        scheduler.step()
        print(f"Epoch {epoch:02d}/{epochs} | loss={total_loss:.4f}")

    output_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        net.cpu().eval(),
        torch.zeros(4, 4, 160, 160),
        str(output_onnx),
        input_names=["views"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,
    )
    print(f"Exported FP32 full-image CNN -> {output_onnx}")
    return output_onnx


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export the full-image PCB CNN.")
    parser.add_argument("--raw-dir", default="data/raw/DeepPCB")
    parser.add_argument("--output", type=Path, default=Path("artifacts/context_cnn.onnx"))
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    train_and_export(raw_dir=args.raw_dir, output_onnx=args.output, epochs=args.epochs)


if __name__ == "__main__":
    main()
