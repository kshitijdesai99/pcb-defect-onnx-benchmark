"""DeepPCB dataset loading, leak-free board-level splits, and golden-die tiling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class DefectBox:
    x1: int
    y1: int
    x2: int
    y2: int
    class_id: int  # 1..6


@dataclass(frozen=True)
class BoardRecord:
    board_id: str
    group_id: str
    temp_path: Path
    test_path: Path
    boxes: tuple[DefectBox, ...]


@dataclass
class TileDatasetArray:
    """In-memory uint8 tile pairs + labels for fast training and evaluation."""

    temp_tiles: np.ndarray  # (N, H, W) uint8
    test_tiles: np.ndarray  # (N, H, W) uint8
    labels: np.ndarray  # (N,) int64 in 0..6
    board_ids: list[str]
    tile_coords: np.ndarray  # (N, 2) int32 (y, x)


def parse_deeppcb_manifest(raw_dir: str | Path, split_file: str) -> list[BoardRecord]:
    """Parse DeepPCB trainval.txt or test.txt into BoardRecord entries."""
    pcb_root = Path(raw_dir) / "PCBData"
    manifest = pcb_root / split_file
    if not manifest.exists():
        raise FileNotFoundError(
            f"DeepPCB manifest not found at {manifest}. "
            "Run `python scripts/download_deeppcb.py` first."
        )

    records: list[BoardRecord] = []
    for line in manifest.read_text().strip().splitlines():
        line = line.strip()
        if not line:
            continue
        img_rel, ann_rel = line.split()
        img_stem = Path(img_rel).with_suffix("")
        temp_path = pcb_root / f"{img_stem}_temp.jpg"
        test_path = pcb_root / f"{img_stem}_test.jpg"
        ann_path = pcb_root / ann_rel
        group_id = Path(img_rel).parts[0]
        board_id = img_stem.name

        boxes: list[DefectBox] = []
        if ann_path.exists():
            for al in ann_path.read_text().strip().splitlines():
                al = al.strip()
                if not al:
                    continue
                x1, y1, x2, y2, cls_id = map(int, al.split())
                boxes.append(DefectBox(x1=x1, y1=y1, x2=x2, y2=y2, class_id=cls_id))

        records.append(
            BoardRecord(
                board_id=board_id,
                group_id=group_id,
                temp_path=temp_path,
                test_path=test_path,
                boxes=tuple(boxes),
            )
        )
    return records


def split_boards_leak_free(
    trainval_boards: list[BoardRecord],
    test_boards: list[BoardRecord],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[BoardRecord], list[BoardRecord], list[BoardRecord]]:
    """Split trainval boards into train/val stratified by PCB group with zero board leakage."""
    rng = np.random.default_rng(seed)
    by_group: dict[str, list[BoardRecord]] = defaultdict(list)
    for rec in trainval_boards:
        by_group[rec.group_id].append(rec)

    train_boards: list[BoardRecord] = []
    val_boards: list[BoardRecord] = []

    for group_id in sorted(by_group.keys()):
        group_recs = sorted(by_group[group_id], key=lambda r: r.board_id)
        idx = np.arange(len(group_recs))
        rng.shuffle(idx)
        n_val = max(1, round(len(group_recs) * val_ratio))
        val_idx = set(idx[:n_val].tolist())
        for i, rec in enumerate(group_recs):
            if i in val_idx:
                val_boards.append(rec)
            else:
                train_boards.append(rec)

    train_ids = {b.board_id for b in train_boards}
    val_ids = {b.board_id for b in val_boards}
    test_ids = {b.board_id for b in test_boards}
    assert train_ids.isdisjoint(val_ids), "Board leakage detected between train and val!"
    assert train_ids.isdisjoint(test_ids), "Board leakage detected between train and test!"
    assert val_ids.isdisjoint(test_ids), "Board leakage detected between val and test!"

    return train_boards, val_boards, list(test_boards)


def label_tile_from_boxes(
    tx: int,
    ty: int,
    tile_size: int,
    boxes: tuple[DefectBox, ...],
    min_box_overlap_ratio: float = 0.50,
) -> int:
    """Assign tile label 0 (OK) or 1..6 if a defect center or >= min_box_overlap_ratio falls in tile.

    Using box-center / majority-overlap avoids ghost margin labels where only empty padding
    of a neighboring tile's bounding box clips across the tile boundary.
    """
    best_cls = 0
    best_area = 0
    tx2 = tx + tile_size
    ty2 = ty + tile_size
    for box in boxes:
        cx = 0.5 * (box.x1 + box.x2)
        cy = 0.5 * (box.y1 + box.y2)
        center_in_tile = (tx <= cx < tx2) and (ty <= cy < ty2)

        ix1 = max(tx, box.x1)
        iy1 = max(ty, box.y1)
        ix2 = min(tx2, box.x2)
        iy2 = min(ty2, box.y2)
        if ix2 > ix1 and iy2 > iy1:
            inter_area = (ix2 - ix1) * (iy2 - iy1)
            box_area = max(1, (box.x2 - box.x1) * (box.y2 - box.y1))
            if (center_in_tile or (inter_area / box_area) >= min_box_overlap_ratio) and inter_area > best_area:
                best_area = inter_area
                best_cls = box.class_id
    return best_cls


def extract_tiles(
    boards: list[BoardRecord],
    tile_size: int = 64,
    stride: int = 64,
    min_box_overlap_ratio: float = 0.50,
) -> TileDatasetArray:
    """Slice all (template, test) board pairs into aligned inspection tiles."""
    temp_list: list[np.ndarray] = []
    test_list: list[np.ndarray] = []
    label_list: list[int] = []
    board_id_list: list[str] = []
    coord_list: list[tuple[int, int]] = []

    for board in boards:
        temp_img = np.asarray(Image.open(board.temp_path).convert("L"), dtype=np.uint8)
        test_img = np.asarray(Image.open(board.test_path).convert("L"), dtype=np.uint8)
        h, w = temp_img.shape
        for ty in range(0, h - tile_size + 1, stride):
            for tx in range(0, w - tile_size + 1, stride):
                lbl = label_tile_from_boxes(
                    tx=tx,
                    ty=ty,
                    tile_size=tile_size,
                    boxes=board.boxes,
                    min_box_overlap_ratio=min_box_overlap_ratio,
                )
                temp_list.append(temp_img[ty : ty + tile_size, tx : tx + tile_size])
                test_list.append(test_img[ty : ty + tile_size, tx : tx + tile_size])
                label_list.append(lbl)
                board_id_list.append(board.board_id)
                coord_list.append((ty, tx))

    return TileDatasetArray(
        temp_tiles=np.stack(temp_list, axis=0),
        test_tiles=np.stack(test_list, axis=0),
        labels=np.asarray(label_list, dtype=np.int64),
        board_ids=board_id_list,
        tile_coords=np.asarray(coord_list, dtype=np.int32),
    )


def _shift_2d(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift a 2D image by (dy, dx) pixels with edge padding (no wrap-around)."""
    if dy == 0 and dx == 0:
        return img
    h, w = img.shape
    pad_y = abs(dy)
    pad_x = abs(dx)
    padded = np.pad(img, ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    y0 = pad_y - dy
    x0 = pad_x - dx
    return padded[y0 : y0 + h, x0 : x0 + w]


def build_golden_die_tensor(
    temp_u8: np.ndarray,
    test_u8: np.ndarray,
    rng: np.random.Generator | None = None,
    augment: bool = False,
    optical_stress: bool = False,
    max_jitter_px: int = 1,
    gain_range: tuple[float, float] = (0.92, 1.08),
    noise_std: float = 0.015,
) -> np.ndarray:
    """Build 3-channel [template, test, signed_diff] float32 input in [0, 1].

    Channel 2 encodes signed difference `(test - temp) * 0.5 + 0.5` so missing-copper
    defects (open, mousebite, pin-hole) and excess-copper defects (short, spur, copper)
    preserve opposite polarity while remaining in [0, 1] for clean QUInt8 quantization.
    """
    temp = temp_u8.astype(np.float32) / 255.0
    test = test_u8.astype(np.float32) / 255.0

    if augment and rng is not None:
        # Geometric symmetries preserve golden-die correspondence
        k = int(rng.integers(0, 4))
        if k:
            temp = np.rot90(temp, k)
            test = np.rot90(test, k)
        if rng.random() < 0.5:
            temp = np.fliplr(temp)
            test = np.fliplr(test)
        if rng.random() < 0.5:
            temp = np.flipud(temp)
            test = np.flipud(test)

    if (augment or optical_stress) and rng is not None and (optical_stress or rng.random() < 0.20):
        # Simulate camera stage misalignment & lighting drift (20% during train, 100% during stress)
        dy = int(rng.integers(-max_jitter_px, max_jitter_px + 1))
        dx = int(rng.integers(-max_jitter_px, max_jitter_px + 1))
        test = _shift_2d(test, dy, dx)
        gain = float(rng.uniform(gain_range[0], gain_range[1]))
        noise = rng.normal(0.0, noise_std, size=test.shape).astype(np.float32)
        test = np.clip(test * gain + noise, 0.0, 1.0)

    signed_diff = np.clip(0.5 * (test - temp) + 0.5, 0.0, 1.0)
    return np.stack([temp, test, signed_diff], axis=0).astype(np.float32)


def build_batch_tensors(
    dataset: TileDatasetArray,
    indices: np.ndarray | None = None,
    optical_stress: bool = False,
    seed: int = 42,
    max_jitter_px: int = 1,
    gain_range: tuple[float, float] = (0.92, 1.08),
    noise_std: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized (clean) or seeded (stress) batch tensor builder for ONNX Runtime eval."""
    if indices is None:
        temp_sub = dataset.temp_tiles
        test_sub = dataset.test_tiles
        labels_sub = dataset.labels
    else:
        temp_sub = dataset.temp_tiles[indices]
        test_sub = dataset.test_tiles[indices]
        labels_sub = dataset.labels[indices]

    if not optical_stress:
        temp_f = temp_sub.astype(np.float32) / 255.0
        test_f = test_sub.astype(np.float32) / 255.0
        diff_f = np.clip(0.5 * (test_f - temp_f) + 0.5, 0.0, 1.0)
        x = np.stack([temp_f, test_f, diff_f], axis=1).astype(np.float32)
        return x, labels_sub

    rng = np.random.default_rng(seed)
    tensors = [
        build_golden_die_tensor(
            temp_sub[i],
            test_sub[i],
            rng=rng,
            augment=False,
            optical_stress=True,
            max_jitter_px=max_jitter_px,
            gain_range=gain_range,
            noise_std=noise_std,
        )
        for i in range(len(labels_sub))
    ]
    return np.stack(tensors, axis=0), labels_sub
