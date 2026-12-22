"""Tests for leak-free board splitting, tile labeling, and golden-die tensor construction."""

from pathlib import Path

import numpy as np

from pcb_inspect.data import (
    BoardRecord,
    DefectBox,
    build_golden_die_tensor,
    label_tile_from_boxes,
    split_boards_leak_free,
)


def _dummy_board(board_id: str, group_id: str) -> BoardRecord:
    return BoardRecord(
        board_id=board_id,
        group_id=group_id,
        temp_path=Path(f"{board_id}_temp.jpg"),
        test_path=Path(f"{board_id}_test.jpg"),
        boxes=(),
    )


def test_split_boards_is_leak_free_and_stratified() -> None:
    trainval = [
        _dummy_board(f"g1_{i}", "group1") for i in range(20)
    ] + [
        _dummy_board(f"g2_{i}", "group2") for i in range(20)
    ]
    test = [_dummy_board(f"test_{i}", "group3") for i in range(10)]

    train_b, val_b, test_b = split_boards_leak_free(trainval, test, val_ratio=0.15, seed=42)
    train_ids = {b.board_id for b in train_b}
    val_ids = {b.board_id for b in val_b}
    test_ids = {b.board_id for b in test_b}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_b) + len(val_b) == len(trainval)
    assert {b.group_id for b in val_b} == {"group1", "group2"}


def test_label_tile_from_boxes_uses_largest_overlap() -> None:
    boxes = (
        DefectBox(x1=0, y1=0, x2=10, y2=10, class_id=2),  # area 100
        DefectBox(x1=20, y1=20, x2=50, y2=50, class_id=5),  # area 900
    )
    assert label_tile_from_boxes(0, 0, 64, boxes, min_box_overlap_ratio=0.50) == 5
    # Outside box area -> OK (0)
    assert label_tile_from_boxes(128, 128, 64, boxes, min_box_overlap_ratio=0.50) == 0


def test_golden_die_tensor_shape_and_bounds() -> None:
    rng = np.random.default_rng(7)
    temp = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    test = temp.copy()
    test[10:20, 10:20] = 255 - test[10:20, 10:20]

    clean = build_golden_die_tensor(temp, test, augment=False, optical_stress=False)
    assert clean.shape == (3, 64, 64)
    assert clean.dtype == np.float32
    assert 0.0 <= clean.min() and clean.max() <= 1.0
    assert np.allclose(clean[2], np.clip(0.5 * (clean[1] - clean[0]) + 0.5, 0.0, 1.0))

    stressed = build_golden_die_tensor(temp, test, rng=rng, optical_stress=True)
    assert stressed.shape == (3, 64, 64)
    assert 0.0 <= stressed.min() and stressed.max() <= 1.0
