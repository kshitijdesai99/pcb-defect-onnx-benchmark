"""Tests for the shipped 4-rotation full-image PCB CNN (FP32 and Static INT8)."""

from pathlib import Path

import numpy as np

from pcb_inspect.benchmark import (
    FP32_MODEL,
    INT8_QDQ_MODEL,
    INT8_QOP_MODEL,
    board_images_to_views,
    make_session,
    score_views,
)


def test_full_image_rotation_equivariance() -> None:
    ref = np.zeros((640, 640), dtype=np.uint8)
    inspected = np.zeros((640, 640), dtype=np.uint8)
    inspected[80:105, 330:350] = 255

    sess = make_session(FP32_MODEL, threads=2)
    original = score_views(sess, board_images_to_views(ref, inspected))
    rotated = score_views(sess, board_images_to_views(np.rot90(ref), np.rot90(inspected)))

    assert original.shape == (10, 10)
    assert np.isfinite(original).all() and np.ptp(original) > 0
    np.testing.assert_allclose(rotated, np.rot90(original), atol=1e-4)


def test_shipped_int8_models_smaller_and_valid() -> None:
    ref = np.zeros((640, 640), dtype=np.uint8)
    inspected = np.zeros((640, 640), dtype=np.uint8)
    inspected[200:230, 200:230] = 255
    views = board_images_to_views(ref, inspected)

    fp32_size = Path(FP32_MODEL).stat().st_size
    fp32_grid = score_views(make_session(FP32_MODEL, threads=2), views)

    for int8_path in (INT8_QOP_MODEL, INT8_QDQ_MODEL):
        assert int8_path.stat().st_size < fp32_size
        int8_grid = score_views(make_session(int8_path, threads=2), views)
        assert int8_grid.shape == (10, 10)
        assert np.isfinite(int8_grid).all()
        # Top-scoring cell matches FP32
        assert np.argmax(int8_grid) == np.argmax(fp32_grid)
