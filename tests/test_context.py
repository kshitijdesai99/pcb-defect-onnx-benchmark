"""Exercise the shipped four-view model without downloading DeepPCB."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import precision_experiment

    return precision_experiment


def test_rotation_alignment(study, monkeypatch):
    image = np.zeros((640, 640), dtype=np.uint8)
    image[80:105, 330:350] = 255
    monkeypatch.setattr(study, "extract_tiles", lambda boards: boards[0])

    def scores(x):
        pair = SimpleNamespace(temp_tiles=study.grid(np.zeros_like(x)), test_tiles=study.grid(x))
        return study.predict([pair], ["cnn"]).reshape(10, 10)

    original = scores(image)
    assert np.isfinite(original).all() and np.ptp(original) > 0
    np.testing.assert_allclose(scores(np.rot90(image)), np.rot90(original), atol=1e-5)


def test_calibration_includes_cutoff_and_counts_reviews(study):
    labels = np.zeros((200, 1))
    labels[:100] = 1
    scores = np.arange(200, dtype=float)
    result = study.calibrated(labels, scores)
    assert result["cut"] == 1
    assert result["recall"] == 0.99
    assert result["boards_flagged"] == 2
    assert result["boards_with_true_alert"] == 1
