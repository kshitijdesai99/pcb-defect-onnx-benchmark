"""Tests for manufacturing inspection metrics (escape rate, overkill rate, cost selection)."""

import numpy as np

from pcb_inspect.metrics import (
    compute_full_report,
    evaluate_operating_point,
    select_operating_thresholds,
)


def test_escape_and_overkill_rates_exact() -> None:
    # 4 defective (labels 1..4), 6 OK (label 0)
    y_true = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4], dtype=np.int64)
    # 1 OK wrongly flagged (FP=1 -> overkill 1/6), 1 defect missed (FN=1 -> escape 1/4)
    p_defect = np.array([0.05, 0.10, 0.20, 0.30, 0.40, 0.80, 0.25, 0.90, 0.95, 0.99])

    m = evaluate_operating_point(y_true, p_defect, threshold=0.50, escape_cost=20.0, overkill_cost=1.0)
    assert m.tp == 3
    assert m.fn == 1
    assert m.fp == 1
    assert m.tn == 5
    assert np.isclose(m.escape_rate, 0.25)
    assert np.isclose(m.overkill_rate, 1.0 / 6.0)
    assert np.isclose(m.expected_cost, (20.0 * 1 + 1.0 * 1) * 100.0)


def test_high_escape_cost_lowers_threshold() -> None:
    rng = np.random.default_rng(0)
    y_val = np.concatenate([np.zeros(900, dtype=np.int64), np.ones(100, dtype=np.int64)])
    p_ok = rng.beta(1.5, 8.0, size=900)
    p_def = rng.beta(6.0, 2.0, size=100)
    p_defect = np.concatenate([p_ok, p_def])

    thr_high_escape = select_operating_thresholds(y_val, p_defect, escape_cost=25.0, overkill_cost=1.0)
    thr_equal = select_operating_thresholds(y_val, p_defect, escape_cost=1.0, overkill_cost=1.0)
    assert thr_high_escape["cost_optimal"] < thr_equal["cost_optimal"]


def test_compute_full_report_structure() -> None:
    rng = np.random.default_rng(1)
    y = np.array([0] * 50 + [1, 2, 3, 4, 5, 6] * 5, dtype=np.int64)
    logits = rng.normal(0, 0.5, size=(len(y), 7)).astype(np.float32)
    for i, cls in enumerate(y):
        logits[i, cls] += 3.0

    rep = compute_full_report(y, logits, thresholds={"cost_optimal": 0.3, "default_050": 0.5})
    assert rep["n_tiles"] == len(y)
    assert rep["roc_auc"] > 0.9
    assert rep["defect_macro_f1"] > 0.7
    assert len(rep["confusion_matrix"]) == 7
    assert "cost_optimal" in rep["operating_points"]
