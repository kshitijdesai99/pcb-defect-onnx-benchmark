"""Manufacturing inspection metrics: Escape Rate (FNR), Overkill Rate (FPR), and root-cause F1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from pcb_inspect import DEFECT_CLASSES


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


@dataclass
class OperatingPointMetrics:
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    escape_rate: float  # False Negative Rate = FN / (TP + FN) — missed defects
    overkill_rate: float  # False Positive Rate = FP / (FP + TN) — false rejects
    defect_recall: float  # 1 - escape_rate
    defect_precision: float
    binary_f1: float
    expected_cost: float  # escape_cost * FN + overkill_cost * FP (normalized per 1000 tiles)


def evaluate_operating_point(
    y_true: np.ndarray,
    p_defect: np.ndarray,
    threshold: float,
    escape_cost: float = 20.0,
    overkill_cost: float = 1.0,
) -> OperatingPointMetrics:
    """Compute binary pass/fail manufacturing inspection metrics at a decision threshold."""
    y_bin = (y_true > 0).astype(np.int32)
    y_pred = (p_defect >= threshold).astype(np.int32)

    tp = int(np.sum((y_bin == 1) & (y_pred == 1)))
    fn = int(np.sum((y_bin == 1) & (y_pred == 0)))
    fp = int(np.sum((y_bin == 0) & (y_pred == 1)))
    tn = int(np.sum((y_bin == 0) & (y_pred == 0)))

    escape_rate = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    overkill_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    bin_f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    n_total = max(1, len(y_bin))
    expected_cost = (escape_cost * fn + overkill_cost * fp) * (1000.0 / n_total)

    return OperatingPointMetrics(
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        escape_rate=float(escape_rate),
        overkill_rate=float(overkill_rate),
        defect_recall=float(recall),
        defect_precision=float(precision),
        binary_f1=float(bin_f1),
        expected_cost=float(expected_cost),
    )


def select_operating_thresholds(
    y_val: np.ndarray,
    p_defect_val: np.ndarray,
    escape_cost: float = 20.0,
    overkill_cost: float = 1.0,
    target_max_escape_rate: float = 0.01,
) -> dict[str, float]:
    """Select frozen operating thresholds strictly on validation data (never test).

    Returns:
        - `cost_optimal`: minimizes `escape_cost * FN + overkill_cost * FP` (default 20:1)
        - `sla_escape_1pct`: minimum overkill rate achieving <= target_max_escape_rate
        - `default_050`: standard 0.50 reference threshold
    """
    grid = np.concatenate(
        [
            np.linspace(0.001, 0.05, 50),
            np.linspace(0.05, 0.95, 181),
            np.linspace(0.95, 0.999, 50),
        ]
    )
    grid = np.unique(grid)

    best_cost = float("inf")
    best_cost_thr = 0.5

    best_sla_overkill = float("inf")
    best_sla_thr = float(grid[0])
    found_sla = False

    for thr in grid:
        m = evaluate_operating_point(
            y_val,
            p_defect_val,
            threshold=float(thr),
            escape_cost=escape_cost,
            overkill_cost=overkill_cost,
        )
        if m.expected_cost < best_cost:
            best_cost = m.expected_cost
            best_cost_thr = float(thr)
        if m.escape_rate <= target_max_escape_rate:
            found_sla = True
            if m.overkill_rate <= best_sla_overkill:
                best_sla_overkill = m.overkill_rate
                best_sla_thr = float(thr)

    if not found_sla:
        best_sla_thr = float(grid[0])

    return {
        "cost_optimal": best_cost_thr,
        "sla_escape_1pct": best_sla_thr,
        "default_050": 0.50,
    }


def compute_full_report(
    y_true: np.ndarray,
    logits: np.ndarray,
    thresholds: dict[str, float],
    escape_cost: float = 20.0,
    overkill_cost: float = 1.0,
) -> dict[str, Any]:
    """Compute complete manufacturing + multi-class defect inspection metrics."""
    probs = softmax(logits)
    p_defect = 1.0 - probs[:, 0]
    y_bin = (y_true > 0).astype(np.int32)
    y_pred_cls = np.argmax(probs, axis=1)

    roc_auc = float(roc_auc_score(y_bin, p_defect))
    pr_auc = float(average_precision_score(y_bin, p_defect))
    accuracy = float(np.mean(y_pred_cls == y_true))
    macro_f1_all = float(f1_score(y_true, y_pred_cls, average="macro", zero_division=0))

    # Defect-only classification F1 across classes 1..6
    prec, rec, f1_arr, support = precision_recall_fscore_support(
        y_true,
        y_pred_cls,
        labels=list(range(len(DEFECT_CLASSES))),
        zero_division=0,
    )
    defect_macro_f1 = float(np.mean(f1_arr[1:]))
    per_class = {
        DEFECT_CLASSES[i]: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1_arr[i]),
            "support": int(support[i]),
        }
        for i in range(len(DEFECT_CLASSES))
    }

    op_points = {
        name: asdict(
            evaluate_operating_point(
                y_true,
                p_defect,
                threshold=thr,
                escape_cost=escape_cost,
                overkill_cost=overkill_cost,
            )
        )
        for name, thr in thresholds.items()
    }

    # Curve points for Escape vs. Overkill Pareto plotting
    curve_thresholds = np.concatenate(
        [np.geomspace(1e-4, 0.1, 40), np.linspace(0.1, 0.99, 60)]
    )
    curve = []
    for thr in np.unique(curve_thresholds):
        m = evaluate_operating_point(y_true, p_defect, float(thr), escape_cost, overkill_cost)
        curve.append(
            {
                "threshold": m.threshold,
                "escape_rate": m.escape_rate,
                "overkill_rate": m.overkill_rate,
            }
        )

    cm = confusion_matrix(
        y_true, y_pred_cls, labels=list(range(len(DEFECT_CLASSES)))
    ).tolist()

    return {
        "n_tiles": len(y_true),
        "n_defective_tiles": int(np.sum(y_bin == 1)),
        "n_ok_tiles": int(np.sum(y_bin == 0)),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": accuracy,
        "macro_f1_all": macro_f1_all,
        "defect_macro_f1": defect_macro_f1,
        "operating_points": op_points,
        "per_class": per_class,
        "confusion_matrix": cm,
        "pareto_curve": curve,
    }
