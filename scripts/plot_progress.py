"""Plot test checkpoints after precision_experiment.py evaluate. No cutoff fitting."""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from sklearn.metrics import precision_recall_curve

from pcb_inspect.data import extract_tiles, parse_deeppcb_manifest
from pcb_inspect.metrics import softmax

OUT = Path("reports/figures")
INK, BLUE, GREEN, GOLD = "#152e45", "#2554ad", "#00776b", "#b65418"


def first_model(data, labels):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    session = ort.InferenceSession(
        "artifacts/pcb_inspect_fp32.onnx", opts, providers=["CPUExecutionProvider"]
    )
    scores = []
    for i, board in enumerate(parse_deeppcb_manifest(str(data / "raw/DeepPCB"), "test.txt")):
        t = extract_tiles([board])
        np.testing.assert_array_equal(t.labels, labels[i * 100 : (i + 1) * 100])
        a, b = t.temp_tiles.astype("f") / 255, t.test_tiles.astype("f") / 255
        x = np.stack([a, b, (b - a) * 0.5 + 0.5], 1)
        logits = session.run(None, {session.get_inputs()[0].name: x})[0]
        scores.append(1 - softmax(logits)[:, 0])
    return np.concatenate(scores)


def measures(y, flags):
    tp = int((y & flags).sum())
    fp = int(flags.sum()) - tp
    missed = int(y.sum()) - tp
    return {
        "precision": 100 * tp / (tp + fp) if tp + fp else None,
        "recall": 100 * tp / int(y.sum()),
        "accuracy": 100 * (1 - (fp + missed) / len(y)),
        "missed": missed,
        "false_alerts": fp,
    }


def main(data):
    cache = data / "processed/precision"
    z = np.load(cache / "test.npy")
    y = z[:, 0] > 0
    fp = first_model(data, z[:, 0])
    q = z[:, 1]
    final = np.load(cache / "test_scores.npy").ravel()
    report = json.loads(Path("reports/precision_test.json").read_text())
    cuts = json.loads(Path("artifacts/thresholds.json").read_text())
    cut = cuts["cost_optimal"]
    last = report["candidate"]["cut"]
    stages = {
        "Call all clean": np.zeros_like(y),
        "Flag every cell": np.ones_like(y),
        "Run 1 · Patch model (0.50)": fp >= cuts["default_050"],
        "Run 2 · Lower cutoff (0.245)": fp >= cut,
        "Run 3 · 8-bit model (0.245)": q >= cut,
        "Run 4 · Full-image model": final >= last,
    }
    rows = {name: measures(y, flags) for name, flags in stages.items()}
    vals = list(rows.values())
    for key, row in zip(["baseline", "candidate"], vals[-2:]):
        for metric in ("missed", "false_alerts"):
            np.testing.assert_equal(row[metric], report[key][metric])
    summary = json.dumps(rows, indent=2)
    print(summary, flush=True)
    Path("reports/checkpoints.json").write_text(summary + "\n")

    draw(rows, y, fp, q, final)


def draw(rows, y, fp, q, final):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
        }
    )

    def panels():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout="constrained")
        for ax in axes:
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=7)
            ax.set_axisbelow(True)
        return fig, axes

    fig, axes = panels()
    vals = list(rows.values())
    for ax, key, title in zip(
        axes,
        ["precision", "recall"],
        ["Precision  ·  How many flags were right?", "Recall  ·  Defective cells found"],
    ):
        ax.set_title(title, loc="left", fontsize=12)
        ax.set(xlim=(0, 122), ylim=(5.6, -0.6), xticks=[0, 25, 50, 75, 100])
        ax.set_yticks(range(6), list(rows) if ax == axes[0] else [""] * 6)
        ax.grid(axis="x", color="#e2e9ee")
        for i, (v, color) in enumerate(zip(vals, ["#8293a4"] * 2 + [BLUE, BLUE, GOLD, GREEN])):
            n = v[key]
            ax.barh(i, n or 0, height=0.48, color=color)
            ax.text(
                (n or 0) + 2,
                i,
                f"{n:.2f}%" if n is not None else "Undefined (no flags)",
                va="center",
                fontsize=10,
                weight="bold" if i == 5 else "normal",
            )
    fig.savefig(OUT / "evaluation-runs.png", dpi=160)
    plt.close(fig)
    fig, axes = panels()
    for scores, label, color, style, indices in [
        (fp, "Runs 1–2 · Patch model", BLUE, "-", [2, 3]),
        (q, "Run 3 · 8-bit model", GOLD, "--", [4]),
        (final, "Run 4 · Full-image model", GREEN, "-", [5]),
    ]:
        p, r, _ = precision_recall_curve(y, scores, drop_intermediate=True)
        for ax in axes:
            ax.step(r * 100, p * 100, where="post", label=label, color=color, ls=style, lw=2)
            for i in indices:
                ax.scatter(
                    vals[i]["recall"],
                    vals[i]["precision"],
                    s=65,
                    color=color,
                    edgecolor="white",
                    zorder=4,
                )
    # Separate nearby operating points in the high-recall panel.
    offsets = [(25, -24), (25, 23), (-34, -24), (-24, -26)]
    for run, (row, offset) in enumerate(zip(vals[2:], offsets), 1):
        axes[1].annotate(
            f"Run {run}",
            (row["recall"], row["precision"]),
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
            arrowprops={"arrowstyle": "-", "color": INK, "shrinkB": 4},
        )
    for ax, title, left, bottom in zip(
        axes, ["All thresholds", "High recall · detail"], [0, 97], [0, 40]
    ):
        ax.set_title(title, loc="left")
        ax.grid(color="#e2e9ee")
        ax.set(
            xlim=(left, 100.1 if left else 102),
            ylim=(bottom, 102),
            xlabel="Recall (%)",
            ylabel="Precision (%)",
        )
        ax.scatter(99.58, 85, clip_on=False, marker="*", s=155, color=INK, label="Goal", zorder=5)
    axes[0].legend(loc="lower left", frameon=False)
    axes[1].set_xticks([97, 98, 99, 100])
    fig.savefig(OUT / "precision-recall-by-run.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
