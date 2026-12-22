"""Generate manufacturing inspection & ONNX INT8 benchmark visual plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pcb_inspect import DEFECT_CLASSES
from pcb_inspect.benchmark import infer_dataset
from pcb_inspect.config import Config, load_config
from pcb_inspect.data import build_batch_tensors, extract_tiles, parse_deeppcb_manifest
from pcb_inspect.metrics import softmax


def plot_escape_vs_overkill(results: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=160)
    styles = {
        "fp32": ("FP32 ONNX", "#1f77b4", "-", 2.4),
        "int8_qop": ("INT8 Static (QOperator)", "#d62728", "--", 2.0),
        "int8_qdq": ("INT8 Static (QDQ)", "#2ca02c", ":", 2.2),
    }

    for key, (label, color, ls, lw) in styles.items():
        if key not in results["eval_clean"]:
            continue
        curve = results["eval_clean"][key]["pareto_curve"]
        ov = [pt["overkill_rate"] * 100.0 for pt in curve]
        es = [pt["escape_rate"] * 100.0 for pt in curve]
        ax.plot(ov, es, label=label, color=color, linestyle=ls, linewidth=lw)

        op = results["eval_clean"][key]["operating_points"]["cost_optimal"]
        ax.scatter(
            [op["overkill_rate"] * 100.0],
            [op["escape_rate"] * 100.0],
            color=color,
            s=55,
            zorder=5,
            edgecolor="white",
            linewidth=1.0,
        )

    ax.axhline(1.0, color="#666666", linestyle="-.", linewidth=1.0, alpha=0.7, label="1.0% Escape SLA")
    ax.set_xlabel("False-Reject / Overkill Rate (% of OK tiles flagged)", fontsize=11)
    ax.set_ylabel("Escape Rate (% of defective tiles missed)", fontsize=11)
    ax.set_title("Manufacturing Inspection Trade-Off: Escape Rate vs. Overkill Rate (Held-Out DeepPCB)", fontsize=11.5)
    ax.set_xlim(-0.1, 6.0)
    ax.set_ylim(-0.1, 6.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_onnx_benchmark_bars(results: dict, out_path: Path) -> None:
    comp = results["comparison"]
    variants = ["fp32", "int8_qop", "int8_qdq"]
    labels = ["FP32", "INT8\n(QOperator)", "INT8\n(QDQ)"]
    colors = ["#2b5c8f", "#d95f02", "#1b9e77"]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), dpi=160)

    # 1. Single-tile Latency p50 (multi-thread & 1-thread)
    x = np.arange(len(variants))
    w = 0.36
    p50_mt = [comp[v]["latency_p50_ms"] for v in variants]
    p50_1t = [comp[v]["single_thread_p50_ms"] for v in variants]
    axes[0].bar(x - w / 2, p50_mt, width=w, color="#2b5c8f", label=f"{results['environment']['intra_op_threads']}T CPU")
    axes[0].bar(x + w / 2, p50_1t, width=w, color="#8da0cb", label="1T CPU")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("p50 Latency (ms / tile, lower is better)")
    axes[0].set_title("Single-Tile Inference Latency")
    axes[0].set_ylim(0, max(max(p50_mt), max(p50_1t)) * 1.16)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=9)
    for idx_b, val in enumerate(p50_mt):
        axes[0].text(idx_b - w / 2, val + max(p50_mt) * 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    for idx_b, val in enumerate(p50_1t):
        axes[0].text(idx_b + w / 2, val + max(p50_1t) * 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    # 2. Throughput (Boards/sec)
    boards_s = [comp[v]["throughput_boards_s"] for v in variants]
    bars = axes[1].bar(x, boards_s, color=colors, width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Throughput (640x640 Boards / sec, higher is better)")
    axes[1].set_title("Batch=32 Inspection Throughput")
    axes[1].set_ylim(0, max(boards_s) * 1.16)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, boards_s):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + max(boards_s) * 0.02, f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    # 3. Model File Size (MB)
    sizes = [comp[v]["model_size_mb"] for v in variants]
    bars = axes[2].bar(x, sizes, color=colors, width=0.55)
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_ylabel("ONNX Artifact Size (MB, lower is better)")
    axes[2].set_title("Model Footprint")
    axes[2].set_ylim(0, max(sizes) * 1.16)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, sizes):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + max(sizes) * 0.02, f"{val:.2f} MB", ha="center", va="bottom", fontsize=9)

    runtime_tag = "Docker CPU" if results["environment"].get("in_docker") else "Local CPU"
    fig.suptitle(
        f"ONNX Runtime FP32 vs. Static INT8 Benchmark ({runtime_tag}, {results['environment']['machine']})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_confusion_matrix(results: dict, out_path: Path, variant: str = "int8_qop") -> None:
    cm = np.asarray(results["eval_clean"][variant]["confusion_matrix"], dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=160)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(DEFECT_CLASSES)))
    ax.set_yticks(range(len(DEFECT_CLASSES)))
    ax.set_xticklabels(DEFECT_CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(DEFECT_CLASSES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Ground-Truth Class")
    ax.set_title(f"Row-Normalized Confusion Matrix (%) — {variant.upper()} on 50,000 Held-Out Tiles")

    for i in range(len(DEFECT_CLASSES)):
        for j in range(len(DEFECT_CLASSES)):
            val = cm_norm[i, j]
            cnt = int(cm[i, j])
            txt_color = "white" if val > 55 else "black"
            ax.text(j, i, f"{val:.1f}%\n({cnt})", ha="center", va="center", color=txt_color, fontsize=7.5)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall (%)")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_defect_gallery(cfg: Config, out_path: Path, model_path: Path) -> None:
    """Visualize one held-out test tile per defect class: Template, Tested, |Diff|, Prediction."""
    test_boards = parse_deeppcb_manifest(cfg.data.raw_dir, "test.txt")[:60]
    tiles = extract_tiles(
        test_boards,
        tile_size=cfg.data.tile_size,
        stride=cfg.data.stride,
        min_box_overlap_ratio=cfg.data.min_box_overlap_ratio,
    )
    sample_indices = []
    for cls_id in range(1, len(DEFECT_CLASSES)):
        matches = np.where(tiles.labels == cls_id)[0]
        if len(matches) > 0:
            sample_indices.append(int(matches[0]))

    idx_arr = np.asarray(sample_indices, dtype=np.int64)
    x_sub, y_sub = build_batch_tensors(tiles, indices=idx_arr, optical_stress=False)
    logits = infer_dataset(model_path, x_sub, intra_threads=2)
    probs = softmax(logits)

    fig, axes = plt.subplots(len(sample_indices), 3, figsize=(8.2, 2.0 * len(sample_indices)), dpi=150)
    col_titles = ["Golden Template", "Tested PCB Tile", "Signed Diff\n(Missing Cu=Red, Extra Cu=Blue)"]
    for row_i, _ in enumerate(sample_indices):
        true_cls = DEFECT_CLASSES[int(y_sub[row_i])]
        pred_cls = DEFECT_CLASSES[int(np.argmax(probs[row_i]))]
        p_def = (1.0 - probs[row_i, 0]) * 100.0

        axes[row_i, 0].imshow(x_sub[row_i, 0], cmap="gray", vmin=0, vmax=1)
        axes[row_i, 1].imshow(x_sub[row_i, 1], cmap="gray", vmin=0, vmax=1)
        axes[row_i, 2].imshow(x_sub[row_i, 2], cmap="coolwarm", vmin=0, vmax=1)
        axes[row_i, 0].set_ylabel(
            f"True: {true_cls}\nPred: {pred_cls}\nP(def)={p_def:.1f}%",
            fontsize=8.5,
            rotation=0,
            labelpad=48,
            va="center",
        )
        for col_i in range(3):
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])
            if row_i == 0:
                axes[row_i, col_i].set_title(col_titles[col_i], fontsize=10, fontweight="bold")

    fig.suptitle("Held-Out DeepPCB Defect Inspection Gallery (INT8 Static Predictions)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def generate_all_figures(cfg: Config, benchmark_json: Path) -> None:
    results = json.loads(benchmark_json.read_text())
    fig_dir = Path(cfg.artifacts.reports_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_escape_vs_overkill(results, fig_dir / "escape_vs_overkill.png")
    plot_onnx_benchmark_bars(results, fig_dir / "onnx_int8_benchmark.png")
    plot_confusion_matrix(results, fig_dir / "confusion_matrix_int8.png", variant="int8_qop")
    plot_defect_gallery(
        cfg,
        fig_dir / "defect_inspection_gallery.png",
        model_path=Path(cfg.artifacts.output_dir) / "pcb_inspect_int8_qop.onnx",
    )
    print(f"Generated 4 figures in {fig_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate inspection and benchmark charts.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--results", type=Path, default=Path("reports/benchmark_results.json"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate_all_figures(cfg, args.results)


if __name__ == "__main__":
    main()
