"""ONNX Runtime FP32 vs. INT8 CPU benchmark (latency, throughput, peak RSS, manufacturing metrics).

Designed to run inside Docker with zero PyTorch dependency. Spawns an isolated subprocess
per model variant when measuring peak RSS + latency/throughput so allocator caching from
one variant cannot contaminate another.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import psutil

from pcb_inspect.config import Config, load_config
from pcb_inspect.data import build_batch_tensors, extract_tiles, parse_deeppcb_manifest
from pcb_inspect.metrics import compute_full_report


def _peak_rss_mb() -> float:
    """Return process peak resident set size in MiB (handles macOS bytes vs Linux KiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(ru) / (1024.0 * 1024.0)
    return float(ru) / 1024.0


def _make_session(
    model_path: Path,
    intra_threads: int,
    inter_threads: int,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = inter_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def profile_single_model(
    model_path: Path,
    tile_size: int,
    warmup_runs: int,
    latency_runs: int,
    throughput_batches: int,
    throughput_batch_size: int,
    intra_threads: int,
    inter_threads: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure latency (batch=1), throughput (batch=32), model size, and peak RSS."""
    rng = np.random.default_rng(seed)
    x_single = rng.random((1, 3, tile_size, tile_size), dtype=np.float32)
    x_batch = rng.random((throughput_batch_size, 3, tile_size, tile_size), dtype=np.float32)

    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss / (1024.0 * 1024.0)

    sess = _make_session(model_path, intra_threads=intra_threads, inter_threads=inter_threads)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    # Warmup batch=1
    for _ in range(warmup_runs):
        sess.run([output_name], {input_name: x_single})

    latencies_ms = np.empty(latency_runs, dtype=np.float64)
    for i in range(latency_runs):
        t0 = time.perf_counter()
        sess.run([output_name], {input_name: x_single})
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    # Warmup batch=N
    for _ in range(max(5, warmup_runs // 3)):
        sess.run([output_name], {input_name: x_batch})

    t_start = time.perf_counter()
    for _ in range(throughput_batches):
        sess.run([output_name], {input_name: x_batch})
    t_elapsed = time.perf_counter() - t_start

    total_tiles = throughput_batches * throughput_batch_size
    tiles_per_sec = total_tiles / max(1e-9, t_elapsed)
    boards_per_sec = tiles_per_sec / 100.0  # 640x640 board = 10x10 = 100 tiles

    rss_after = proc.memory_info().rss / (1024.0 * 1024.0)
    peak_rss = _peak_rss_mb()

    return {
        "model_path": str(model_path),
        "model_size_mb": round(model_path.stat().st_size / (1024.0 * 1024.0), 4),
        "latency_ms_mean": round(float(np.mean(latencies_ms)), 4),
        "latency_ms_p50": round(float(np.percentile(latencies_ms, 50)), 4),
        "latency_ms_p95": round(float(np.percentile(latencies_ms, 95)), 4),
        "latency_ms_p99": round(float(np.percentile(latencies_ms, 99)), 4),
        "throughput_tiles_per_sec": round(float(tiles_per_sec), 1),
        "throughput_boards_per_sec": round(float(boards_per_sec), 2),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "peak_rss_mb": round(peak_rss, 2),
        "intra_op_threads": intra_threads,
    }


def _profile_in_subprocess(
    model_path: Path,
    cfg: Config,
    intra_threads: int,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "pcb_inspect.benchmark",
        "--profile-only",
        str(model_path),
        "--tile-size",
        str(cfg.data.tile_size),
        "--warmup-runs",
        str(cfg.benchmark.warmup_runs),
        "--latency-runs",
        str(cfg.benchmark.latency_runs),
        "--throughput-batches",
        str(cfg.benchmark.throughput_batches),
        "--throughput-batch-size",
        str(cfg.benchmark.throughput_batch_size),
        "--intra-threads",
        str(intra_threads),
        "--inter-threads",
        str(cfg.benchmark.inter_op_threads),
        "--seed",
        str(cfg.seed),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def infer_tiles_streaming(
    model_path: Path,
    dataset: Any,
    indices: np.ndarray | None = None,
    optical_stress: bool = False,
    seed: int = 42,
    max_jitter_px: int = 1,
    gain_range: tuple[float, float] = (0.92, 1.08),
    noise_std: float = 0.015,
    batch_size: int = 256,
    intra_threads: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Stream float32 mini-batches directly from uint8 tiles to keep container RAM <500 MB."""
    sess = _make_session(model_path, intra_threads=intra_threads, inter_threads=1)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name

    all_idx = np.arange(len(dataset.labels)) if indices is None else indices
    outputs = []
    labels = []
    for start in range(0, len(all_idx), batch_size):
        batch_idx = all_idx[start : start + batch_size]
        x_b, y_b = build_batch_tensors(
            dataset,
            indices=batch_idx,
            optical_stress=optical_stress,
            seed=seed + start,
            max_jitter_px=max_jitter_px,
            gain_range=gain_range,
            noise_std=noise_std,
        )
        out = sess.run([output_name], {input_name: x_b})[0]
        outputs.append(out)
        labels.append(y_b)
    return np.concatenate(outputs, axis=0), np.concatenate(labels, axis=0)


def infer_dataset(
    model_path: Path,
    x: np.ndarray,
    batch_size: int = 256,
    intra_threads: int = 4,
) -> np.ndarray:
    sess = _make_session(model_path, intra_threads=intra_threads, inter_threads=1)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    outputs = []
    for i in range(0, len(x), batch_size):
        out = sess.run([output_name], {input_name: x[i : i + batch_size]})[0]
        outputs.append(out)
    return np.concatenate(outputs, axis=0)


def run_benchmark(
    cfg: Config,
    mode: str = "full",
    output_json: Path | None = None,
) -> dict[str, Any]:
    art_dir = Path(cfg.artifacts.output_dir)
    reports_dir = Path(cfg.artifacts.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    models = {
        "fp32": art_dir / "pcb_inspect_fp32.onnx",
        "int8_qop": art_dir / "pcb_inspect_int8_qop.onnx",
        "int8_qdq": art_dir / "pcb_inspect_int8_qdq.onnx",
    }
    for name, path in models.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing ONNX model `{name}` at {path}")

    thresholds_path = art_dir / "thresholds.json"
    if thresholds_path.exists():
        thresholds = json.loads(thresholds_path.read_text())
    else:
        thresholds = {"cost_optimal": 0.25, "sla_escape_1pct": 0.15, "default_050": 0.50}

    env_info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "cpu_count": os.cpu_count(),
        "in_docker": Path("/.dockerenv").exists(),
        "intra_op_threads": cfg.benchmark.intra_op_threads,
        "mode": mode,
    }

    # 1. Performance profiling (isolated subprocess per model)
    perf: dict[str, Any] = {}
    perf_single_thread: dict[str, Any] = {}
    for name, path in models.items():
        print(f"Profiling {name} ({cfg.benchmark.intra_op_threads} threads) ...")
        perf[name] = _profile_in_subprocess(path, cfg, intra_threads=cfg.benchmark.intra_op_threads)
        perf_single_thread[name] = _profile_in_subprocess(path, cfg, intra_threads=1)

    # 2. Held-out test evaluation (clean + optical registration/lighting stress)
    eval_clean: dict[str, Any] = {}
    eval_stress: dict[str, Any] = {}
    if mode == "full":
        test_boards = parse_deeppcb_manifest(cfg.data.raw_dir, "test.txt")
        test_tiles = extract_tiles(
            test_boards,
            tile_size=cfg.data.tile_size,
            stride=cfg.data.stride,
            min_box_overlap_ratio=cfg.data.min_box_overlap_ratio,
        )
        print(
            f"Evaluating on 100% held-out DeepPCB test set: "
            f"{len(test_boards)} boards ({len(test_tiles.labels):,} tiles)"
        )

        # Deterministic 100-board (10,000-tile) optical stress subset
        rng = np.random.default_rng(cfg.seed + 999)
        stress_idx = rng.choice(len(test_tiles.labels), size=min(10000, len(test_tiles.labels)), replace=False)
        stress_idx.sort()

        for name, path in models.items():
            logits_clean, y_clean = infer_tiles_streaming(
                path,
                test_tiles,
                optical_stress=False,
                intra_threads=cfg.benchmark.intra_op_threads,
            )
            eval_clean[name] = compute_full_report(
                y_clean,
                logits_clean,
                thresholds=thresholds,
                escape_cost=cfg.train.escape_cost_weight,
                overkill_cost=cfg.train.overkill_cost_weight,
            )

            logits_stress, y_stress = infer_tiles_streaming(
                path,
                test_tiles,
                indices=stress_idx,
                optical_stress=True,
                seed=cfg.seed + 999,
                max_jitter_px=cfg.data.max_alignment_jitter_px,
                gain_range=cfg.data.illumination_gain_range,
                noise_std=cfg.data.gaussian_noise_std,
                intra_threads=cfg.benchmark.intra_op_threads,
            )
            eval_stress[name] = compute_full_report(
                y_stress,
                logits_stress,
                thresholds=thresholds,
                escape_cost=cfg.train.escape_cost_weight,
                overkill_cost=cfg.train.overkill_cost_weight,
            )

    # 3. Compute crisp FP32-relative deltas
    fp32_p = perf["fp32"]
    comparison: dict[str, Any] = {}
    for name in models:
        p = perf[name]
        row: dict[str, Any] = {
            "model_size_mb": p["model_size_mb"],
            "size_reduction_x": round(fp32_p["model_size_mb"] / max(1e-6, p["model_size_mb"]), 2),
            "latency_p50_ms": p["latency_ms_p50"],
            "latency_p95_ms": p["latency_ms_p95"],
            "latency_p99_ms": p["latency_ms_p99"],
            "latency_speedup_x": round(fp32_p["latency_ms_p50"] / max(1e-6, p["latency_ms_p50"]), 2),
            "single_thread_p50_ms": perf_single_thread[name]["latency_ms_p50"],
            "single_thread_speedup_x": round(
                perf_single_thread["fp32"]["latency_ms_p50"]
                / max(1e-6, perf_single_thread[name]["latency_ms_p50"]),
                2,
            ),
            "throughput_tiles_s": p["throughput_tiles_per_sec"],
            "throughput_boards_s": p["throughput_boards_per_sec"],
            "throughput_gain_x": round(
                p["throughput_tiles_per_sec"] / max(1e-6, fp32_p["throughput_tiles_per_sec"]),
                2,
            ),
            "peak_rss_mb": p["peak_rss_mb"],
        }
        if mode == "full":
            c = eval_clean[name]
            c_fp32 = eval_clean["fp32"]
            op_cost = c["operating_points"]["cost_optimal"]
            op_cost_fp32 = c_fp32["operating_points"]["cost_optimal"]
            op_sla = c["operating_points"]["sla_escape_1pct"]
            s = eval_stress[name]
            s_cost = s["operating_points"]["cost_optimal"]
            row.update(
                {
                    "clean_escape_rate_pct": round(op_cost["escape_rate"] * 100.0, 3),
                    "clean_overkill_rate_pct": round(op_cost["overkill_rate"] * 100.0, 3),
                    "delta_escape_pp": round(
                        (op_cost["escape_rate"] - op_cost_fp32["escape_rate"]) * 100.0, 3
                    ),
                    "delta_overkill_pp": round(
                        (op_cost["overkill_rate"] - op_cost_fp32["overkill_rate"]) * 100.0, 3
                    ),
                    "clean_sla_escape_pct": round(op_sla["escape_rate"] * 100.0, 3),
                    "clean_sla_overkill_pct": round(op_sla["overkill_rate"] * 100.0, 3),
                    "clean_roc_auc": round(c["roc_auc"], 5),
                    "clean_pr_auc": round(c["pr_auc"], 5),
                    "clean_accuracy_pct": round(c["accuracy"] * 100.0, 3),
                    "clean_defect_macro_f1": round(c["defect_macro_f1"], 4),
                    "delta_defect_macro_f1": round(
                        c["defect_macro_f1"] - c_fp32["defect_macro_f1"], 4
                    ),
                    "stress_escape_rate_pct": round(s_cost["escape_rate"] * 100.0, 3),
                    "stress_overkill_rate_pct": round(s_cost["overkill_rate"] * 100.0, 3),
                    "stress_defect_macro_f1": round(s["defect_macro_f1"], 4),
                }
            )
        comparison[name] = row

    results = {
        "environment": env_info,
        "frozen_thresholds": thresholds,
        "comparison": comparison,
        "perf_multi_thread": perf,
        "perf_single_thread": perf_single_thread,
        "eval_clean": eval_clean,
        "eval_stress": eval_stress,
    }

    out_path = output_json or (reports_dir / "benchmark_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {out_path}")
    _print_table(comparison, mode=mode)
    return results


def _print_table(comparison: dict[str, Any], mode: str) -> None:
    print("\n=== ONNX Runtime FP32 vs. INT8 Trade-Off Summary ===")
    if mode == "full":
        header = (
            f"{'Variant':<10} | {'Size(MB)':>8} | {'p50(ms)':>7} | {'1T p50':>7} | "
            f"{'Boards/s':>8} | {'RSS(MB)':>7} | {'Escape%':>7} | {'Overkill%':>9} | {'Def-F1':>7}"
        )
        print(header)
        print("-" * len(header))
        for name, r in comparison.items():
            print(
                f"{name:<10} | {r['model_size_mb']:>8.3f} | {r['latency_p50_ms']:>7.3f} | "
                f"{r['single_thread_p50_ms']:>7.3f} | {r['throughput_boards_s']:>8.2f} | "
                f"{r['peak_rss_mb']:>7.1f} | {r['clean_escape_rate_pct']:>6.2f}% | "
                f"{r['clean_overkill_rate_pct']:>8.2f}% | {r['clean_defect_macro_f1']:>7.4f}"
            )
    else:
        header = f"{'Variant':<10} | {'Size(MB)':>8} | {'p50(ms)':>7} | {'Boards/s':>8} | {'RSS(MB)':>7}"
        print(header)
        print("-" * len(header))
        for name, r in comparison.items():
            print(
                f"{name:<10} | {r['model_size_mb']:>8.3f} | {r['latency_p50_ms']:>7.3f} | "
                f"{r['throughput_boards_s']:>8.2f} | {r['peak_rss_mb']:>7.1f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ONNX FP32 vs INT8 models.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--mode", choices=["full", "synthetic"], default="full")
    parser.add_argument("--output", type=Path, default=None)
    # Internal single-model profiling mode
    parser.add_argument("--profile-only", type=Path, default=None)
    parser.add_argument("--tile-size", type=int, default=64)
    parser.add_argument("--warmup-runs", type=int, default=30)
    parser.add_argument("--latency-runs", type=int, default=300)
    parser.add_argument("--throughput-batches", type=int, default=80)
    parser.add_argument("--throughput-batch-size", type=int, default=32)
    parser.add_argument("--intra-threads", type=int, default=4)
    parser.add_argument("--inter-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.profile_only is not None:
        res = profile_single_model(
            model_path=args.profile_only,
            tile_size=args.tile_size,
            warmup_runs=args.warmup_runs,
            latency_runs=args.latency_runs,
            throughput_batches=args.throughput_batches,
            throughput_batch_size=args.throughput_batch_size,
            intra_threads=args.intra_threads,
            inter_threads=args.inter_threads,
            seed=args.seed,
        )
        print(json.dumps(res))
        return

    cfg = load_config(args.config)
    run_benchmark(cfg, mode=args.mode, output_json=args.output)


if __name__ == "__main__":
    main()
