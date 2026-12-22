"""Static INT8 quantization and CPU Docker benchmark for the full-image PCB CNN."""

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
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from pcb_inspect.data import (
    BoardRecord,
    extract_tiles,
    parse_deeppcb_manifest,
    split_boards_leak_free,
)

ROOT = "data/raw/DeepPCB"
FP32_MODEL = Path("artifacts/context_cnn.onnx")
PREP_MODEL = Path("artifacts/context_cnn_prep.onnx")
INT8_QOP_MODEL = Path("artifacts/context_cnn_int8_qop.onnx")
INT8_QDQ_MODEL = Path("artifacts/context_cnn_int8_qdq.onnx")
CUTOFF_JSON = Path("artifacts/context_cutoff.json")


def board_images_to_views(temp_img: np.ndarray, test_img: np.ndarray) -> np.ndarray:
    """Convert aligned 640x640 grayscale board pair into 4 rotated views (4, 4, 160, 160)."""
    a = (temp_img > 127).astype(np.float32)
    b = (test_img > 127).astype(np.float32)
    x = np.stack([a, b, a - b, np.abs(a - b)], axis=0).reshape(4, 160, 4, 160, 4).mean((2, 4))
    return np.stack([np.rot90(x, i, (1, 2)) for i in range(4)], axis=0).astype(np.float32)


def _board_views_and_labels(board: BoardRecord) -> tuple[np.ndarray, np.ndarray]:
    temp_img = np.asarray(Image.open(board.temp_path).convert("L"), dtype=np.uint8)
    test_img = np.asarray(Image.open(board.test_path).convert("L"), dtype=np.uint8)
    tiles = extract_tiles([board])
    return board_images_to_views(temp_img, test_img), tiles.labels


class ValBoardCalibrationReader(CalibrationDataReader):
    """Leak-free calibration reader over the 152 validation boards (608 rotated views)."""

    def __init__(self, views_list: list[np.ndarray]) -> None:
        self.views_list = views_list
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self.views_list):
            return None
        batch = self.views_list[self._idx]
        self._idx += 1
        return {"views": batch}

    def rewind(self) -> None:
        self._idx = 0


def quantize_models(raw_dir: str = ROOT) -> None:
    trainval = parse_deeppcb_manifest(raw_dir, "trainval.txt")
    _, val_boards, _ = split_boards_leak_free(trainval, [], val_ratio=0.15, seed=42)
    print(f"Building leak-free calibration set from {len(val_boards)} validation boards ...")
    val_views = [_board_views_and_labels(b)[0] for b in val_boards]

    quant_pre_process(str(FP32_MODEL), str(PREP_MODEL), skip_symbolic_shape=False)
    extra_opts = {"ActivationSymmetric": False, "WeightSymmetric": True}

    for fmt, out_path in [(QuantFormat.QOperator, INT8_QOP_MODEL), (QuantFormat.QDQ, INT8_QDQ_MODEL)]:
        quantize_static(
            model_input=str(PREP_MODEL),
            model_output=str(out_path),
            calibration_data_reader=ValBoardCalibrationReader(val_views),
            quant_format=fmt,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            extra_options=extra_opts,
        )
    if PREP_MODEL.exists():
        PREP_MODEL.unlink()
    print(
        "Exported sizes (KB):",
        {
            "fp32": round(FP32_MODEL.stat().st_size / 1024, 1),
            "int8_qop": round(INT8_QOP_MODEL.stat().st_size / 1024, 1),
            "int8_qdq": round(INT8_QDQ_MODEL.stat().st_size / 1024, 1),
        },
    )


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def make_session(path: Path, threads: int) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def score_views(session: ort.InferenceSession, views: np.ndarray) -> np.ndarray:
    """Run 4 rotated views through ONNX session, rotate 10x10 grids back, and average."""
    logits = session.run(None, {"views": views})[0][:, 0]
    return np.mean([np.rot90(g, -i) for i, g in enumerate(logits)], axis=0)


def _profile_one(path: Path, threads: int, warmup: int = 20, runs: int = 120) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    views = rng.uniform(-1.0, 1.0, size=(4, 4, 160, 160)).astype(np.float32)
    sess = make_session(path, threads=threads)
    for _ in range(warmup):
        sess.run(None, {"views": views})
    times_ms = np.empty(runs, dtype=np.float64)
    for i in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {"views": views})
        times_ms[i] = (time.perf_counter() - t0) * 1000.0
    p50 = float(np.percentile(times_ms, 50))
    return {
        "size_kb": round(path.stat().st_size / 1024.0, 1),
        "p50_ms": round(p50, 3),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        "boards_per_sec": round(1000.0 / max(1e-6, p50), 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
    }


def _profile_subprocess(path: Path, threads: int) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "pcb_inspect.benchmark",
        "profile-one",
        "--model",
        str(path),
        "--threads",
        str(threads),
    ]
    res = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(res.stdout.strip().splitlines()[-1])


def _eval_metrics(y_true: np.ndarray, scores: np.ndarray, cut: float) -> dict[str, Any]:
    y = y_true > 0
    flag = scores >= cut
    tp = int((flag & y).sum())
    fn = int((~flag & y).sum())
    fp = int((flag & ~y).sum())
    tn = int((~flag & ~y).sum())
    return {
        "cut": round(float(cut), 5),
        "recall_pct": round(100.0 * tp / max(1, tp + fn), 2),
        "escape_rate_pct": round(100.0 * fn / max(1, tp + fn), 2),
        "precision_pct": round(100.0 * tp / max(1, tp + fp), 2),
        "overkill_rate_pct": round(100.0 * fp / max(1, fp + tn), 2),
        "missed_cells": fn,
        "false_alarms": fp,
        "boards_flagged": int(flag.reshape(-1, 100).any(1).sum()),
    }


def run_benchmark(mode: str, output_path: Path, raw_dir: str = ROOT) -> dict[str, Any]:
    models = {
        "fp32": FP32_MODEL,
        "int8_qop": INT8_QOP_MODEL,
        "int8_qdq": INT8_QDQ_MODEL,
    }

    # Profile in fresh subprocesses BEFORE loading dataset images for clean peak RSS
    perf_4t = {}
    perf_1t = {}
    for name, path in models.items():
        print(f"Profiling full-image CNN [{name}] ...")
        perf_4t[name] = _profile_subprocess(path, threads=4)
        perf_1t[name] = _profile_subprocess(path, threads=1)

    results: dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "onnxruntime": ort.__version__,
            "in_docker": Path("/.dockerenv").exists(),
            "cpu_count": os.cpu_count(),
            "mode": mode,
        },
        "variants": {},
    }

    if mode == "full":
        fp32_cut = float(json.loads(CUTOFF_JSON.read_text())["fp32_cut"])
        trainval = parse_deeppcb_manifest(raw_dir, "trainval.txt")
        test_boards = parse_deeppcb_manifest(raw_dir, "test.txt")
        _, val_boards, _ = split_boards_leak_free(trainval, test_boards, val_ratio=0.15, seed=42)

        val_pairs = [_board_views_and_labels(b) for b in val_boards]
        val_views = [v for v, _ in val_pairs]
        val_y = np.concatenate([y for _, y in val_pairs])

        test_pairs = [_board_views_and_labels(b) for b in test_boards]
        test_views = [v for v, _ in test_pairs]
        test_y = np.concatenate([y for _, y in test_pairs])

    for name, path in models.items():
        p4, p1 = perf_4t[name], perf_1t[name]
        entry: dict[str, Any] = {
            "size_kb": p4["size_kb"],
            "p50_4t_ms": p4["p50_ms"],
            "p95_4t_ms": p4["p95_ms"],
            "boards_per_sec_4t": p4["boards_per_sec"],
            "p50_1t_ms": p1["p50_ms"],
            "boards_per_sec_1t": p1["boards_per_sec"],
            "peak_rss_mb": p4["peak_rss_mb"],
        }
        if mode == "full":
            print(f"Evaluating full-image CNN [{name}] on 500 held-out test boards ...")
            sess = make_session(path, threads=4)
            val_s = np.concatenate([score_views(sess, v).ravel() for v in val_views])
            positives = np.sort(val_s[val_y > 0])
            val_cut = float(positives[len(positives) // 100])
            test_s = np.concatenate([score_views(sess, v).ravel() for v in test_views])
            entry["test_at_fp32_cut"] = _eval_metrics(test_y, test_s, fp32_cut)
            entry["test_at_own_val_cut"] = _eval_metrics(test_y, test_s, val_cut)
        results["variants"][name] = entry

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved -> {output_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize and benchmark the full-image PCB CNN.")
    parser.add_argument("action", choices=["quantize", "benchmark", "profile-one"])
    parser.add_argument("--mode", choices=["full", "synthetic"], default="full")
    parser.add_argument("--raw-dir", default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("reports/context_int8_docker.json"))
    parser.add_argument("--model", type=Path, default=FP32_MODEL)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.action == "quantize":
        quantize_models(raw_dir=args.raw_dir)
    elif args.action == "profile-one":
        print(json.dumps(_profile_one(args.model, threads=args.threads)))
    else:
        run_benchmark(mode=args.mode, output_path=args.output, raw_dir=args.raw_dir)


if __name__ == "__main__":
    main()
