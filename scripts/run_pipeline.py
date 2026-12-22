#!/usr/bin/env python3
"""End-to-end pipeline: train -> export FP32 & INT8 ONNX -> benchmark -> visualize."""

from __future__ import annotations

import argparse
from pathlib import Path

from pcb_inspect.benchmark import run_benchmark
from pcb_inspect.config import load_config
from pcb_inspect.export_onnx import export_and_quantize
from pcb_inspect.train import train_model
from pcb_inspect.visualize import generate_all_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full PCB inspection + ONNX INT8 pipeline.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if not args.skip_train:
        train_model(cfg)
    export_and_quantize(cfg)
    out_json = Path(cfg.artifacts.reports_dir) / "benchmark_results.json"
    run_benchmark(cfg, mode="full", output_json=out_json)
    generate_all_figures(cfg, out_json)


if __name__ == "__main__":
    main()
