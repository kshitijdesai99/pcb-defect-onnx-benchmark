"""Export trained PyTorch PCBInspectNet to FP32 ONNX and Static INT8 PTQ models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from pcb_inspect.config import Config, load_config
from pcb_inspect.data import (
    build_batch_tensors,
    extract_tiles,
    parse_deeppcb_manifest,
    split_boards_leak_free,
)
from pcb_inspect.model import PCBInspectNet


class TileCalibrationDataReader(CalibrationDataReader):
    """Streams stratified validation tiles for leak-free Static INT8 calibration."""

    def __init__(self, input_name: str, samples: np.ndarray, batch_size: int = 32) -> None:
        self.input_name = input_name
        self.samples = samples
        self.batch_size = batch_size
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self.samples):
            return None
        batch = self.samples[self._idx : self._idx + self.batch_size]
        self._idx += self.batch_size
        return {self.input_name: batch}

    def rewind(self) -> None:
        self._idx = 0


def build_calibration_samples(cfg: Config) -> np.ndarray:
    """Create a leak-free, class-stratified calibration tensor strictly from validation boards."""
    trainval_boards = parse_deeppcb_manifest(cfg.data.raw_dir, "trainval.txt")
    test_boards = parse_deeppcb_manifest(cfg.data.raw_dir, "test.txt")
    _, val_boards, _ = split_boards_leak_free(
        trainval_boards,
        test_boards,
        val_ratio=cfg.data.val_board_ratio,
        seed=cfg.seed,
    )
    rng = np.random.default_rng(cfg.seed + 100)
    n_cal_boards = min(len(val_boards), cfg.quantization.calibration_boards)
    chosen_boards = [val_boards[i] for i in rng.choice(len(val_boards), size=n_cal_boards, replace=False)]
    val_tiles = extract_tiles(
        chosen_boards,
        tile_size=cfg.data.tile_size,
        stride=cfg.data.stride,
        min_box_overlap_ratio=cfg.data.min_box_overlap_ratio,
    )

    # Stratify so every defect class + OK is well represented in activation range calibration
    selected_idx: list[np.ndarray] = []
    pos_idx = np.where(val_tiles.labels > 0)[0]
    neg_idx = np.where(val_tiles.labels == 0)[0]
    max_total = cfg.quantization.max_calibration_tiles
    n_pos = min(len(pos_idx), max_total // 2)
    n_neg = min(len(neg_idx), max_total - n_pos)
    selected_idx.append(rng.choice(pos_idx, size=n_pos, replace=False))
    selected_idx.append(rng.choice(neg_idx, size=n_neg, replace=False))
    cal_indices = np.concatenate(selected_idx)
    rng.shuffle(cal_indices)

    # Include 75% clean + 25% optical-jitter calibration tiles for realistic activation ranges
    split_pt = int(len(cal_indices) * 0.75)
    x_clean, _ = build_batch_tensors(val_tiles, indices=cal_indices[:split_pt], optical_stress=False)
    x_jitter, _ = build_batch_tensors(
        val_tiles,
        indices=cal_indices[split_pt:],
        optical_stress=True,
        seed=cfg.seed + 200,
        max_jitter_px=cfg.data.max_alignment_jitter_px,
        gain_range=cfg.data.illumination_gain_range,
        noise_std=cfg.data.gaussian_noise_std,
    )
    return np.concatenate([x_clean, x_jitter], axis=0)


def export_and_quantize(cfg: Config) -> dict:
    out_dir = Path(cfg.artifacts.output_dir)
    ckpt_path = out_dir / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run training first.")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model_cfg = ckpt["model_config"]
    tile_size = int(ckpt["tile_size"])

    model = PCBInspectNet(**model_cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    fp32_path = out_dir / "pcb_inspect_fp32.onnx"
    prep_path = out_dir / "pcb_inspect_prep.onnx"
    int8_qop_path = out_dir / "pcb_inspect_int8_qop.onnx"
    int8_qdq_path = out_dir / "pcb_inspect_int8_qdq.onnx"

    dummy = torch.randn(1, 3, tile_size, tile_size, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Verify numerical parity between PyTorch and ONNX Runtime FP32
    rng = np.random.default_rng(cfg.seed)
    parity_input = rng.random((8, 3, tile_size, tile_size), dtype=np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(parity_input)).numpy()
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess_fp32.run(["logits"], {"input": parity_input})[0]
    max_abs_diff = float(np.max(np.abs(torch_out - ort_out)))
    print(f"Exported FP32 ONNX -> {fp32_path} | PyTorch parity max_abs_diff={max_abs_diff:.2e}")
    assert max_abs_diff < 1e-4, f"ONNX FP32 parity failed: max_abs_diff={max_abs_diff}"

    # Pre-process graph (shape inference + optimization) before Static INT8 PTQ
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)

    cal_samples = build_calibration_samples(cfg)
    print(
        f"Built leak-free validation calibration set: {cal_samples.shape} "
        f"(from {cfg.quantization.calibration_boards} val boards)"
    )

    extra_opts = {
        "ActivationSymmetric": False,  # Asymmetric QUInt8 preserves ReLU [0, max] resolution
        "WeightSymmetric": True,  # Symmetric QInt8 weights for fast CPU sdot/VNNI kernels
    }

    # 1. Static INT8 QOperator (direct quantized ops, fastest on CPU)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_qop_path),
        calibration_data_reader=TileCalibrationDataReader("input", cal_samples),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options=extra_opts,
    )

    # 2. Static INT8 QDQ (QuantizeLinear/DequantizeLinear pairs, portable across TensorRT/ORT)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_qdq_path),
        calibration_data_reader=TileCalibrationDataReader("input", cal_samples),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        extra_options=extra_opts,
    )

    info = {
        "fp32_path": str(fp32_path),
        "int8_qop_path": str(int8_qop_path),
        "int8_qdq_path": str(int8_qdq_path),
        "parity_max_abs_diff": max_abs_diff,
        "calibration_tiles": len(cal_samples),
        "sizes_mb": {
            "fp32": round(fp32_path.stat().st_size / (1024 * 1024), 4),
            "int8_qop": round(int8_qop_path.stat().st_size / (1024 * 1024), 4),
            "int8_qdq": round(int8_qdq_path.stat().st_size / (1024 * 1024), 4),
        },
    }
    (out_dir / "export_summary.json").write_text(json.dumps(info, indent=2))
    print("ONNX sizes (MB):", info["sizes_mb"])
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FP32 ONNX and Static INT8 models.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    export_and_quantize(cfg)


if __name__ == "__main__":
    main()
