"""Tests for PCBInspectNet ONNX FP32 export parity and Static INT8 quantization."""

from pathlib import Path

import numpy as np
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

from pcb_inspect.model import PCBInspectNet, count_parameters


class _SyntheticCalibReader(CalibrationDataReader):
    def __init__(self, samples: np.ndarray) -> None:
        self.samples = samples
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.samples):
            return None
        batch = self.samples[self.idx : self.idx + 4]
        self.idx += 4
        return {"input": batch}


def test_model_export_and_int8_quantization(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = PCBInspectNet(base_channels=16, num_classes=7, dropout=0.0).eval()
    assert 40_000 < count_parameters(model) < 200_000

    fp32_path = tmp_path / "model_fp32.onnx"
    prep_path = tmp_path / "model_prep.onnx"
    int8_path = tmp_path / "model_int8.onnx"
    dummy = torch.randn(1, 3, 64, 64)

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

    x = np.random.default_rng(42).random((8, 3, 64, 64), dtype=np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).numpy()

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    ort_out = sess_fp32.run(["logits"], {"input": x})[0]
    assert np.max(np.abs(torch_out - ort_out)) < 1e-4

    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_path),
        calibration_data_reader=_SyntheticCalibReader(x),
        quant_format=QuantFormat.QOperator,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
    )
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    int8_out = sess_int8.run(["logits"], {"input": x})[0]
    assert int8_out.shape == (8, 7)
    assert int8_path.stat().st_size < fp32_path.stat().st_size
