"""Compare CPU forward passes on identical four-view validation inputs."""

from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from pcb_context import network, prepare
from precision_experiment import CACHE, splits


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    model = network().eval()
    model.load_state_dict(torch.load(CACHE / "cnn.pt", map_location="cpu", weights_only=True))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    path = Path(__file__).resolve().parents[1] / "artifacts/context_cnn.onnx"
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    inputs = [
        torch.cat([torch.rot90(x, k, (2, 3)) for k in range(4)]).contiguous()
        for x in prepare(splits()[1]).split(1)
    ]
    feeds = [{name: x.numpy()} for x in inputs]

    def pytorch(i):
        return model(inputs[i]).numpy()

    def onnx(i):
        return session.run(None, feeds[i])[0]

    for i in range(10):
        pytorch(i)
        onnx(i)
    error = max(np.abs(pytorch(i) - onnx(i)).max() for i in range(len(inputs)))
    print(torch.__version__, ort.__version__, len(inputs), "max score difference", error)
    if not error < 1e-3:
        raise ValueError("Check that the checkpoint and ONNX model match")
    timings = {pytorch: [], onnx: []}
    for repeat in range(3):
        for i in range(len(inputs)):
            order = (pytorch, onnx) if (i + repeat) % 2 else (onnx, pytorch)
            for run in order:
                start = perf_counter()
                run(i)
                timings[run].append((perf_counter() - start) * 1000)
    pt, rt = (np.median(timings[run]) for run in (pytorch, onnx))
    print(f"Median ms per pair: PyTorch {pt:.4f}, ONNX Runtime {rt:.4f}, ratio {pt/rt:.3f}")


if __name__ == "__main__":
    main()
