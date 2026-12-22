# Benchmarking the 8-bit patch model in Docker

[← Back to main README](README.md)

We took the first patch-based PCB network (Runs 1–3 in [README.md](README.md)) and compressed its math from standard 32-bit decimals (**FP32**) to 8-bit whole numbers (**INT8**). Then we timed both inside a lightweight CPU-only Docker container and checked whether compression hurt defect detection on all **50,000 held-out test cells**.

**Short answer — INT8 is ~2× faster and 3.3× smaller, with virtually zero accuracy loss:**
- **Faster:** **1.84× higher batch throughput** (`14,972` vs. `8,117` patches/sec) and **2.0–2.4× faster** single-patch latency.
- **Smaller:** **3.3× smaller model file** (`0.18 MB` vs. `0.60 MB`) and **18% less peak RAM** (`161 MB` vs. `196 MB`).
- **Same detection quality:** Across `50,000` unseen test cells (at the `0.245` cutoff), the 8-bit model missed **1 extra defective cell** (`43` vs. `42` out of `3,117`) and kept the same 6-defect classification score (`0.787` vs. `0.786`).

---

## 1. Speed, file size, and memory (Docker CPU)

Measured inside `python:3.11-slim` (`Linux aarch64`, 4 vCPU, `onnxruntime 1.32.0`, zero PyTorch installed). Each model was timed in its own fresh process so memory numbers never bleed into each other.

| Model | File size | Single patch *(4 cores / 1 core)* | Batch speed *(patches/sec)* | Peak RAM |
|---|---:|---:|---:|---:|
| **FP32** *(baseline)* | `0.60 MB` | `0.18 ms` / `0.42 ms` | `8,117 /s` | `196 MB` |
| **INT8 (QOperator)** | **`0.18 MB`** *(3.3× smaller)* | `0.11 ms` / **`0.18 ms`** | **`14,972 /s`** *(1.84×)* | **`161 MB`** *(-18%)* |
| **INT8 (QDQ)** | `0.21 MB` *(2.9× smaller)* | **`0.09 ms`** / `0.18 ms` | `14,636 /s` *(1.80×)* | `161 MB` *(-18%)* |

![ONNX Runtime FP32 vs Static INT8 latency, throughput, and size](reports/figures/onnx_int8_benchmark.png)

**What is the difference between the two 8-bit formats?**
- **QOperator** replaces layers directly with fused 8-bit CPU operations — smallest file and fastest in batches.
- **QDQ** inserts standard quantize/dequantize markers around each layer — fastest single-patch time on 4 cores and easiest to port to other runtimes (like TensorRT).

> *Scope note:* Timing measures ONNX Runtime model execution on synthetic batches (`batch=32`, single-patch `p50` median). It excludes camera capture, alignment, preprocessing, and human review, and absolute numbers depend on the host CPU.

---

## 2. Did 8-bit compression hurt defect detection?

We evaluated all three models untouched on **500 unseen DeepPCB boards** (`50,000` `64×64` cells: `3,117` defective, `46,883` clean) using the `0.245` cutoff chosen on the 152 validation boards (where missing a defect was weighted 20× worse than a false alarm).

| Model | Missed defects *(escape rate)* | False alarms *(overkill rate)* | Defect recall | 6-defect Macro-F1 |
|---|---:|---:|---:|---:|
| **FP32** *(baseline)* | `42 / 3,117` (`1.35%`) | `1,519 / 46,883` (`3.24%`) | `98.65%` | `0.7863` |
| **INT8 (QOperator)** | `43 / 3,117` (`1.38%`) | `1,542 / 46,883` (`3.29%`) | `98.62%` | `0.7874` |
| **INT8 (QDQ)** | `43 / 3,117` (`1.38%`) | `1,542 / 46,883` (`3.29%`) | `98.62%` | `0.7874` |

- **Escape rate** = share of real defective cells the model missed (lower is safer).
- **Overkill rate** = share of clean cells the model wrongly flagged for review (lower saves inspector time).

![Escape rate versus overkill rate showing FP32 and INT8 overlap](reports/figures/escape_vs_overkill.png)

The three curves sit right on top of each other across every cutoff (`ROC-AUC 0.9943` vs. `0.9941`).

**Camera-jitter stress check:** On `10,000` test cells perturbed with extra `±1 px` shift, `±8%` brightness drift, and sensor noise, both FP32 and INT8 kept the exact same **1.46% escape rate** (`4.13%` vs. `4.11%` overkill).

<details>
<summary><strong>More visuals:</strong> 6-defect confusion matrix & sample inspection gallery</summary>

![Row-normalized confusion matrix for INT8 QOperator](reports/figures/confusion_matrix_int8.png)

![Sample held-out predictions across all six defect classes](reports/figures/defect_inspection_gallery.png)

</details>

---

## 3. How 8-bit quantization works (plain English)

1. **Standard models (`FP32`)** store every weight and intermediate number as a 32-bit decimal — great for training, heavier than needed on a CPU.
2. **Calibration (no test data touched):** We pass `1,500` patches from **40 validation boards** through the trained model to measure the typical min/max range of each layer.
3. **Static INT8 conversion:** Using those ranges, weights and activations are mapped onto compact 8-bit integers (`-128..127` and `0..255`). Modern CPUs can pack four 8-bit multiplies into the same hardware instruction as one 32-bit float — cutting file size and speeding up inference without retraining.

---

## 4. Reproduce in Docker

Run a fast synthetic speed check (no dataset download needed):
```bash
docker build -t pcb-defect-onnx-benchmark:latest .
docker run --rm pcb-defect-onnx-benchmark:latest --mode synthetic --output /tmp/smoke.json
```

Run the full 50,000-cell held-out benchmark inside Docker:
```bash
python3 scripts/download_deeppcb.py   # ~85 MB official DeepPCB dataset
make docker-bench                     # writes reports/benchmark_results_docker.json
```

Raw measurements: [reports/benchmark_results_docker.json](reports/benchmark_results_docker.json) · Export script: [src/pcb_inspect/export_onnx.py](src/pcb_inspect/export_onnx.py) · Benchmark code: [src/pcb_inspect/benchmark.py](src/pcb_inspect/benchmark.py)
