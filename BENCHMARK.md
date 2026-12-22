# Benchmarking the 8-bit patch model in Docker

[← Back to main README](README.md)

We took the first patch-based printed circuit board (PCB) network (Runs 1–3 in [README.md](README.md)), exported it to **Open Neural Network Exchange (ONNX)** format, and compressed its math from standard 32-bit decimal numbers (**FP32**, 32-bit floating point) to 8-bit whole numbers (**INT8**, 8-bit integers). Then we timed both inside a lightweight CPU-only Docker container and checked whether compression hurt defect detection on all **50,000 held-out test cells**.

**Short answer — 8-bit integers (INT8) run ~2× faster and shrink the file 3.3×, with virtually zero accuracy loss:**
- **Faster:** **1.84× higher batch speed** (`14,972` vs. `8,117` patches per second) and **2.0–2.4× faster** single-patch time.
- **Smaller:** **3.3× smaller model file** (`0.18 MB` vs. `0.60 MB`) and **18% less peak memory** (`161 MB` vs. `196 MB`).
- **Same detection quality:** Across `50,000` unseen test cells (at the `0.245` alert cutoff), the 8-bit model missed **1 extra defective cell** (`43` vs. `42` out of `3,117`) and kept the same defect-type classification score (`0.787` vs. `0.786`).

---

## 1. Two ways to store an 8-bit model (explained first)

When ONNX Runtime compresses a 32-bit model (**FP32**) into 8-bit whole numbers (**INT8**), it offers two file formats. We benchmarked both:

1. **Quantized Operator (`QOperator`):** Replaces each normal 32-bit layer directly with a dedicated 8-bit CPU layer (for example, swapping a standard convolution for a quantized integer convolution). This produces the **smallest file** and **fastest batch speed** on CPU.
2. **Quantize–Dequantize (`QDQ`):** Keeps the original layer structure and wraps each layer with two tiny markers — **Quantize** (convert decimals to 8-bit integers) and **Dequantize** (convert back). At runtime, ONNX Runtime fuses those markers into fast 8-bit math automatically. This format is slightly larger on disk, gave the **fastest single-patch time on 4 CPU cores**, and is the standard format supported across different hardware accelerators (CPUs, GPUs, and edge chips).

---

## 2. Speed, file size, and memory (Docker CPU)

Measured inside a lean `python:3.11-slim` Docker container (`Linux ARM64`, 4 virtual CPU cores, `onnxruntime 1.32.0`, zero PyTorch installed). Each model was timed in its own fresh process so memory use from one model never affects another. Single-patch time is the **median** (middle value across 300 runs).

| Model format | File size | Single patch median *(4 cores / 1 core)* | Batch speed *(32 patches at once)* | Peak memory |
|---|---:|---:|---:|---:|
| **32-bit decimal (`FP32`)** *(baseline)* | `0.60 MB` | `0.18 ms` / `0.42 ms` | `8,117 patches/s` | `196 MB` |
| **8-bit Quantized Operator (`INT8 QOperator`)** | **`0.18 MB`** *(3.3× smaller)* | `0.11 ms` / **`0.18 ms`** | **`14,972 patches/s`** *(1.84×)* | **`161 MB`** *(-18%)* |
| **8-bit Quantize–Dequantize (`INT8 QDQ`)** | `0.21 MB` *(2.9× smaller)* | **`0.09 ms`** / `0.18 ms` | `14,636 patches/s` *(1.80×)* | `161 MB` *(-18%)* |

![ONNX Runtime 32-bit versus 8-bit latency, throughput, and file size](reports/figures/onnx_int8_benchmark.png)

> *Scope note:* Speed measures ONNX Runtime model calculation on synthetic batches only. It excludes camera capture, image alignment, preprocessing, and human review, and exact speeds depend on the host CPU.

---

## 3. Did 8-bit compression hurt defect detection?

We evaluated all three models untouched on **500 unseen DeepPCB boards** (`50,000` `64×64` cells: `3,117` defective, `46,883` clean) using the `0.245` alert cutoff chosen on the 152 validation boards (where missing a defect was weighted 20× worse than raising a false alarm).

Three metrics are shown below:
- **Escape rate** = percentage of real defective cells the model missed (lower is safer).
- **Overkill rate** = percentage of clean cells the model wrongly flagged for review (lower saves inspector time).
- **6-defect Macro-F1** = average classification accuracy score weighted equally across all 6 defect types (`open`, `short`, `mousebite`, `spur`, `spurious copper`, `pin-hole`), from `0` to `1` (higher is better).

| Model format | Missed defects *(escape rate)* | False alarms *(overkill rate)* | Defect recall | 6-defect Macro-F1 |
|---|---:|---:|---:|---:|
| **32-bit decimal (`FP32`)** *(baseline)* | `42 / 3,117` (`1.35%`) | `1,519 / 46,883` (`3.24%`) | `98.65%` | `0.7863` |
| **8-bit Quantized Operator (`INT8 QOperator`)** | `43 / 3,117` (`1.38%`) | `1,542 / 46,883` (`3.29%`) | `98.62%` | `0.7874` |
| **8-bit Quantize–Dequantize (`INT8 QDQ`)** | `43 / 3,117` (`1.38%`) | `1,542 / 46,883` (`3.29%`) | `98.62%` | `0.7874` |

![Escape rate versus overkill rate showing 32-bit and 8-bit curves overlap](reports/figures/escape_vs_overkill.png)

All three curves sit almost directly on top of one another across every cutoff (overall separation score `0.9943` for 32-bit vs. `0.9941` for 8-bit, where `1.000` is perfect).

**Synthetic shift and brightness check:** On `10,000` test cells perturbed in software with a `±1 pixel` shift, `±8%` brightness change, and Gaussian noise, both 32-bit and 8-bit patch models kept the exact same **1.46% escape rate** (`4.13%` vs. `4.11%` overkill).

<details>
<summary><strong>More visuals:</strong> 6-defect confusion matrix & sample inspection gallery</summary>

![Row-normalized confusion matrix for the 8-bit QOperator model](reports/figures/confusion_matrix_int8.png)

![Sample held-out predictions across all six defect classes](reports/figures/defect_inspection_gallery.png)

</details>

---

## 4. How 8-bit quantization works (plain English)

1. **Standard models (`FP32`)** store every weight and intermediate activation as a 32-bit decimal — great for training, heavier than needed on a CPU.
2. **Calibration (no test data touched):** We pass `1,500` patches from **40 validation boards** through the trained model to measure the typical minimum and maximum numbers inside each layer.
3. **Static 8-bit conversion:** Using those measured ranges, weights and activations are mapped onto compact 8-bit whole numbers (`-128..127` and `0..255`). Modern CPUs can pack four 8-bit multiplies into the same hardware cycle as one 32-bit decimal — cutting file size and speeding up inference without retraining.

---

## 5. Reproduce in Docker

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
