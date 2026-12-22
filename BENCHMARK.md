# Benchmarking the 8-bit full-image CNN in Docker

[← Back to main README](README.md)

We took our winning **full-image printed circuit board (PCB) convolutional neural network (CNN)**, exported it from PyTorch to **Open Neural Network Exchange (ONNX)** format, and compressed its math from standard 32-bit decimal numbers (**FP32**, 32-bit floating point) to 8-bit whole numbers (**INT8**, 8-bit integers). Then we timed both versions inside a lightweight CPU-only Docker container and evaluated them on all **500 unseen DeepPCB test boards** (`50,000` grid cells).

**Short answer — 8-bit compression makes the exact same full-image CNN ~2.4× faster and 2.7× smaller with zero extra missed defects:**
- **Faster:** **2.37× faster** on 4 CPU cores (`3.26 ms` vs. `7.72 ms` per 4-rotation board pair, or `307` vs. `130` board pairs/sec) and **2.62× faster** on 1 CPU core (`10.95 ms` vs. `28.73 ms`).
- **Smaller:** **2.7× smaller model file** (`15.0 KB` vs. `40.5 KB`) and **12% less peak memory** (`109.6 MB` vs. `124.8 MB`).
- **Zero extra misses:** Caught the exact same **3,104 of 3,117 defective cells (`99.58%` recall, `13` missed)**, with only `4` extra false alarms across `50,000` test cells (`71.65%` vs. `71.72%` precision).

---

## 1. Two ways to store an 8-bit model (explained first)

When ONNX Runtime compresses a 32-bit model (**FP32**) into 8-bit whole numbers (**INT8**), it offers two file formats. We benchmarked both:

1. **Quantized Operator (`QOperator`):** Replaces each normal 32-bit layer directly with a dedicated 8-bit CPU layer (for example, swapping a standard convolution for a quantized integer convolution). Produces the **smallest file** (`15.0 KB`).
2. **Quantize–Dequantize (`QDQ`):** Keeps the original layer structure and wraps each layer with two tiny markers — **Quantize** (convert decimals to 8-bit integers) and **Dequantize** (convert back). At runtime, ONNX Runtime fuses those markers into fast 8-bit math automatically. Slightly larger on disk (`19.7 KB`), fastest here on both 4 cores and 1 core, and portable across CPUs, GPUs, and edge accelerators.

---

## 2. Speed, file size, and memory (Docker CPU)

Measured inside a lean `python:3.11-slim` Docker container (`Linux ARM64`, 4 virtual CPU cores, `onnxruntime 1.32.0`, zero PyTorch installed). Each model was profiled in its own fresh process before loading any dataset images so memory use never leaks between runs. Each timed call runs one full **4-rotation board pair** (`4 × 4 × 160 × 160` input → `4 × 1 × 10 × 10` output); latency is the **median** across 120 runs.

| Model format | File size | 4-core median / board | 1-core median / board | 4-core speed *(boards/sec)* | Peak memory |
|---|---:|---:|---:|---:|---:|
| **32-bit decimal (`FP32`)** *(baseline)* | `40.5 KB` | `7.72 ms` | `28.73 ms` | `129.5 /s` | `124.8 MB` |
| **8-bit Quantized Operator (`INT8 QOperator`)** | **`15.0 KB`** *(2.7× smaller)* | `3.28 ms` *(2.36×)* | `11.10 ms` *(2.59×)* | `304.9 /s` *(2.36×)* | **`109.6 MB`** *(-12%)* |
| **8-bit Quantize–Dequantize (`INT8 QDQ`)** | `19.7 KB` *(2.1× smaller)* | **`3.26 ms`** *(2.37×)* | **`10.95 ms`** *(2.62×)* | **`306.7 /s`** *(2.37×)* | **`109.6 MB`** *(-12%)* |

![Full-image CNN 32-bit versus 8-bit ONNX latency, throughput, and file size](reports/figures/full_image_int8_benchmark.png)

> *Scope note:* Timing measures ONNX Runtime model execution on synthetic 4-rotation inputs only. It excludes camera capture, image alignment, preprocessing, and human review, and exact speeds depend on the host CPU.

---

## 3. Did 8-bit compression hurt defect detection?

We evaluated all three models untouched on **500 unseen DeepPCB boards** (`50,000` grid cells: `3,117` defective, `46,883` clean). Each model's alert cutoff was chosen strictly on the 152 validation boards using the same rule (highest cutoff keeping at least 99% validation recall).

- **Escape rate** = percentage of real defective cells the model missed (lower is safer).
- **Overkill rate** = percentage of clean cells the model wrongly flagged for review (lower saves inspector time).

| Model format | Validation cutoff | Missed defects *(escape rate)* | False alarms *(overkill rate)* | Defect recall | Precision |
|---|---:|---:|---:|---:|---:|
| **32-bit decimal (`FP32`)** | `-2.1384` | `13 / 3,117` (`0.42%`) | `1,224 / 46,883` (`2.61%`) | `99.58%` | `71.72%` |
| **8-bit Quantized Operator (`INT8 QOperator`)** | `-2.1246` | `13 / 3,117` (`0.42%`) | `1,228 / 46,883` (`2.62%`) | `99.58%` | `71.65%` |
| **8-bit Quantize–Dequantize (`INT8 QDQ`)** | `-2.1246` | `13 / 3,117` (`0.42%`) | `1,228 / 46,883` (`2.62%`) | `99.58%` | `71.65%` |

*(Even without adjusting the cutoff — reusing FP32's exact `-2.1384` cutoff on both 8-bit models — the test result is identical: `13` missed and `1,228` false alarms.)*

---

## 4. How 8-bit quantization works (plain English)

1. **Standard models (`FP32`)** store every weight and intermediate activation as a 32-bit decimal — great for training, heavier than needed on a CPU.
2. **Calibration (no test data touched):** We pass all **152 validation boards** (`608` rotated views) through the trained network to measure the typical minimum and maximum numbers inside each layer.
3. **Static 8-bit conversion:** Using those measured ranges, weights and activations are mapped onto compact 8-bit whole numbers (`-128..127` and `0..255`). Modern CPUs can pack four 8-bit multiplies into the same hardware cycle as one 32-bit decimal — cutting file size and running ~2.4× faster without retraining.

---

## 5. Reproduce in Docker

```bash
# 1. Download DeepPCB (~85 MB)
python3 scripts/download_deeppcb.py

# 2. Optional: re-export 8-bit models calibrated strictly on validation boards
make quantize

# 3. Build lean CPU-only container and benchmark FP32 vs. INT8
make docker-bench
```

Or run a fast synthetic speed test without downloading DeepPCB:
```bash
docker build -t pcb-defect-onnx-benchmark:latest .
docker run --rm pcb-defect-onnx-benchmark:latest benchmark --mode synthetic --output /tmp/smoke.json
```

Raw measurements: [reports/context_int8_docker.json](reports/context_int8_docker.json) · Benchmark code: [src/pcb_inspect/benchmark.py](src/pcb_inspect/benchmark.py) · Model code: [src/pcb_inspect/model.py](src/pcb_inspect/model.py)
