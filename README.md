# Detecting defects on printed circuit boards

A printed circuit board (PCB) connects electronic components through thin copper paths called traces. A gap can break a connection. A sliver of extra copper can join two paths that should stay separate.

**Where should an inspector look?** We compare an inspected board photo against a defect-free reference image of the same design using a full-image **convolutional neural network (CNN)** and flag suspicious cells on a 10 × 10 grid for human review.

**Result (500 unseen DeepPCB test boards, 50,000 grid cells):**
- **32-bit ONNX model (`FP32`, `40.5 KB`):** Caught **3,104 of 3,117 defective cells** (**99.58% recall**, `0.42%` escape rate, `13` missed) at **71.72% precision** (`1,224` false alarms) in `7.72 ms` per board pair on 4 CPU cores.
- **8-bit ONNX model (`INT8`, `15.0 KB`–`19.7 KB`):** Kept the **exact same 99.58% recall (`13` missed)** and **71.65% precision** (`1,228` false alarms — 4 extra across 50,000 cells), while running **2.37× faster** on 4 CPU cores (`3.26 ms` per board pair), **2.62× faster** on 1 CPU core (`10.95 ms`), **2.7× smaller**, and using **12% less memory** inside a CPU-only Docker container.

![The full-image CNN flags 12 cells for review on a test board. Nine contain defects. The final chart compares FP32 and two INT8 ONNX models.](reports/full-image-onnx.gif)

[Full 8-bit Docker benchmark](BENCHMARK.md) · [Saved Docker results](reports/context_int8_docker.json)

---

## Model at a glance

| Stage | Dimensions | What the model uses or returns |
|---|---|---|
| Source images | 2 images, `640 × 640` pixels each | Aligned grayscale reference and inspected board |
| Model input | `4 × 4 × 160 × 160` | Four rotations (`0°`, `90°`, `180°`, `270°`), each with 4 channels: reference, inspected, signed diff, absolute diff |
| Model output | `4 × 1 × 10 × 10` | One 10 × 10 grid of raw defect scores per rotation |
| Final decision | `10 × 10` grid | Average the four aligned grids; any cell at or above cutoff sends the board for human review |

We split [DeepPCB](https://github.com/tangsanli5201/DeepPCB) strictly by board pair so cells from the same board never cross splits. Calibration for 8-bit conversion and alert cutoff selection used validation boards only.

| Training | Validation | Held-out test |
|:---:|:---:|:---:|
| **848 boards** · learn defect patterns | **152 boards** · set alert cutoff & 8-bit calibration | **500 boards** · measure final performance |

---

## Why accuracy alone misleads here

Only **3,117 of 50,000 test cells** contained defects.
- Calling every cell clean gets **93.77% accuracy** and misses **100% of defects**.
- Flagging every cell catches all defects, but leaves **46,883 false alarms** (`6.23%` precision).

Our goal is to catch nearly every defective cell (**high recall / low escape rate**) while keeping the human review list short (**high precision**).

---

## Apples-to-apples comparison: 32-bit vs. 8-bit ONNX in Docker

Both models below are the **exact same trained full-image CNN**, exported from PyTorch to **Open Neural Network Exchange (ONNX)** format and timed inside a lean CPU-only Docker container (`python:3.11-slim`, Linux ARM64, 4 virtual CPU cores, zero PyTorch installed).

- **Quantized Operator (`QOperator`):** Swaps 32-bit layers directly for 8-bit CPU integer layers (smallest file: `15.0 KB`).
- **Quantize–Dequantize (`QDQ`):** Wraps standard layers with quantize/dequantize markers that ONNX Runtime fuses into 8-bit math at runtime (`19.7 KB`, fastest on 4 cores and portable across hardware engines).

| Model format | File size | 4-core time / board *(speedup)* | 1-core time / board *(speedup)* | Peak memory | Recall *(missed)* | Precision *(false alarms)* |
|---|---:|---:|---:|---:|---:|---:|
| **32-bit decimal (`FP32`)** | `40.5 KB` | `7.72 ms` *(1.00×)* | `28.73 ms` *(1.00×)* | `124.8 MB` | `99.58%` *(13)* | `71.72%` *(1,224)* |
| **8-bit Quantized Operator (`INT8 QOperator`)** | **`15.0 KB`** *(2.7×)* | `3.28 ms` *(2.36×)* | `11.10 ms` *(2.59×)* | **`109.6 MB`** *(-12%)* | **`99.58%`** *(13)* | `71.65%` *(1,228)* |
| **8-bit Quantize–Dequantize (`INT8 QDQ`)** | `19.7 KB` *(2.1×)* | **`3.26 ms`** *(2.37×)* | **`10.95 ms`** *(2.62×)* | **`109.6 MB`** *(-12%)* | **`99.58%`** *(13)* | `71.65%` *(1,228)* |

![Full-image CNN 32-bit versus 8-bit ONNX latency, throughput, and file size](reports/figures/full_image_int8_benchmark.png)

> **Scope note:** Every test board in DeepPCB contains at least one defect, so the healthy-board false alarm rate is **unknown** and must be measured on clean production boards before allowing automatic passes. Timing measures ONNX Runtime model execution on synthetic 4-rotation inputs only and excludes camera capture, alignment, preprocessing, and reviewer time.

---

## How a prediction becomes a review decision

Python resizes the reference and inspected images from `640 × 640` to `160 × 160`, builds four rotated copies (`0°`, `90°`, `180°`, `270°`), runs the CNN across all four unbroken boards in one batch, rotates the output `10 × 10` grids back upright, and averages them.

```mermaid
flowchart LR
    A["Reference and<br/>inspected board"] --> B["Full-image CNN at<br/>0°, 90°, 180°, 270°"]
    B --> C["Rotate 10×10 grids back<br/>Average scores per cell"]
    C --> D{"Any cell at or<br/>above cutoff?"}
    D -->|Yes| E["Flag for human review"]
    D -->|No| F["No alert"]
```

### Network architecture

Every convolution runs across the **entire unbroken `160 × 160` board** so traces stay connected across grid lines; the `10 × 10` grid is only formed at the very last layer (`MaxPool2d(16)`).

```mermaid
flowchart TD
    A["Full board + two difference maps · 4 × 160 × 160"]
    A --> B["Five 3 × 3 convolution blocks · 16 × 160 × 160<br/>Conv2d + BatchNorm2d + ReLU (padding 1)"]
    B --> C["Per-pixel defect score · 1 × 160 × 160<br/>1 × 1 Conv2d"]
    C --> D["10 × 10 grid score · 1 × 10 × 10<br/>MaxPool2d(16) keeps strongest signal per cell"]
```

[Model code](src/pcb_inspect/model.py) · [8-bit quantization & Docker benchmark](src/pcb_inspect/benchmark.py) · [Saved Docker results](reports/context_int8_docker.json)

---

## Quickstart

```bash
# 1. Download DeepPCB (~85 MB)
python3 scripts/download_deeppcb.py

# 2. Build the CPU-only Docker container and run the 32-bit vs. 8-bit benchmark
make docker-bench
```

Or run a fast synthetic speed smoke test in Docker without downloading the dataset:
```bash
docker build -t pcb-defect-onnx-benchmark:latest .
docker run --rm pcb-defect-onnx-benchmark:latest benchmark --mode synthetic --output /tmp/smoke.json
```

---

## Decision FAQ

1. **Why use a 10 × 10 grid if the CNN sees the whole board?**
   We do not cut up the board before the CNN. The 10 × 10 grid is formed at the last layer (`MaxPool2d(16)`) so the model points an inspector to the exact row and column to check instead of only saying "this board has a defect somewhere."
2. **Why include both a signed difference map and an absolute difference map?**
   Missing copper (open, mousebite, pin-hole) and extra copper (short, spur, spurious copper) shift brightness in opposite directions. Signed difference keeps that polarity; absolute difference highlights both equally.
3. **Why run the same network at four rotations (`0°`, `90°`, `180°`, `270°`)?**
   A copper notch can sit on a horizontal or vertical trace. Averaging four rotated views reduces orientation sensitivity.
4. **How was the alert cutoff chosen?**
   Strictly on the 152 validation boards, we picked the highest cutoff that kept at least 99% validation recall (`-2.1384` for 32-bit, `-2.1246` for 8-bit) and then evaluated untouched on the 500 test boards.
