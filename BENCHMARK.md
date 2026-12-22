# PCB / Surface-Defect Inspection + ONNX INT8 Benchmark (Dockerized)

A reproducible, edge-ready **automated optical inspection (AOI)** pipeline trained on **DeepPCB** (1,500 golden-die vs. tested PCB pairs across 6 metallization defect types), evaluated with **manufacturing inspection metrics** (**Escape Rate / FNR** vs. **Overkill Rate / FPR**) and benchmarked inside a lean **CPU-only Docker container** comparing **FP32 ONNX vs. Static INT8 Post-Training Quantization**.

---

## Executive Trade-Off Table (Verified in Docker on 50,000 Held-Out DeepPCB Tiles)

Measured inside `python:3.11-slim` (`Linux aarch64`, 4 vCPU, `onnxruntime 1.32.0`, isolated subprocess per variant for clean peak RSS) across **all 500 unseen DeepPCB test boards** (50,000 `64×64` inspection tiles: 3,117 defective, 46,883 OK) using frozen operating thresholds selected strictly on validation boards:

| Model Variant | Size (MB) | 4T p50 Latency | 1T p50 Latency | Throughput (Boards/s) | Peak RSS (MB) | Escape Rate (FNR) @ 20:1 Cost | Overkill Rate (FPR) @ 20:1 Cost | 6-Class Defect Macro-F1 | Delta vs. FP32 (Escape / F1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **FP32 ONNX** *(baseline)* | `0.596` | `0.180 ms` | `0.425 ms` | `81.2 /s` *(8,117 tiles/s)* | `196.5` | `1.35%` *(42/3,117)* | `3.24%` | `0.7863` | baseline |
| **INT8 Static (QOperator)** | **`0.180`** *(3.32× smaller)* | `0.106 ms` *(1.71×)* | **`0.179 ms`** *(2.37×)* | **`149.7 /s`** *(1.84×)* | **`160.6`** *(-18.3%)* | `1.38%` *(43/3,117)* | `3.29%` | **`0.7874`** | `+0.03 pp` / `+0.0011` |
| **INT8 Static (QDQ)** | `0.209` *(2.85× smaller)* | **`0.089 ms`** *(2.03×)* | `0.181 ms` *(2.35×)* | `146.4 /s` *(1.80×)* | `161.0` *(-18.1%)* | `1.38%` *(43/3,117)* | `3.29%` | **`0.7874`** | `+0.03 pp` / `+0.0011` |

> **Key Takeaway:** Static INT8 quantization (calibrated leak-free on 40 validation boards) delivers **1.84× higher board throughput**, **2.0–2.4× lower single-tile latency**, **3.32× smaller model artifact**, and **-18.3% lower container RAM** while costing literally **1 extra missed tile across 50,000 held-out tiles** (`+0.03 pp` escape rate) and **zero loss in 6-class defect Macro-F1**.

---

## Plain-English Overview (ELI10)

### 1. What problem does this solve?
Imagine checking thousands of tiny copper circuit boards coming off a factory line every minute. You have a **"Golden Template"** (a picture of a perfect board) and a **"Tested Photo"** of the board that just came out of the machine.
- You might think: *"Just subtract the two photos!"*
- **Why simple subtraction fails:** Real factory cameras wobble by 1–2 pixels and lights flicker slightly. On DeepPCB, **53.2% of completely healthy tiles** still have ≥10 noisy difference pixels along trace edges. A simple pixel-diff rule would throw away half your good boards!
- **Our solution:** Feed a tiny, fast neural network (`156K` parameters) three aligned images — `[Template, Tested, Signed Difference]` — so it learns the difference between **harmless camera wobble** and **real copper defects** (`open`, `short`, `mousebite`, `spur`, `spurious copper`, `pin-hole`).

### 2. Why Escape Rate vs. Overkill Rate (not just Accuracy)?
In a factory where 94% of tiles are healthy, a broken model that predicts *"Everything is OK!"* gets **94% accuracy** while letting **100% of broken boards ship to customers**. Instead, manufacturing teams track two asymmetric error rates:
- **Escape Rate (False Negative Rate):** *Defective parts that sneak past inspection and ship to customers.* Very expensive (field failures, recalls, customer trust) — weighted **20×** here.
- **False-Reject / Overkill Rate (False Positive Rate):** *Good parts mistakenly flagged as bad.* Wastes yield or clogs manual human re-inspection — weighted **1×** here.

### 3. Why ONNX Runtime + INT8 Quantization in Docker?
- **FP32 (32-bit floating point)** stores every model weight with 32 bits of decimal precision — great for training, overkill for factory edge CPUs.
- **Static INT8 Quantization** maps weights and activations into compact **8-bit integers** using a small calibration set, allowing modern CPU vector instructions (ARM Neon `sdot` / x86 AVX-VNNI) to run ~2× faster in ~3× less space.
- **Docker (`python:3.11-slim`, zero PyTorch at runtime)** guarantees identical reproducible latency, throughput, and memory measurements anywhere.

---

## Visual Results

### 1. Manufacturing Pareto Curve: Escape Rate vs. Overkill Rate
![Escape vs Overkill Curve](reports/figures/escape_vs_overkill.png)

*FP32, INT8 QOperator, and INT8 QDQ curves overlap almost identically across the entire operating range (ROC-AUC `0.9943` vs `0.9941`, PR-AUC `0.9517` vs `0.9516`).*

### 2. Dockerized ONNX Runtime FP32 vs. Static INT8 Benchmark
![ONNX INT8 Benchmark](reports/figures/onnx_int8_benchmark.png)

### 3. Root-Cause Defect Classification (Confusion Matrix & Inspection Gallery)
![Confusion Matrix](reports/figures/confusion_matrix_int8.png)

![Defect Inspection Gallery](reports/figures/defect_inspection_gallery.png)

*Notice the thin 1-pixel red/blue registration edges along normal vertical traces in the `mousebite` and `copper` rows — the CNN ignores camera wobble while flagging real metallization defects with 98.5%–100% confidence.*

---

## Operating-Point & Optical Stress Analysis (Held-Out Test Set)

All thresholds below were **frozen on the 152-board validation split** and evaluated untouched on the **500-board held-out test split**:

| Operating Policy | Frozen Threshold (`P_defect`) | FP32 Escape / Overkill | INT8 QOp Escape / Overkill | When to Choose |
|---|---:|---:|---:|---|
| **1% Escape SLA** (`<= 1%` val escape) | `0.075` | `0.87%` / `7.88%` | **`0.80%`** / `8.05%` | Safety-critical / high-value advanced packaging |
| **20:1 Cost-Optimal** *(default)* | `0.245` | `1.35%` / `3.24%` | `1.38%` / `3.29%` | Balanced high-volume manufacturing line |
| **Naive 0.50 Threshold** *(anti-pattern)* | `0.500` | `2.60%` / `2.19%` | `2.60%` / `2.22%` | Nearly **2× more escaped defects** than cost-optimal! |

**Optical Perturbation Stress Test** (10,000 held-out tiles perturbed with additional `±1 px` stage misalignment, `±8%` LED illumination drift, and Gaussian sensor noise):
- **FP32:** `1.46%` Escape Rate, `4.13%` Overkill Rate, `0.7810` Defect Macro-F1
- **INT8 QOperator:** `1.46%` Escape Rate, `4.11%` Overkill Rate, `0.7748` Defect Macro-F1

---

## Engineering Decisions & Root-Cause Iteration Log

1. **Leak-Free Board-Level Splits:** DeepPCB's official `trainval.txt` (1,000 boards across 7 layout groups) is split strictly by **board ID** (848 train / 152 val, stratified by PCB group), while `test.txt` (500 boards across 11 groups — including 4 unseen board families) is held out completely for final benchmarking. Validation boards are also used exclusively for threshold selection and Static INT8 activation calibration.
2. **Root-Cause Debugging of Boundary Label Noise:** Our initial tile labeler used a `min_defect_pixels=12` threshold, which stalled validation PR-AUC at `0.74` with `72.9%` overkill. Diagnostic inspection revealed **7.1% of "defective" tiles had <5 actual difference pixels** (empty padding corners of adjacent defect bounding boxes). Switching to **box-center / ≥50% box-overlap assignment** dropped ghost labels to **0.00%**, jumping validation PR-AUC from `0.74 → 0.948` and cutting overkill from `72.9% → 3.3%`.
3. **Domain-Specific Feature Engineering (Signed Difference Channel):** Replaced unsigned `|test - temp|` with `0.5 * (test - temp) + 0.5` in `[0, 1]`. This preserves copper polarity — directly distinguishing **missing copper** (`open`, `mousebite`, `pin-hole`) from **excess copper** (`short`, `spur`, `copper`) — while mapping cleanly to `QUInt8` without dynamic range waste.
4. **Quantization-Friendly Architecture (`PCBInspectNet`, 156,327 params):** Uses a full-resolution `stride=1` stem (preserving tiny 4×4 px pin-holes) followed by depthwise-separable residual blocks built strictly from `Conv2d + BatchNorm2d + ReLU` (no `SiLU`/`Hardswish`) for clean Conv-BN fusion and asymmetric `QUInt8` activation + per-channel symmetric `QInt8` weight quantization.
5. **Streaming Container Evaluation (10× Lower RAM):** Materializing 50,000 `float32` tensors simultaneously OOM-killed (`exit 137`) a 4 GB container; streaming 256-tile mini-batches directly from compact `uint8` tiles reduced peak evaluation memory to `<500 MB`.

---

## Project Structure

```text
pcb-defect-onnx-benchmark/
├── configs/default.yaml              # Reproducible splits, training, quantization & benchmark config
├── scripts/
│   ├── download_deeppcb.py           # Clones official DeepPCB dataset (1,500 paired boards)
│   └── run_pipeline.py               # End-to-end train -> export -> benchmark -> visualize
├── src/pcb_inspect/
│   ├── data.py                       # Leak-free board splits, box-center tiling, signed-diff & stress jitter
│   ├── model.py                      # 156K-param quantization-friendly PCBInspectNet
│   ├── metrics.py                    # Escape rate (FNR), Overkill rate (FPR), cost-optimal thresholds, Macro-F1
│   ├── train.py                      # PyTorch training + frozen validation operating-point selection
│   ├── export_onnx.py                # FP32 ONNX export, parity verification, Static INT8 QOperator & QDQ PTQ
│   ├── benchmark.py                  # Zero-PyTorch ONNX Runtime CPU profiler (isolated subprocess peak RSS)
│   └── visualize.py                  # Pareto curve, benchmark bars, confusion matrix, defect gallery
├── artifacts/                        # Exported FP32 & INT8 ONNX models + frozen validation thresholds
├── reports/                          # Verified Docker JSON results + generated PNG figures
├── tests/                            # Unit tests: leak-free splits, manufacturing metrics, ONNX INT8 parity
├── Dockerfile                        # Lean CPU-only python:3.11-slim ONNX Runtime benchmark container
├── Makefile                          # Single-command workflow targets
└── .github/workflows/ci.yml          # Ruff lint + pytest + Docker smoke benchmark in Linux CI
```

---

## Quickstart & Reproducibility

### 1. Reproduce the Dockerized Benchmark Directly (Fastest)
```bash
# Download DeepPCB (1,500 paired boards, ~85 MB)
python3 scripts/download_deeppcb.py

# Build lean CPU ONNX Runtime container and benchmark all 50,000 held-out test tiles
make docker-bench
```

Or run a quick synthetic latency/throughput smoke check without downloading DeepPCB:
```bash
docker build -t pcb-defect-onnx-benchmark:latest .
docker run --rm pcb-defect-onnx-benchmark:latest --mode synthetic --output /tmp/smoke.json
```

### 2. Full Training + Export + Benchmark Pipeline Locally (`uv`)
```bash
uv sync --python 3.11 --extra train --extra dev
make download
make train       # Trains PCBInspectNet on 848 boards, freezes thresholds on 152 val boards
make export      # Exports FP32 ONNX (parity < 1e-5) + Static INT8 QOperator & QDQ
make docker-bench
make visualize   # Regenerates all 4 charts in reports/figures/
make test        # Runs pytest (leak-free split, metrics, ONNX parity)
make lint        # Runs ruff linter
```
