# PCB inspection with ONNX inference

Compare a printed circuit board with its defect-free reference. **If any cell looks defective, send the board for human review.**

## Whole-board CNN at a glance

| Stage | Size | What it represents |
|:---|:---|:---|
| **Image pair** | 2 × 640 × 640 | Inspected board and matching reference |
| **ONNX input** | `4 × 4 × 160 × 160` | Four rotations, each with the two images and their signed and absolute differences |
| **ONNX output** | `4 × 1 × 10 × 10` | One grid of raw defect scores per rotation |
| **Final prediction** | **10 × 10** | Align and average the scores, then classify each of 100 cells as defective or clean |

**DeepPCB · 1,500 image pairs**

| Training | Validation | Test |
|:---:|:---:|:---:|
| **848** pairs | **152** pairs | **500** pairs |
| Learn model weights | Select model and cutoff | Measure precision and recall |

## Results on the same 500 test pairs

The whole-board CNN caught **30 more defective cells** and raised **318 fewer false alarms** than the tile classifier.

| System | Precision | Recall | Missed cells | False alerts |
|---|---:|---:|---:|---:|
| INT8 tile classifier · default | 66.59% | 98.62% | 43 | 1,542 |
| **FP32 whole-board CNN · experiment** | **71.72%** | **99.58%** | **13** | **1,224** |

The CNN caught **3,104 of 3,117 defective cells** (recall). Of its **4,328 alerts**, 3,104 were correct (precision). Reaching 85% precision at that count would require eliminating another 677 false alerts.

> **Review workload** · Both systems flagged all 500 test boards. Every board contained defects, so the healthy-board review rate remains unknown.

## Why we changed the model

The original CNN compared each 64×64 tile with its reference in isolation. Lowering the alert threshold caught eight more defective cells on validation, but added 345 false alerts. We looked at where the errors occurred.

**338 of 474 original false alerts overlapped a defect box.** A defect can cross a grid line while only one cell contains its center or at least half its area. We kept the labels and let the model see neighboring pixels before assigning scores.

```mermaid
flowchart LR
    A["Reference + inspected image<br/>640 × 640 each"] --> B["Compare across grid lines<br/>One CNN, four rotations"]
    B --> C["Undo rotations<br/>Average 100 cell scores across views"]
    C --> D["Any cell at or above cutoff?<br/>Send board for review if yes"]
```

## Inside the network

Each view contains the reference, inspected image, signed difference and absolute difference. Dimensions below are height × width × channels.

```mermaid
flowchart TD
    A["Input · 160 × 160 × 4"] --> B["5 × (3×3 convolution → batch normalization → ReLU)<br/>160 × 160 × 16"]
    B --> C["1×1 convolution · 160 × 160 × 1"]
    C --> D["16×16 max pooling · stride 16"]
    D --> E["10 × 10 × 1 · one raw score per cell"]
```

[Reproduce the experiment](reports/precision_experiment.md) · [ONNX model](artifacts/context_cnn.onnx) · [Test results](reports/precision_test.json) · [Original Docker and INT8 benchmark](BENCHMARK.md)

## Decision FAQ

1. **Why a binary CNN?**

   Reviewers need a location first. A single defect score per cell fits that task. The original model remains available for six-way defect classification.

2. **Why this model over the alternatives?**

   At 99.03% validation recall, whole-board training reached 73.95% precision. Overlapping windows with a tree classifier reached 62.01%, and averaging the grid and defect-center CNNs reached 69.05%.

3. **Why four channels and a smaller input?**

   Thresholding pixels above 127 suppresses small grayscale variations. The signed difference keeps the direction of change, and the absolute difference highlights either direction. Averaging 4×4 blocks cuts spatial work while keeping 16×16 samples per cell.

4. **Why five layers and 16 channels?**

   Five 3×3 filters in sequence see an 11×11 neighborhood. Sixteen channels keep the model small. Padding preserves alignment, batch normalization stabilizes activations, and ReLU lets layers learn nonlinear patterns.

5. **Why max pooling?**

   A 1×1 convolution combines features at each location. Taking the maximum across one cell preserves a small, strong signal that averaging could dilute.

6. **Why weight defects 4×?**

   Only 5,740 of 84,800 training cells were defective. We trained against 1 for a defective cell and 0 for a clean cell. Weighted binary cross-entropy gives positive labels four times the weight.

7. **Why this training schedule?**

   AdamW adapts updates per weight. Cosine decay lowers the learning rate from 0.003 toward 0.0002 for smaller late updates. We used 24 epochs and batches of 16 as a fixed training budget. These settings, width and class weight were engineering choices without individual tuning studies.

8. **Why rotate and flip?**

   Traces run in different directions. Training used quarter turns and random flips. At inference we average four aligned views to reduce sensitivity to orientation. This adds compute.

9. **Why a cutoff of −2.1384?**

   We chose the highest raw score threshold retaining at least 99% validation recall. The 99.58% test recall was an observed result. The original 0.245 cutoff uses a different score scale and a 20-to-1 miss cost.

10. **Why keep the default?**

    The FP32 experiment still needs latency measurements and fresh healthy boards and layouts. Repeated benchmark use limits how well the result predicts production performance.
