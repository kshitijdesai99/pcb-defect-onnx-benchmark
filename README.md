# PCB inspection with ONNX inference

Where does a printed circuit board differ from a known-good example? A convolutional neural network (CNN) compares the two images and marks suspicious areas on a grid. **One flagged cell sends the board for human review.**

## Whole-board CNN at a glance

We run the trained model with ONNX Runtime. Each pass covers the entire board.

| Stage | Size | What it represents |
|:---|:---|:---|
| **Image pair** | 2 × 640 × 640 | Inspected board and matching reference |
| **ONNX input** | `4 × 4 × 160 × 160` | 4 rotations × 4 image layers per view × height × width |
| **ONNX output** | `4 × 1 × 10 × 10` | 4 rotations × 1 score grid per view × rows × columns |
| **Final prediction** | **10 × 10** | One decision per cell, defective or clean |

**DeepPCB · 1,500 image pairs**

| Training | Validation | Test |
|:---:|:---:|:---:|
| **848** pairs | **152** pairs | **500** pairs |
| Learn defect patterns | Choose the model and alert threshold | Measure misses and false alarms |

## Results on the same 500 test pairs

The whole-board CNN caught **30 more defective cells** and raised **318 fewer false alarms** than the tile classifier.

| System | Precision | Recall | Missed cells | False alerts |
|---|---:|---:|---:|---:|
| INT8 tile classifier · default | 66.59% | 98.62% | 43 | 1,542 |
| **FP32 whole-board CNN · experiment** | **71.72%** | **99.58%** | **13** | **1,224** |

- **Recall** asks how many defective cells we caught. We found 3,104 of 3,117.
- **Precision** asks how many flags were correct. Of 4,328 flagged cells, 3,104 had defects.
- **Remaining goal** — To reach 85% precision while keeping those 3,104 hits, we need 677 fewer false alarms.

> **Board-level limit** — Both systems flagged all 500 boards. All had defects, so this test cannot tell us how often a good board would go to review.

## Why we changed the model

Imagine a break in a copper trace right at a grid line. The original CNN saw one 64×64 tile at a time. Each tile showed only part of the break.

**Could we just lower the alert threshold?** On validation, that caught 8 more defective cells at the cost of 345 extra false alarms.

**Where did the false alarms occur?** Of the original 474 false alarms, 338 touched a marked defect. A cell counts as defective if it contains the defect’s center or at least half its area. A sliver in the next cell may still count as clean.

We kept the same scoring rules and changed what the CNN could see. It now looks across tile boundaries before scoring each cell.

```mermaid
flowchart LR
    A["Board + reference"] --> B["Run one CNN at<br/>0°, 90°, 180°, 270°"]
    B --> C["Rotate grids back<br/>Average each cell’s four scores"]
    C --> D{"Any score at<br/>or above cutoff?"}
    D -->|Yes| E["Human review"]
    D -->|No| F["No alert"]
```

## Inside the network

The CNN looks for local patterns, scores each location, then keeps the strongest signal in each cell. The diagram follows one view, with dimensions in height × width × channels.

```mermaid
flowchart TD
    A["Two images + two difference maps<br/>160 × 160 × 4"] --> B["Learn patterns in five blocks<br/>Each uses 3×3 convolution → batch normalization → ReLU<br/>160 × 160 × 16"]
    B --> C["Score each location<br/>1×1 convolution · 160 × 160 × 1"]
    C --> D["Keep the strongest score per cell<br/>16×16 max pooling · stride 16"]
    D --> E["10 × 10 × 1 · one raw score per cell"]
```

[Reproduce the experiment](reports/precision_experiment.md) · [ONNX model](artifacts/context_cnn.onnx) · [Test results](reports/precision_test.json) · [Original Docker and INT8 benchmark](BENCHMARK.md)

## Decision FAQ

1. **What does the CNN predict?**

   A reviewer needs to know where to look. Each cell gets a yes-or-no decision about whether it contains a defect. The original model can also identify six defect types.

2. **Why choose the whole-board CNN?**

   We compared models that caught the same share of defective cells on validation (99.03% recall). The whole-board CNN had the fewest false alarms.

   - **73.95% precision** with the whole-board CNN
   - **69.05%** by averaging two CNNs trained to find defective cells and defect centers
   - **62.01%** with a tree classifier looking at overlapping regions

3. **Why use four input channels?**

   Imagine a gap in a bright copper trace. Each channel is an image that answers one question.

   - **Reference** — What should the trace look like?
   - **Inspected image** — What does it look like now?
   - **Signed difference** — Did a spot get darker, like the gap, or brighter?
   - **Absolute difference** — Where did anything change, in either direction?

   We first convert pixels to dark or bright using a cutoff of 127. That way, two slightly different shades of white still match.

4. **Why shrink the images before running the CNN?**

   We average each 4×4 block into one value. That reduces 640×640 to 160×160, giving the CNN 16 times fewer locations to process. Each grid cell still has 16×16 samples, though very small details can fade.

5. **Why five convolution blocks with 16 channels?**

   Each 3×3 convolution expands how far the model can see. By the fifth block, each location draws on an 11×11 neighborhood, even across grid lines. The 16 channels let the network learn several patterns while keeping the model small.

6. **Why use max pooling?**

   A tiny gap might produce one strong score in a mostly clean cell. Averaging could hide it. Max pooling keeps the highest score in that cell.

7. **How did we train when most cells were clean?**

   Only 5,740 of 84,800 training cells had defects. We used weighted binary cross-entropy, so an equally confident mistake costs four times as much on a defective cell as on a clean one.

   - **Training budget** — 24 passes through the data (epochs), 16 image pairs per batch.
   - **Optimizer** — AdamW adjusts updates for each weight. A cosine schedule reduced the learning rate from 0.003 toward 0.0002 for finer adjustments near the end.

   We chose the training budget, model width and class weight without separate experiments to find the best value for each.

8. **Why inspect the same board four times?**

   A gap can run horizontally or vertically. During training we rotated and flipped images so the CNN saw both. During inspection we average four rotations to reduce the influence of orientation. That costs four model evaluations per board.

9. **Why set the alert threshold to −2.1384?**

   Higher cutoffs reduce false alarms but can miss defects. We chose the highest cutoff that still caught at least 99% of defective validation cells. The cutoff is a raw model score, so it can be negative. On test data, recall reached 99.58%.

10. **Why is the original model still the default?**

    We need to time the new model and test it on healthy boards and unfamiliar layouts. We have compared several ideas on this benchmark, so fresh data will give a better estimate of production performance.
