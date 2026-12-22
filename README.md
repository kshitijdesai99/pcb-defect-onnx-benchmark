# Detecting defects on printed circuit boards

A printed circuit board (PCB) connects electronic components through thin copper paths called traces. A gap can break a connection. A sliver of extra copper can connect two paths that should stay separate.

**Where should an inspector look?** We compare a board image with a defect-free example of the same design and mark suspicious areas on a 10 × 10 grid. A single flag sends the board for human review.

**Result** — We found **3,104 of 3,117 defective cells (99.58% recall)**. Of the 4,328 cells we flagged, **71.72% contained a defect (precision)**. Inspectors would still need to check 1,224 false alarms.

![DeepPCB image 90100051. Compare a broken trace with the reference, follow it across the grid and check 12 flags against the labels.](reports/full-grid-inspection.gif)

[Run the experiment](reports/precision_experiment.md) · [Benchmark the original model](BENCHMARK.md)

## Final model at a glance

| Stage | Dimensions | What the model uses or returns |
|---|---|---|
| Source | 2 images, 640 × 640 pixels each | Aligned grayscale reference and inspected image |
| ONNX input | `4 × 4 × 160 × 160` | Four rotations, each with the two images and two maps showing changes |
| ONNX output | `4 × 1 × 10 × 10` | One grid of raw scores per rotation |
| Final result | `10 × 10` | Defect or clean for each 64 × 64 region of the original image |

We split [DeepPCB](https://github.com/tangsanli5201/DeepPCB) by image pair, keeping all 100 cells from each pair together.

| Training | Validation | Test |
|:---:|:---:|:---:|
| **848 pairs** · learn patterns | **152 pairs** · select model and cutoff | **500 pairs** · measure performance |

## What would happen without a model?

Only 3,117 of the 50,000 test cells contained defects. Calling every cell clean gives **93.77% accuracy** and misses every defect. Flagging every cell catches them all but leaves the inspector with 46,883 clean cells to check. Our goal was to catch nearly every defective cell while keeping that review list short.

## Four evaluation runs, two trained networks

**What changed between runs 1 and 2?** We kept the trained network and lowered the alert cutoff from **0.50 to 0.245**. For example, a cell scoring 0.30 passes in run 1 and triggers review in run 2. This caught **39 more defective cells** at the cost of **491 more false alarms**.

![Precision and recall for two simple rules, runs 1–2 at two cutoffs, run 3 with 8-bit arithmetic and run 4 with full images](reports/figures/evaluation-runs.png)

| Test checkpoint | Precision | Recall | Missed cells | False alarms |
|---|---:|---:|---:|---:|
| Call every cell clean | Undefined¹ | 0% | 3,117 | 0 |
| Flag every cell | 6.23% | 100% | 0 | 46,883 |
| Run 1 · Patch model (0.50) | 74.70% | 97.40% | 81 | 1,028 |
| Run 2 · Lower cutoff (0.245) | 66.94% | 98.65% | 42 | 1,519 |
| Run 3 · 8-bit model (0.245) | 66.59% | 98.62% | 43 | 1,542 |
| **Run 4 · Full-image model** | **71.72%** | **99.58%** | **13** | **1,224** |

¹ Precision divides correct flags by all flags. The first rule makes no flags.

## How we got there

1. **Learn from small patches.** We trained a convolutional neural network (CNN) in PyTorch to compare each patch with its reference. At a conventional cutoff of 0.50, it missed 81 defective cells.
2. **Catch more defects.** We counted a miss as 20 times as costly as a false alarm when choosing a cutoff on validation data. That weighting favored a lower cutoff.
3. **Process more patches per second.** Converting the first network to 8-bit arithmetic increased throughput **1.84×** in Docker. At the same 0.245 cutoff, it missed one more cell and raised 23 more false alarms than run 2.
4. **Look across grid lines.** On validation images, 338 of 474 false alarms bordered a defective cell. A cropped patch hides how a copper trace continues across that boundary. We trained a second CNN on complete image pairs so it could see both sides. At 99.03% validation recall, it produced 360 false alarms versus 819 for the first 8-bit network with its cutoff adjusted to match that recall. On the test set, run 4 missed 30 fewer defective cells and raised 318 fewer false alarms than run 3.

Several choices changed together, including the training objective. We measured their combined effect. [See all validation experiments](reports/precision_experiment.md#model-selection).

### Could a different cutoff reach 85% precision?

![Precision versus recall across cutoffs, with a close-up from 97 to 100 percent recall](reports/figures/precision-recall-by-run.png)

Runs 1 and 2 appear as two dots on the same blue curve because they use the same scores. Moving right catches more defective cells. Moving up makes a larger share of flags correct. The star marks our stretch goal of **85% precision at 99.58% recall**. No curve reaches it. With 3,104 correct flags, we would need to eliminate at least **677 false alarms**. We used these test curves to describe performance after selection.

**What this means for review.** Both models flagged all 500 test boards. Every board had a defect, so we cannot estimate how often a clean board would go to review. The 8-bit model remains the software default pending tests on clean boards, new layouts and end-to-end inspection time.

[Checkpoint data](reports/checkpoints.json) · [Test report](reports/precision_test.json) · [Final model](artifacts/context_cnn.onnx)

## What we trained

We trained both networks in **PyTorch** and exported their weights and operations to **Open Neural Network Exchange (ONNX)**. This portable format lets ONNX Runtime run the models on a CPU without installing PyTorch for inference.

| Specification | Patch CNN · runs 1–3 | Full-image CNN · run 4 |
|---|---|---|
| Input per example | 3 × 64 × 64 · reference, inspected patch, signed difference | 4 × 160 × 160 per view · same channels plus absolute difference |
| Network | 8 depthwise separable blocks, global average pooling, linear classifier | 5 convolution blocks, 1 × 1 scoring layer, max pooling |
| Output | 7 scores per patch · clean or one of six defect types | 10 × 10 scores per view · one per cell |
| Alert score | 1 minus the probability of clean | Mean raw score across four aligned views |
| Training loss | Weighted cross-entropy · defect weight 2.5, label smoothing 0.02 | Binary cross-entropy · defect weight 4 |
| AdamW training | 22 epochs · batch of 128 patches · initial learning rate 0.002 | 24 epochs · batch of 16 pairs · initial learning rate 0.003 |

## Did exporting the model make it faster?

On an Apple M4 Pro, the same trained network took **6.87 ms in PyTorch** and **7.90 ms in ONNX Runtime** per image pair. ONNX Runtime took about **15% longer** on this CPU. The [timing comparison](reports/precision_experiment.md#compare-cpu-inference) covers only the network calculation.

The [8-bit throughput test](BENCHMARK.md) compared two versions of the first network inside ONNX Runtime. It measured the effect of reducing numerical precision from 32-bit floating point to 8-bit integers.

## How a prediction becomes a review decision

Python prepares four rotated views of the image pair. After ONNX Runtime scores each view, Python aligns the grids with the original image and averages the four scores for each cell.

```mermaid
flowchart LR
    A["Reference and<br/>inspected image"] --> B["Same CNN at<br/>0°, 90°, 180°, 270°"]
    B --> C["Rotate grids back<br/>Average scores per cell"]
    C --> D{"Any cell at or<br/>above cutoff?"}
    D -->|Yes| E["Human review"]
    D -->|No| F["No alert"]
```

### Network architecture

For each rotation, the network learns local patterns, scores each location and keeps the strongest score in each cell. Sizes below use channels × height × width.

```mermaid
flowchart TD
    A["Two images and two difference maps · 4 × 160 × 160"]
    A --> B["Five pattern recognition blocks · 16 × 160 × 160<br/>Each uses 3 × 3 convolution, batch normalization and ReLU"]
    B --> C["One score per location · 1 × 160 × 160<br/>1 × 1 convolution"]
    C --> D["One score per cell · 1 × 10 × 10<br/>16 × 16 max pooling with stride 16"]
```

[Network code](scripts/pcb_context.py) · [Training settings and reproduction steps](reports/precision_experiment.md) · [Evaluation code](scripts/precision_experiment.py)

## Decision FAQ

1. **How does a defect near a grid line count?**

   A cell is defective if it contains the center of an annotated defect box or at least half its area. In the animation, the gap sits on the boundary between rows 6 and 7 in column 4. The model flags both cells. Only row 6 contains the center of the defect box, and row 7 covers less than half the box, so the second flag counts as a false alarm.

2. **Why include two difference maps?**

   A notch and an extra piece of copper can change brightness in opposite directions. One map keeps that distinction. The other highlights both changes equally.

3. **Why reduce the image size and then keep the strongest score?**

   Averaging each 4 × 4 block reduces the number of locations to process by a factor of 16. Fine details can fade. At the output, max pooling keeps a strong local signal from being diluted by the rest of a clean-looking cell.

4. **Why give defective cells more weight during training?**

   Only 5,740 of 84,800 training cells had defects. We used weighted binary cross-entropy so an equally confident error on a defective cell costs four times as much as one on a clean cell.

5. **Why run the same network at four angles?**

   The same notch can appear on a horizontal or vertical trace. Averaging four views reduces dependence on any one orientation, at the cost of processing four views per pair.

6. **How did we choose the cutoff?**

   We wanted fewer false alarms while catching at least 99% of defective validation cells. We chose the highest raw score cutoff that met that goal, **−2.1384**. The 99.58% recall was measured afterward on the test set.
