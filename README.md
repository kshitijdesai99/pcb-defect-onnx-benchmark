# Detecting defects on printed circuit boards

A printed circuit board (PCB) connects electronic components through thin copper paths called traces. A gap can break a connection. A sliver of extra copper can connect two paths that should stay separate.

**Where should an inspector look?** We compare a board image with a defect-free example of the same design and mark suspicious areas on a 10 × 10 grid. A single flag sends the board for human review.

On 500 test images, the new model **reduced missed defective cells from 43 to 13** while also **cutting false alarms from 1,542 to 1,224**.

![PCB inspection walkthrough showing a notch in a copper trace, six correct flags and one false alarm](reports/pcb-inspection.gif)

[Run the experiment](reports/precision_experiment.md) · [Benchmark the original model](BENCHMARK.md)

## Why we changed what the model sees

**1. Start with small patches.** The original model checks each 64 × 64 patch independently and can identify six defect types. When a trace crosses a patch boundary, the model cannot see how it continues on the other side.

**2. Test a more sensitive setting.** Lowering the alert threshold caught eight more defective cells on validation but added 345 false alarms. At the original threshold, 338 of 474 false alarms bordered a labeled defect. Could seeing both sides of a boundary help?

**3. Train on complete image pairs.** We used PyTorch to train a convolutional neural network (CNN) to recognize patterns such as a notch in a trace. It sees the complete board image and reference together and predicts whether each of 100 cells contains a defect. At the same 99.03% validation recall, it raised 360 false alarms versus 819 for the adjusted original model. We selected it for testing.

**4. Run the trained model outside PyTorch.** We exported its learned weights and operations to Open Neural Network Exchange (ONNX), a portable model format. ONNX Runtime loads that file and makes predictions on a CPU. We [measured speed separately](#did-exporting-the-model-make-it-faster).

## From two images to 100 decisions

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

## Results on 50,000 test cells

| Model | Recall | Precision | Missed cells | False alarms |
|---|---:|---:|---:|---:|
| Original · INT8 tiles, default cutoff | 98.62% | 66.59% | 43 | 1,542 |
| **Experiment · FP32 full images** | **99.58%** | **71.72%** | **13** | **1,224** |

- **Recall** — The experiment found 3,104 of 3,117 defective cells.
- **Precision** — Of 4,328 flagged cells, 3,104 were defective. Reaching 85% with the same number of correct flags would require 677 fewer false alarms.

Several design choices changed together, so these results measure the combined effect.

Both systems flagged all 500 test boards. Every board had a defect, so we cannot estimate how often a clean board would go to review. The INT8 model remains the default pending tests on clean boards, new layouts and end-to-end inspection time.

[Validation comparison](reports/precision_experiment.md#model-selection) · [Test counts](reports/precision_test.json) · [Download the experimental model](artifacts/context_cnn.onnx)

## Did exporting the model make it faster?

On an Apple M4 Pro, the same trained network took **6.87 ms in PyTorch** and **7.90 ms in ONNX Runtime** per image pair. ONNX Runtime took about **15% longer** on this CPU. The [timing comparison](reports/precision_experiment.md#compare-cpu-inference) covers only the network calculation.

The **1.84× throughput gain** in the [original Docker benchmark](BENCHMARK.md) came from a different change. We reduced the original model’s numerical precision from 32-bit floating point to 8-bit integers. Both versions ran in ONNX Runtime. The faster version missed one additional defective cell.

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

   A cell is defective if it contains the center of an annotated defect box or at least half its area. In the video, the model catches the notch in row 3, column 3. The flag directly below counts as a false alarm.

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
