# PCB inspection with ONNX inference

Given a photo of a printed circuit board (PCB) and a matching defect-free reference, **where should an inspector look?** The model marks suspicious areas on a 10 × 10 grid. Under our review policy, one flagged cell is enough to send the board to a person.

![PCB inspection walkthrough showing a notch in a copper trace, six correct flags and one false alarm](reports/pcb-inspection.gif)

[Download the 40-second walkthrough (MP4)](reports/pcb-inspection.mp4?raw=1) · [Run the experiment](reports/precision_experiment.md) · [Run the CPU benchmark](BENCHMARK.md)

## From two images to 100 decisions

A convolutional neural network (CNN) learns to recognize local patterns such as a notch in a copper trace. The experimental model processes the **two complete images together**, so a pattern can extend across a grid line. The grid tells us where to report the result.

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

## Why we changed the design

**First, we optimized speed.** The original model inspects one 64 × 64 tile at a time and can identify six defect types. Converting its weights from 32-bit floating point (FP32) to 8-bit integers (INT8) increased CPU throughput **1.84×** in Docker, with one additional missed cell on the test set.

**Then we tried to catch more defects.** Lowering the original model’s alert threshold caught eight more defective cells on validation but added 345 false alarms. At the original threshold, 338 of 474 false alarms touched a labeled defect. We wanted to see whether the model could make better decisions if it could follow a trace across a tile boundary.

**We tested a model that scores all 100 cells together.** It predicts defect presence only. At 99.03% validation recall, it raised 360 false alarms versus 819 for the original model adjusted to the same recall. We selected it for the test comparison.

## Results on 50,000 test cells

| Model | Recall | Precision | Missed cells | False alarms |
|---|---:|---:|---:|---:|
| Original · INT8 tiles, default cutoff | 98.62% | 66.59% | 43 | 1,542 |
| **Experiment · FP32 full images** | **99.58%** | **71.72%** | **13** | **1,224** |

- **Recall** — The experiment found 3,104 of 3,117 defective cells.
- **Precision** — Of 4,328 flagged cells, 3,104 were defective. Reaching 85% with the same number of correct flags would require 677 fewer false alarms.

Both systems flagged all 500 test boards. Every board had a defect, so we cannot estimate how often a clean board would go to review. The INT8 model remains the default pending tests on clean boards, new layouts and CPU timing for the experimental model.

[Validation comparison](reports/precision_experiment.md#model-selection) · [Test counts](reports/precision_test.json) · [Download the experimental model](artifacts/context_cnn.onnx)

## How inference works

ONNX is the file format for the trained network. ONNX Runtime runs it on the CPU. The surrounding Python code prepares the images and combines the predictions.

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
