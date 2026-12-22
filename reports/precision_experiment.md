# Reproduce the full-image inspection experiment

Run from the repository root with Python 3.11 and uv. The saved [selection](precision_selection.json) fixes the model and threshold. Evaluation uses both the supplied FP32 CNN and the INT8 QOperator baseline.

```bash
uv sync --extra train --extra dev
source .venv/bin/activate
python scripts/download_deeppcb.py
export PYTHONPATH=src OMP_NUM_THREADS=4
python scripts/precision_experiment.py evaluate
python scripts/plot_progress.py
```

Expect 13 misses and 1,224 false alerts in [the test report](precision_test.json). The ONNX input packs four rotations in a single batch. Preprocessing, inverse rotation, averaging and thresholding run outside the graph.

The plot script scores the first FP32 model on the same test cells, checks label alignment and verifies the 8-bit and final counts against the test report. It writes [checkpoint metrics](checkpoints.json) and both README charts. The curves sweep test scores for visualization only.

## Model selection

We compared candidates on 152 validation pairs. Each row below uses its own cutoff to reach 99.03% recall (10 missed cells). The [full selection report](precision_selection.json) includes all candidates and exact cutoffs.

| Candidate | Precision | False alarms |
|---|---:|---:|
| Original tile model with adjusted cutoff | 55.51% | 819 |
| Tree classifier using overlapping regions | 62.01% | 626 |
| CNN trained to locate defect centers | 56.12% | 799 |
| Average of center and cell CNN scores | 69.05% | 458 |
| **CNN trained to classify cells from full images** | **73.95%** | **360** |

The test comparison uses the original model’s default cutoff of 0.245, chosen with a missed cell weighted 20 times more heavily than a false alarm. The experimental cutoff applies to the average raw score across rotations. The two models use different score scales.

## Training configuration

| Decision | Setting and rationale |
|---|---|
| Image preparation | Treat pixels above 127 as bright and the rest as dark to ignore small variations within each group. Stack the reference, inspected image, reference minus inspected image and absolute difference. Average each channel over 4 × 4 blocks. |
| Local context | Five successive 3 × 3 convolutions let each score use an 11 × 11 neighborhood in the reduced image. Using 16 filters per layer limits computation. |
| Labels and loss | Train against the 10 × 10 grid derived from annotated boxes. Weighted binary cross-entropy gives positive cells a weight of 4 to account for rare defects. |
| Orientation | Random quarter turns and vertical flips expose the network to different trace directions. |
| Optimization | Train for 24 epochs in batches of 16 pairs. AdamW uses a cosine schedule from 0.003 toward 0.0002 for smaller updates late in training. |

The width, loss weight and training schedule were engineering choices. We did not test each setting independently.

## Repeat model selection

Use a separate checkout because these commands replace the model and reports. Seed 42 fixes the board split and grid CNN initialization. Training can vary by device.

```bash
python scripts/precision_experiment.py prepare
python scripts/pcb_context.py train
python scripts/pcb_context.py train --centers
python scripts/pcb_context.py export
python scripts/pcb_context.py export --centers
python scripts/precision_experiment.py select
python scripts/precision_experiment.py evaluate
```

## Compare CPU inference

After training and exporting, run `python scripts/compare_runtimes.py` from the repository root. The script needs the local PyTorch checkpoint (`data/processed/precision/cnn.pt`) and its matching export (`artifacts/context_cnn.onnx`).

We timed the same FP32 network on an Apple M4 Pro with four CPU threads. Each call processed all four rotations of one validation pair. After ten warm-up calls per runtime, we checked the raw scores on all 152 pairs, then alternated execution order over three passes. The largest absolute score difference was 0.00000787.

| Runtime | Median time per pair (456 calls each) |
|---|---:|
| PyTorch 2.16.0 | 6.87 ms |
| ONNX Runtime 1.32.0 | 7.90 ms |

These timings exclude file loading, image preparation and combining the predictions. Repeat on the deployment hardware before selecting a runtime.

## Interpreting the comparison

The new system recovered 36 missed cells and introduced six misses. Seven misses were common to both. Paired resampling of whole test images (5,000 draws) gave 95% intervals of +2.87 to +7.31 percentage points for precision and +0.57 to +1.39 for recall. These intervals cover image sampling only. Several design choices changed together, so their individual contributions remain uncertain.

[Return to the results and FAQ](../README.md)
