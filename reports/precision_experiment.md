# Reproduce the whole-board CNN

Run from the repository root with Python 3.11 and uv. The saved [selection](precision_selection.json) fixes the model and threshold. Evaluation uses both the supplied FP32 CNN and the INT8 QOperator baseline.

```bash
uv sync --extra train --extra dev
source .venv/bin/activate
python scripts/download_deeppcb.py
export PYTHONPATH=src OMP_NUM_THREADS=4
python scripts/precision_experiment.py evaluate
```

Expect 13 misses and 1,224 false alerts in [the test report](precision_test.json). The ONNX input packs four rotations in a single batch. Preprocessing, inverse rotation, averaging and thresholding run outside the graph.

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

## Interpreting the comparison

The new system recovered 36 missed cells and introduced six misses. Seven misses were common to both. Paired resampling of whole test images (5,000 draws) gave 95% intervals of +2.87 to +7.31 percentage points for precision and +0.57 to +1.39 for recall. These intervals cover image sampling only. Several design choices changed together, so their individual contributions remain uncertain.

[Return to the results and FAQ](../README.md)
