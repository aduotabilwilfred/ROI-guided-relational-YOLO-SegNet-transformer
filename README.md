# Finding and outlining bone tumours in X-rays

A rebuild of the ROI-guided relational YOLO-SegNet transformer (Natarajan et al.,
Scientific Reports 16:14603, 2026), trained and tested on the public BTXRD
dataset.

**Author:** Eastwood & Otabil

This is a research model. It is not for use with patients.

## Results

557 test X-rays (280 with a tumour, 277 normal). Each figure is the average of two
training runs with different seeds. A missed tumour counts as Dice 0. Both models
outline up to five tumours per X-ray.

| | Ours (12.3M parameters) | YOLOv8s-seg |
|---|---|---|
| Dice (95% interval) | **0.582** (0.541 to 0.624) | 0.562 (0.523 to 0.601) |
| Normal X-rays left clean | 97.5% | 95.3% |
| AUC, tumour or normal | 0.969 | 0.940 |
| Accuracy at a 0.5 cut-off | 89.9% | 79.8% |

Ours minus YOLOv8s-seg: Dice +0.021, 95% interval -0.010 to +0.054. The interval
includes zero, so the difference is not statistically significant. A 0.5 cut-off
does not suit YOLO's scores, so compare the AUC rather than the accuracy.

**The first result was 0.559** (YOLOv8s-seg 0.530), with both models limited to one
tumour per X-ray. The limit of five was then chosen on the validation images and scored
on the same test images, so 0.582 is a follow-up, not a fresh test. Nothing was trained
again, and no other row of the table changed.

Every number is in [expected.json](reproduce/expected.json), and those of the first
result in [expected_one_tumour.json](reproduce/expected_one_tumour.json).

## Reproduce

| Goal | Notebook | Time on Kaggle |
|---|---|---|
| Check the reported scores with the saved models | [2_test.ipynb](reproduce/2_test.ipynb) | about 15 minutes |
| Train everything again | [1_train.ipynb](reproduce/1_train.ipynb) | about 6 hours, two T4 GPUs |

Upload the notebook to Kaggle and follow its first cell. The first gives the
reported scores within rounding. The second gives similar scores, not equal ones,
because GPU training is not exactly repeatable.

**Trained models:** [Hugging Face](https://huggingface.co/wills004/lightweight-roi-guided-yolo-segnet-transformer-for-bone-tumor-segmentation).
`2_test.ipynb` downloads our two. The YOLOv8s-seg models we trained for comparison are
not published, so checking that comparison means training them with `1_train.ipynb`.

The same steps by hand:

```bash
pip install -r requirements.txt && pip install -e .
python -m kokorantumi.cli prepare --raw /path/to/BTXRD
python -m kokorantumi.cli train --run ema_seed44     # and the three other runs
python -m kokorantumi.cli select                     # confidences, validation images
python -m kokorantumi.cli test --confidences selected
```

With our downloaded models saved as `outputs/runs/ema_seed44/fold_5/best.pt` and
`outputs/runs/ema_seed45/fold_5/best.pt`, use `test --ours-only` and then `check`
instead of the last three commands.

For the first result, add `--max-tumours 1` to `test`, and
`--expected reproduce/expected_one_tumour.json` to `check`.

All settings are in [reproduce/config.yaml](reproduce/config.yaml), and the code
reads that file. The data is the
[Kaggle copy of BTXRD](https://www.kaggle.com/datasets/mohamedmgdan/bone-tumor-x-ray-with-object-detection)
(`images/`, `Annotations/`, `dataset.csv`).

## What is where

| Folder | Contents |
|---|---|
| `reproduce/` | Settings, reported scores and the two notebooks |
| `src/kokorantumi/` | The code behind the reported results, and nothing else |
| `tests/` | `python -m pytest` |
| `docs/` | [Equations](docs/equations.md) and [differences from the paper](docs/differences.md) |
| `references/` | The paper |
| `archive/` | [Earlier experiments and the first pipeline](archive/README.md), not needed to reproduce |

Inside `src/kokorantumi/`:

| Part | Contents |
|---|---|
| `cli.py`, `settings.py`, `config.py` | The commands, and the reader for `reproduce/config.yaml` |
| `data/` | `btxrd.py` reads the raw files, `labels.py` outlines and resizing, `splits.py` the 70/15/15 split, `filtering.py` the Savitzky-Golay filter, `dataset.py` loading and augmentation |
| `models/` | `network.py` our model, `attention.py` BiFormer attention, `yolo_baseline.py` YOLOv8s-seg |
| `training/` | `train.py` the training loop, `losses.py`, `ema.py` weight averaging |
| `evaluation/` | `metrics.py`, `predict.py`, and `final_test.py` for the confidences, final test and check |

## Limits

- The model misses tumours: 56 and 43 of the 280 tumour X-rays at a 0.5 cut-off,
  for seeds 44 and 45. Small tumours are missed most.
- With several tumours in one X-ray it can still miss one, or outline a place without a
  tumour.
- One dataset, with no patient IDs. Near-identical X-rays are kept together, but two
  different X-rays of one patient could still be in different parts.
- The same test images were used in earlier comparisons, and twice for the final models:
  with one tumour per X-ray, then with up to five.

## Licence

Copyright (C) 2026 Eastwood & Otabil. [GNU AGPL-3.0](LICENSE), because the model is
built on Ultralytics YOLOv8, which uses that licence. Versions before 27 December 2026
were released under [MIT](LICENSE-MIT), and that notice still covers the code from them.
