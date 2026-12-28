# Archive

Nothing here is needed to reproduce the reported results. It is kept as a record of
what was tried.

## experiments/

The experiments that led to the final model. Their notebooks check out commit
`8a38be5`, the last version that still contained all of this code, so they still run
(`several_tumours` checks out `bd34a38`).
To browse that version: `git checkout 8a38be5`.

| Notebook | Question | Result |
|---|---|---|
| `kokorantumi_kaggle` | Five folds, first version against YOLOv8s-seg | Dice 0.529 and 0.527, difference -0.003 (-0.018 to +0.012) |
| `kokorantumi_holdout` | First version on the 70/15/15 split | Test Dice 0.514 (0.469 to 0.559) |
| `kokorantumi_models` | Other networks on the same test images, one run each | YOLOv8s-seg 0.552, YOLO11s-seg 0.534, U-Net 0.332, SegFormer-B0 0.248 |
| `kokorantumi_boxes` | Where is Dice lost? (validation) | 0.856 with true boxes, 0.562 with the detector's. 70% of the gap is tumours with no box or a box in the wrong place |
| `kokorantumi_tta` | Average with the mirrored X-ray (validation) | -0.015 (-0.041 to +0.012), dropped |
| `kokorantumi_rescue` | Use a weak box when the classifier says tumour | Test Dice 0.514 to 0.543, but false masks 2.5% to 5.8%, dropped |
| `kokorantumi_oversample` | Show small tumours three times as often, two seeds (validation) | +0.009 (-0.014 to +0.032), dropped |
| `kokorantumi_ema` | Average the weights, two seeds (validation) | +0.021 (+0.000 to +0.044), **kept** |
| `kokorantumi_final` | Final test, one tumour per X-ray | Test Dice 0.559, YOLOv8s-seg 0.530 |
| `several_tumours` | Outline up to five tumours per X-ray, same models | Test Dice 0.582, YOLOv8s-seg 0.562, false masks unchanged, **kept** |

Retraining the first version with another seed moved validation Dice from 0.562 to
0.603, so differences of about 0.04 between single runs can be chance.

`code/` holds the modules only these experiments used, including FHEO, which was
written but never used to tune a model. They are for reading: they do not run against
the current package. `README_before_reorganising.md` is the old documentation.

## first_pipeline/

The earlier two-stage pipeline from the `btxrd_eastwood` branch, with its DVC stages,
Makefile, requirements and notes. It is developed on that branch, not here.
