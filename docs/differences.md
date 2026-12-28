# Where this differs from the paper

Natarajan et al., Scientific Reports 16:14603 (2026).

## Changes and choices

| Part | Paper | Here | Why |
|---|---|---|---|
| Data | 809 X-rays from Roboflow | BTXRD, 3,725 X-rays | The cited dataset has boxes, not masks |
| Masks | Source not explained | Filled from BTXRD's tumour outlines | |
| Split | 70/15/15 and five folds, grouping not described | 70/15/15, near-identical X-rays kept together | Copies of a test image in training would inflate the score |
| Starting weights | Not stated clearly | YOLOv8s trained on COCO | Gives the detector a head start on limited data |
| Training | 50 epochs | 100 for the detector alone, then 50 together | The decoder needs usable boxes to learn from |
| Region of interest | Not defined | Tumour box x1.1, surroundings x2.0 | |
| Tumours per X-ray | One region described | Up to five, chosen on validation images | Some X-rays have several tumours |
| Attention output | Added in Eq. 19, multiplied in Fig. 3 | Added | Follows the equation and RTNet |
| Filter tuning | Highest signal-to-noise ratio | Most noise removed while 90% of edges survive | The printed target is best when nothing is filtered |
| **FHEO tuning** | Tunes learning rate, batch, dropout, embedding | **Not used** | The search was coded but never run. Learning rate and batch size are the paper's; dropout and embedding are our choices |
| Weight averaging | Not mentioned | Used in the 50 joint epochs | Small gain on validation, steadier training |
| Missed tumours | Scoring not described | Count as Dice 0 | |

## Why 0.582 and the paper's 0.97 cannot be compared

The images, the split and possibly the scoring are different. The paper also reports
a Jaccard index of 0.971 with a Dice of 0.97. For the same masks Jaccard is never
higher than Dice (0.97 Dice gives at most about 0.94), so at least one of the two is
not computed in the usual way.
