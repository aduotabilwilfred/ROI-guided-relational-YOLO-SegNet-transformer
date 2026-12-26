# Kokorantumi

The research-based rebuild of Natarajan et al. (2026) on BTXRD. Equations are in
[requirements.md](requirements.md).

## Run on Kaggle
Upload [kokorantumi_kaggle.ipynb](../../notebooks/kokorantumi_kaggle.ipynb), add
BTXRD as input and follow its first cell. The same steps by hand:

Turn on a GPU and internet (needed once for `yolov8s.pt`).

```bash
!git clone -b kokorantumi https://github.com/aduotabilwilfred/roi-guided-relational-yolo-segnet-transformer repo
%cd repo
!pip install -q ultralytics
%env PYTHONPATH=src
RAW=/kaggle/input/btxrdxraybox/BTXRD   # check this path in your notebook

!python -m kokorantumi.cli prepare --raw $RAW --data /kaggle/working/data
# look at /kaggle/working/data/overlays before training

# short trial first: proves it runs and shows the time per epoch
!python -m kokorantumi.cli train --data /kaggle/working/data --out /kaggle/working/trial \
    --set det_epochs=1 --set epochs=1

!python -m kokorantumi.cli train --data /kaggle/working/data --out /kaggle/working/runs --fold 0
```

A session that ends early continues where it stopped when you run the same
command again, provided `/kaggle/working/runs` is still there (turn on
persistence, or save the output and copy it back). Use `--fold all` for the five
folds, then `pool --out /kaggle/working/runs/full`.

Each fold writes `metrics.json` (test results with detector boxes and with true
boxes), `predictions.json`, `filter.json`, `log.jsonl`, `best.pt`, `last.pt`.

## Gaps, fixes and how to verify them

| Gap | Fix | Verification |
|---|---|---|
| 1. Cited data has no masks; two-source classes | BTXRD polygon masks; near-duplicates share a fold | `prepare` overlays; `check-confound` |
| 2. Contradictory architecture | One defined design (`model.py`) | `--variant no_biformer`, `no_rtrb`, `self_only`, `cross_only`, `multiply_residual` |
| 3. Undefined region of interest | 1.1x tumour box, 2.0x context, true or predicted boxes in training | `test_with_true_boxes` in metrics.json; `--variant context_1.5`, `context_3.0`, `ring`, `three_rois` |
| 4. Size cannot be checked | Counted in code | `budget`; `test_parameter_budget` |
| 5. Broken optimisers | Edge-limited filter fitness; FHEO moves from the original papers | `check-filter`, `check-fheo`, `--variant no_osgdf`, `tune` |
| 6. Contradictory numbers | Tumour is positive; one metrics module | `paper-numbers`; `test_metrics_against_hand_values` |

Every command is `python -m kokorantumi.cli <command> --data <dir>`. Compare a
variant with `full` on the same folds.

`tune` runs FHEO on fold 0 using validation Dice only. The paper's 20 x 50
search is expensive even with 8-epoch trials; start with `--population 6
--iterations 5`, then train with `--config best_params.json`.

## 2-D or row-then-column filter
The paper gives the 1-D equations only. `full` fits one 2-D surface per window;
`separable_filter` filters rows, then columns. Window and order are tuned the
same way for both.

```bash
!python -m kokorantumi.cli train --data /kaggle/working/data --out /kaggle/working/runs --fold 0
!python -m kokorantumi.cli train --data /kaggle/working/data --out /kaggle/working/runs --fold 0 --variant separable_filter
!python -m kokorantumi.cli compare --out /kaggle/working/runs --variant separable_filter
```

`compare` prints both runs side by side and the per-image Dice difference. The
interval covers which images were tested, not run-to-run training noise, so
check a small difference on more folds or another `--set seed=`. `no_osgdf`
shows whether filtering helps at all.

## Detection confidence
Regions below `conf` (0.25) are dropped before the mask decoder, so a tumour the
detector scores low gets no mask. `choose-conf` tries 0.02 to 0.5 on the
validation fold, picks the best, and tests once (`metrics_tuned.json`). A normal
image with a mask counts as a miss, so a lower value is not free.
`test --set conf=0.1` re-scores with one value. mAP now uses every box down to
0.001; earlier results kept only boxes at 0.25 or above, which understated it.

The mask comes from the detector's box, not the classifier, so the classifier's
0.5 cut-off changes accuracy and AUC but never Dice. `mask_gate` is the setting
that links them: no mask is drawn when the tumour probability is below it
(default 0, off). `choose-conf` also tries gates 0 to 0.9 together with each
confidence, using the validation images only, and tests the best pair once.

## Trying to improve the detector
- `--variant detector_aug`: during the 100 detector epochs only, half of the training
  images are 4-image mosaics, cropped and resized back. A tumour is kept only if
  40% or more of its box survives. Joint training is unchanged.
- `--set decision=either`: an image counts as tumour when the classifier or the
  best box scores at least 0.5. It needs no retraining, so use `test`.

## Reference model and larger images
- `baseline`: plain YOLOv8s-seg (Ultralytics defaults, one class) trained on the same
  folds and scored by the same code, so `compare --variant yolov8s_seg` is like for
  like. `--imgsz 768` gives it a larger size (folder `yolov8s_seg_768`). It scores
  the top box only, like ours; `--tag _all` scores every confident box.
- `--variant size_640` / `size_768`: letterboxing keeps the shape and pads, so
  nothing is stretched; a larger size shrinks the picture less (or enlarges it
  by interpolation, if the original is smaller). The batch is cut to 12 / 8.
  Scores are measured at each model's own size.

## Departures from the paper
- Pretrained YOLOv8s (COCO); `btxrd_eastwood` uses no pretrained weights.
- 100 detector warm-up epochs before the 50 joint epochs.
- Filter order and window are chosen per fold, from 40 training images.
- FHEO switching rule and number of fire hawks are our own.

## Not done
- No training on real data yet, and nothing has run on a GPU.
- Baselines (U-Net, SegFormer-B0, YOLOv8s-seg) on the same folds.
- The Roboflow box-label run, and training on it then testing on BTXRD.
- SegNet-unpooling decoder ablation and a TPE comparison for FHEO.
- Latency and peak memory measurements.
- Patient-level splits: BTXRD gives no patient ID.

## Tests
`PYTHONPATH=src python -m pytest tests -q`
