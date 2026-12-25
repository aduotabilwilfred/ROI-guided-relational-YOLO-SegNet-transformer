"""Run with: PYTHONPATH=src python -m pytest tests -q   (CPU, no downloads)."""

import argparse
import csv
import json
import random
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from kokorantumi import cli, engine, fheo, metrics, osgdf, verify
from kokorantumi.cli import ABLATIONS
from kokorantumi.config import Config
from kokorantumi.data import load_split, prepare
from kokorantumi.model import Kokorantumi

SMALL = {
    "image_size": 256,
    "batch_size": 4,
    "det_epochs": 1,
    "epochs": 1,
    "warmup_epochs": 0,
    "workers": 0,
    "pretrained": "",
    "conf": 0.001,
}


def make_btxrd(root, count=30):
    """A tiny stand-in for the Kaggle layout: images/, Annotations/, dataset.csv."""
    rng = np.random.default_rng(0)
    (root / "images").mkdir(parents=True)
    (root / "Annotations").mkdir()
    rows = []
    for i in range(count):
        blocks = rng.integers(20, 160, (8, 8)).astype(np.float32)
        image = cv2.resize(blocks, (320, 240), interpolation=cv2.INTER_CUBIC)
        tumour = i % 2
        if tumour:
            angle = np.linspace(0, 2 * np.pi, 12, endpoint=False)
            radius = rng.uniform(20, 45, 12)
            points = np.c_[160 + radius * np.cos(angle), 120 + radius * np.sin(angle)]
            cv2.fillPoly(image, [points.astype(np.int32)], 230)
            shapes = [
                {"shape_type": "polygon", "points": points.tolist()},
                {"shape_type": "rectangle", "points": [[0, 0], [9, 9]]},
            ]
            (root / "Annotations" / f"IMG{i:03d}.json").write_text(
                json.dumps({"imageHeight": 240, "imageWidth": 320, "shapes": shapes})
            )
        cv2.imwrite(str(root / "images" / f"IMG{i:03d}.png"), np.clip(image, 0, 255))
        rows.append({"image_id": f"IMG{i:03d}.png", "tumor": tumour, "center": 1})
    with (root / "dataset.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("btxrd")
    make_btxrd(root / "raw")
    (root / "out").mkdir()
    prepare(root / "raw", root / "out", Config(**SMALL))
    return root / "out"


def test_folds_cover_everything_once(data):
    cfg = Config(**SMALL)
    seen = []
    for fold in range(cfg.n_folds):
        split = load_split(data, fold, cfg)
        names = {k: {r["image_path"] for r in v} for k, v in split.items()}
        assert not names["train"] & names["test"]
        assert not names["val"] & names["test"]
        seen += names["test"]
    assert len(seen) == len(set(seen)) == 30


def test_tumour_without_polygon_stops(tmp_path):
    make_btxrd(tmp_path / "raw", 10)
    path = tmp_path / "raw/Annotations/IMG001.json"
    record = json.loads(path.read_text())
    record["shapes"] = record["shapes"][1:]  # rectangle only
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="no polygon"):
        prepare(tmp_path / "raw", tmp_path / "out", Config(**SMALL))


def test_parameter_budget():
    result = verify.budget(Config(pretrained=""))
    assert abs(result["parameter_error_percent"]) < 3
    assert abs(result["gflops_error_percent"]) < 5


@pytest.mark.parametrize("variant", sorted(ABLATIONS))
def test_every_variant_learns_from_a_batch(variant):
    random.seed(0)
    torch.manual_seed(0)
    cfg = Config(**{**SMALL, **ABLATIONS[variant]})
    model = Kokorantumi(cfg).train()
    batch = {
        "image": torch.rand(2, 3, 256, 256),
        "mask": torch.zeros(2, 1, 256, 256),
        "boxes": [torch.tensor([[60.0, 60.0, 150.0, 170.0]]), torch.zeros(0, 4)],
    }
    batch["mask"][0, 0, 60:170, 60:150] = 1
    total, parts = engine.Losses(model)(model, batch, "cpu", joint=True)
    total.backward()
    assert torch.isfinite(total) and parts["segmentation"] > 0
    assert model.decoder.predict.weight.grad.abs().sum() > 0
    assert model.detector.model[0].conv.weight.grad.abs().sum() > 0


def test_mask_depends_on_image_content():
    model = Kokorantumi(Config(**SMALL)).eval()
    boxes = [torch.tensor([[60.0, 60.0, 150.0, 170.0]])] * 1
    a = model.predict(torch.zeros(1, 3, 256, 256), boxes)[0]["mask"]
    b = model.predict(torch.rand(1, 3, 256, 256), boxes)[0]["mask"]
    assert not torch.allclose(a, b)
    assert a[:40, :].abs().sum() == 0  # nothing outside the region of interest


def test_train_resume_test_and_pool(data, tmp_path):
    cfg = Config(**SMALL)
    run = tmp_path / "full"
    first = engine.train_fold(data, run / "fold_0", 0, cfg, "cpu")
    again = engine.train_fold(data, run / "fold_0", 0, cfg, "cpu")  # already done
    assert first["test"]["accuracy"] == again["test"]["accuracy"]
    assert "test_with_true_boxes" in first
    assert engine.pooled(run, 5)["folds_done"] == 1
    with pytest.raises(SystemExit, match="different settings"):
        engine.train_fold(
            data, run / "fold_0", 0, Config(**{**SMALL, "lr": 1e-3}), "cpu"
        )


def test_checks_run_on_data(data):
    cfg = Config(**SMALL)
    assert verify.source_confound(data, cfg)["border_only_balanced_accuracy"] >= 0
    assert "window" in verify.filter_table(data, cfg, sample=4)["chosen"]


def test_metrics_against_hand_values():
    result = metrics.confusion_metrics(381, 416, 5, 7)
    assert round(result["precision"], 4) == 0.9870
    assert round(result["specificity"], 4) == 0.9881
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    square = np.zeros((20, 20))
    square[5:15, 5:15] = 1
    shifted = np.roll(square, 5, axis=1)
    assert metrics.overlap(shifted, square)["dice"] == 0.5
    assert metrics.hd95(square, square) == 0
    perfect = [
        {
            "boxes": np.array([[0, 0, 9, 9.0]]),
            "scores": np.array([0.9]),
            "truth": np.array([[0, 0, 9, 9.0]]),
        }
    ]
    assert metrics.average_precision(perfect, 0.5) == 1.0


def test_fheo_beats_random_search():
    result = verify.fheo_against_random(seeds=5)
    assert result["fheo_mean"] > result["random_mean"]
    assert set(fheo.decode(np.ones(4))) == {"lr", "batch_size", "dropout", "embed_dim"}


def test_a_diverged_trial_does_not_stop_the_search(tmp_path, monkeypatch):
    def diverge(*args, **kwargs):
        raise engine.Diverged("loss became nan")

    monkeypatch.setattr(engine, "train_fold", diverge)
    args = SimpleNamespace(
        data=tmp_path,
        out=tmp_path,
        device="cpu",
        population=2,
        iterations=1,
        proxy_epochs=1,
        final_epochs=2,
    )
    cli.tune(args, Config())
    assert (tmp_path / "best_params.json").exists()


def test_both_filter_forms_are_calibrated_with_their_own_kernel():
    rng = np.random.default_rng(0)
    ramp = np.tile(np.linspace(0.2, 0.8, 128), (128, 1))
    ramp[40:90, 40:90] += 0.15
    images = [np.clip(ramp + rng.normal(0, 0.03, ramp.shape), 0, 1)]
    assert ABLATIONS["separable_filter"] == {"sg_mode": "separable"}
    for mode in ("2d", "separable"):
        chosen = osgdf.calibrate(images, iterations=3, mode=mode)
        assert chosen["mode"] == mode
    assert osgdf.score(images, 9, 2, "2d") != osgdf.score(images, 9, 2, "separable")


def test_compare_pairs_the_same_test_images(tmp_path):
    for name, dice in (("full", 0.5), ("separable_filter", 0.7)):
        folder = tmp_path / name / "fold_0"
        folder.mkdir(parents=True)
        rows = [
            {
                "has_tumour": t,
                "probability": float(t),
                "dice": dice * t,
                "jaccard": dice * t,
                "hd95": float("nan"),
                "inter": 1,
                "total": 2,
                "predicted_pixels": 1,
            }
            for t in (True, False, True)
        ]
        (folder / "predictions.json").write_text(json.dumps(rows))
        (folder / "filter.json").write_text("null")
    result = engine.compare(tmp_path, "separable_filter", 5)
    assert result["folds"] == [0]
    assert result["dice_difference"]["mean"] == pytest.approx(0.2)


def test_confidence_is_chosen_on_validation_and_tested_once(tmp_path):
    root = tmp_path / "raw"
    make_btxrd(root, count=30)
    data = tmp_path / "data"
    cfg = Config.from_dict(SMALL)
    prepare(root, data, cfg)
    folder = tmp_path / "runs" / "full" / "fold_0"
    engine.train_fold(data, folder, 0, cfg, "cpu", test=False)
    result = engine.choose_conf(
        data, folder, 0, "cpu", grid=(0.001, 0.5), gates=(0.0, 0.9)
    )
    assert result["chosen"]["conf"] in (0.001, 0.5)
    assert result["chosen"]["mask_gate"] in (0.0, 0.9)
    assert (folder / "conf_sweep_tuned.json").exists()
    assert (folder / "metrics_tuned.json").exists()
    assert not (folder / "metrics.json").exists()  # the original is untouched
    assert result["settings"] == result["chosen"]


def test_gate_scores_match_removing_masks():
    rows = [
        {"has_tumour": True, "dice": 0.8, "probability": 0.9, "predicted_pixels": 5},
        {"has_tumour": True, "dice": 0.6, "probability": 0.2, "predicted_pixels": 5},
        {"has_tumour": False, "dice": 0.0, "probability": 0.4, "predicted_pixels": 7},
        {"has_tumour": False, "dice": 1.0, "probability": 0.1, "predicted_pixels": 0},
    ]
    assert (
        engine.gated_score(rows, 0.0)
        == engine.mask_score(rows)
        == (0.8 + 0.6 + 0 + 1) / 4
    )
    # gate 0.5 removes the 0.2 tumour mask (0.6 -> 0) and the 0.4 false mask (0 -> 1)
    assert engine.gated_score(rows, 0.5) == (0.8 + 0 + 1 + 1) / 4


def test_mosaic_keeps_boxes_on_their_tumours():
    from kokorantumi.data import mosaic, targets

    rng = np.random.default_rng(0)
    size = 128
    parts = []
    for k in range(4):
        image = np.zeros((size, size), np.float32)
        image[40:80, 30:90] = 0.5 + 0.1 * k
        square = np.array([[30, 40], [90, 40], [90, 80], [30, 80]], float)
        parts.append((image, [square] if k % 2 == 0 else []))
    for _ in range(20):
        crop, polygons = mosaic(parts, rng)
        assert crop.shape == (size, size)
        _, boxes = targets(polygons, size)
        for x1, y1, x2, y2 in boxes:
            inside = crop[int(y1) + 1 : int(y2) - 1, int(x1) + 1 : int(x2) - 1]
            assert inside.size == 0 or inside.mean() > 0.3  # box sits on bright slab


def test_either_rule_only_adds_positives(data, tmp_path):
    cfg = Config.from_dict({**SMALL, "decision": "either", "mosaic_prob": 0.5})
    engine.train_fold(data, tmp_path / "run", 0, cfg, "cpu", test=False)
    plain = engine.test_fold(
        data, tmp_path / "run", 0, "cpu", {"decision": "classifier"}
    )
    either = engine.test_fold(
        data, tmp_path / "run", 0, "cpu", {"decision": "either"}, "_e"
    )
    assert either["test"]["tp"] >= plain["test"]["tp"]
    assert either["test"]["fp"] >= plain["test"]["fp"]


def test_where_it_fails_groups_by_size_and_centre(data, tmp_path):
    cfg = Config.from_dict(SMALL)
    engine.train_fold(data, tmp_path / "run", 0, cfg, "cpu", test=True)
    result = verify.where_it_fails(data, tmp_path / "run", 0)
    assert set(result["tumour_size"]) == {
        "smallest third",
        "middle third",
        "largest third",
    }
    shares = [v["share_of_image"][0] for v in result["tumour_size"].values()]
    assert shares == sorted(shares)
    assert all("dice_with_true_boxes" in v for v in result["tumour_size"].values())
    assert sum(v["images"] for v in result["tumour_size"].values()) == sum(
        v["images"] for v in result["centre"].values()
    )


def test_baseline_writes_rows_that_compare_can_read(data, tmp_path):
    from kokorantumi import baseline

    cfg = Config.from_dict(SMALL)
    args = SimpleNamespace(baseline_epochs=1, imgsz=128, device="cpu")
    folder = tmp_path / "runs" / baseline.NAME / "fold_0"
    baseline.train(data, folder, 0, cfg, args)  # fetches yolov8s-seg.pt
    result = baseline.score(data, folder, 0, cfg, args)
    assert set(result) == {"top1", "_all"}
    assert 0.0 <= result["top1"]["map50"] <= 1.0
    rows = json.loads((folder / "predictions.json").read_text())
    assert all(0.0 <= r["dice"] <= 1.0 for r in rows)
    ours = tmp_path / "runs" / "full" / "fold_0"
    ours.mkdir(parents=True)
    (ours / "predictions.json").write_text(json.dumps(rows))
    (ours / "filter.json").write_text("null")
    compared = engine.compare(tmp_path / "runs", baseline.NAME, 5)
    assert compared["dice_difference"]["mean"] == pytest.approx(0.0)


def test_final_settings_come_from_validation_and_the_test_runs_once(
    data, tmp_path, monkeypatch
):
    from kokorantumi import baseline, final, oversample

    monkeypatch.setattr(oversample, "MAX_FALSE_MASKS", 1.0)  # barely trained models
    runs = tmp_path / "runs"
    cfg = Config.from_dict(SMALL)
    args = SimpleNamespace(baseline_epochs=1, imgsz=128, device="cpu")
    with pytest.raises(SystemExit):  # nothing settled yet, so no test
        final.test(data, runs, 0, cfg, args)
    for name in final.OURS:
        ours = Config.from_dict({**SMALL, "ema": 0.998})
        engine.train_fold(data, runs / name / "fold_0", 0, ours, "cpu", test=False)
    (runs / "ema_result.json").write_text(
        json.dumps({"runs": {n: {"conf": 0.001} for n in final.OURS}})
    )
    for name in final.YOLO:
        baseline.train(data, runs / name / "fold_0", 0, cfg, args, name)
    settled = final.settle(data, runs, 0, cfg, args, grid=(0.001, 0.01))
    assert set(settled["confidence"]) == {*final.OURS, *final.YOLO}
    assert settled["confidence"][final.OURS[0]] == 0.001
    assert not list(runs.rglob("predictions*.json"))
    result = final.test(data, runs, 0, cfg, args)
    assert set(result["models"]) == {*final.OURS, *final.YOLO}
    each = [result["models"][n]["dice"] for n in final.OURS]
    assert result["ours"]["dice"] == pytest.approx(sum(each) / 2)
    difference = result["ours"]["dice"] - result["yolov8s_seg"]["dice"]
    assert result["dice_difference"]["mean"] == pytest.approx(difference)
    assert list((runs / "examples").glob("*.png"))
    monkeypatch.setattr(final, "_rows", None)  # a second call must not test again
    assert final.test(data, runs, 0, cfg, args) == json.loads(json.dumps(result))


def test_larger_sizes_are_variants_and_baseline_folders_say_their_size():
    from kokorantumi import baseline

    assert cli.ABLATIONS["size_768"] == {"image_size": 768, "batch_size": 8}
    assert baseline.folder_name() == "yolov8s_seg"
    assert baseline.folder_name(768) == "yolov8s_seg_768"
    assert cli._variant_name("yolov8s_seg_768") == "yolov8s_seg_768"
    with pytest.raises(argparse.ArgumentTypeError):
        cli._variant_name("nonsense")


def test_summary_and_operating_points(tmp_path):
    def rows(shift):
        return [
            {
                "name": f"{i}",
                "has_tumour": i % 2 == 0,
                "probability": min(1.0, 0.1 * i + shift),
                "dice": 0.5,
                "jaccard": 0.4,
                "inter": 1,
                "total": 2,
                "predicted_pixels": 1,
                "hd95": 3.0,
            }
            for i in range(10)
        ]

    for fold, shift in ((0, 0.0), (2, 0.05)):
        folder = tmp_path / "full" / f"fold_{fold}"
        folder.mkdir(parents=True)
        (folder / "predictions.json").write_text(json.dumps(rows(shift)))
    result = engine.summary(tmp_path, "full", 5)
    assert result["folds_done"] == [0, 2]  # unfinished folds are skipped
    assert set(result["per_fold"]) == {"0", "2"}
    point = result["operating_points"]["0.8"]
    assert point["recall"] >= 0.8 and 0 <= point["specificity"] <= 1
    assert result["per_fold"]["0"]["tumour_images"] == 5


def test_holdout_split_is_grouped_and_roughly_70_15_15(tmp_path):
    from kokorantumi.data import HOLDOUT, load_split

    root = tmp_path / "raw"
    make_btxrd(root, count=60)
    data = tmp_path / "data"
    cfg = Config.from_dict(SMALL)
    prepare(root, data, cfg)
    split = load_split(data, HOLDOUT, cfg)
    sizes = {k: len(v) for k, v in split.items()}
    assert sum(sizes.values()) == 60
    assert sizes["train"] > sizes["val"] and sizes["train"] > sizes["test"]
    assert 0.55 <= sizes["train"] / 60 <= 0.85
    clusters = {k: {r["source_id"] for r in v} for k, v in split.items()}
    assert not clusters["train"] & clusters["test"]
    assert not clusters["train"] & clusters["val"]
    assert not clusters["val"] & clusters["test"]
    assert any(r["has_tumour"] for r in split["test"])
    # the five-fold assignment is not disturbed by the extra split
    assert {r["fold"] for r in split["train"] + split["val"] + split["test"]} <= set(
        range(5)
    )


def test_fuse_boxes_merges_overlaps_and_discounts_single_views():
    import torch

    from kokorantumi.tta import flip_boxes, fuse_boxes

    a = (torch.tensor([[10.0, 10, 50, 50]]), torch.tensor([0.8]))
    b = (
        torch.tensor([[12.0, 10, 52, 50], [100, 100, 140, 140]]),
        torch.tensor([0.6, 0.5]),
    )
    boxes, scores = fuse_boxes([a, b])
    assert len(boxes) == 2  # the two overlapping boxes merged, the far one stays
    assert abs(float(scores[0]) - 0.7) < 1e-6  # mean of 0.8 and 0.6, seen twice
    assert abs(float(scores[1]) - 0.25) < 1e-6  # 0.5 seen in one of two views
    assert 10 <= float(boxes[0, 0]) <= 12
    flipped = flip_boxes(torch.tensor([[10.0, 5, 40, 20]]), 100)
    assert flipped.tolist() == [[60.0, 5.0, 90.0, 20.0]]
    empty = fuse_boxes([(torch.zeros(0, 4), torch.zeros(0))] * 2)
    assert len(empty[0]) == 0


def test_flip_tta_runs_and_keeps_the_output_shape(tmp_path):
    root = tmp_path / "raw"
    make_btxrd(root, count=30)
    data = tmp_path / "data"
    cfg = Config.from_dict(SMALL)
    prepare(root, data, cfg)
    folder = tmp_path / "runs" / "full" / "fold_0"
    engine.train_fold(data, folder, 0, cfg, "cpu", test=False)
    plain = engine.test_fold(data, folder, 0, "cpu", {}, tag="")
    flipped = engine.test_fold(data, folder, 0, "cpu", {"tta": 1}, tag="_tta1")
    assert (folder / "predictions_tta1.json").exists()
    rows = json.loads((folder / "predictions_tta1.json").read_text())
    assert len(rows) == len(json.loads((folder / "predictions.json").read_text()))
    assert 0 <= flipped["test"]["auc"] <= 1 and plain["test"]["auc"] >= 0
    engine.test_fold(data, folder, 0, "cpu", {}, tag="_val", part="val")
    engine.test_fold(data, folder, 0, "cpu", {"tta": 1}, tag="_val_tta1", part="val")
    on_val = engine.compare_tags(tmp_path / "runs", "full", 0, "_val_tta1", "_val")
    assert (folder / "compare_val_tta1.json").exists() and on_val["dice_difference"]
    # validation images are not test images
    assert [
        r["name"] for r in json.loads((folder / "predictions_val.json").read_text())
    ] != [r["name"] for r in json.loads((folder / "predictions.json").read_text())]
    paired = engine.compare_tags(tmp_path / "runs", "full", 0, "_tta1")
    assert len(paired["dice_difference"]["ci95"]) == 2
    assert set(paired["metrics"]["recall"]) == {"plain", "_tta1"}


def test_cli_knows_the_compare_tags_options(capsys):
    with pytest.raises(SystemExit) as stop:  # --help exits 0 once the parser builds
        cli.main(["compare-tags", "--help"])
    assert stop.value.code == 0
    assert "--base-tag" in capsys.readouterr().out


def test_box_quality_reports_buckets_jitter_and_padding(tmp_path):
    root = tmp_path / "raw"
    make_btxrd(root, count=30)
    data = tmp_path / "data"
    cfg = Config.from_dict(SMALL)
    prepare(root, data, cfg)
    folder = tmp_path / "runs" / "full" / "fold_0"
    engine.train_fold(data, folder, 0, cfg, "cpu", test=False)
    result = verify.box_quality(data, folder, 0, "cpu")
    assert result["part"] == "val"
    assert set(result["dice_by_box_jitter"]) == {"0.0", "0.1", "0.2", "0.3"}
    assert set(result["dice_by_box_padding"]) == {"1.0", "1.15", "1.3"}
    sizes = result["no_box_found"]["images"] + sum(
        b["images"] for b in result["box_overlap_with_truth"].values()
    )
    assert sizes == result["tumour_images"]
    # no jitter on true boxes is the same as the true-box Dice of the ordinary pass
    assert 0 <= result["dice_by_box_jitter"]["0.0"] <= 1


def test_rescue_uses_weak_boxes_only_when_asked_and_logs_its_decision(tmp_path):
    import torch

    from kokorantumi import rescue
    from kokorantumi.model import Kokorantumi

    root = tmp_path / "raw"
    make_btxrd(root, count=30)
    data = tmp_path / "data"
    cfg = Config.from_dict(SMALL)
    prepare(root, data, cfg)
    folder = tmp_path / "runs" / "full" / "fold_0"
    engine.train_fold(data, folder, 0, cfg, "cpu", test=False)
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=False)

    def masks(**settings):
        config = Config.from_dict(
            {**state["config"], "pretrained": "", "conf": 0.99, **settings}
        )
        model = Kokorantumi(config).eval()
        model.load_state_dict(state["model"])
        images = torch.rand(2, 3, config.image_size, config.image_size)
        return [r["mask"] for r in model.predict(images)]

    off = masks()  # no box clears 0.99, rescue off: nothing is drawn
    on = masks(rescue_prob=0.0, rescue_min=0.0)
    assert all(float(m.sum()) == 0 for m in off)
    assert all(float(m.sum()) > 0 for m in on)
    held = masks(rescue_prob=1.0)  # classifier never reaches 1.0: still off
    assert all(float(m.sum()) == 0 for m in held)

    found = rescue.diagnose(data, folder, 0, "cpu")
    assert (folder / "rescue_diagnostic.json").exists()
    assert found["part"] == "val" and found["no_box_images"] <= found["tumour_images"]
    swept = rescue.tune(data, folder, 0, "cpu")
    assert (folder / "rescue_sweep_rescue.json").exists()
    assert "adopted" in swept["decision"] and swept["plain"]["score"] >= 0
    # the test images are scored only when the validation rule adopts the change
    assert (folder / "predictions_rescue.json").exists() == swept["decision"]["adopted"]


def test_weight_average_is_the_running_mean_and_starts_close_to_the_model():
    from kokorantumi.ema import WeightAverage

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
    average = WeightAverage(model, 0.998)
    expected = model[0].weight.detach().clone()
    for step in range(1, 6):
        with torch.no_grad():
            model[0].weight += 1.0
            model[1].num_batches_tracked += 1
        average.update(model)
        decay = min(0.998, (1 + step) / (10 + step))
        expected = decay * expected + (1 - decay) * model[0].weight.detach()
    assert torch.allclose(average.model[0].weight, expected)
    assert int(average.model[1].num_batches_tracked) == 5
    assert not average.model[0].weight.requires_grad and model[0].weight.requires_grad
    again = WeightAverage(model, 0.998, average.state())
    assert torch.equal(again.model[0].weight, average.model[0].weight)
    assert again.updates == 5


def test_averaging_does_not_change_training_resumes_and_is_judged(
    data, tmp_path, monkeypatch
):
    from kokorantumi import oversample

    monkeypatch.setattr(oversample, "MAX_FALSE_MASKS", 1.0)
    plain = Config.from_dict(SMALL)
    engine.train_fold(data, tmp_path / "plain" / "fold_0", 0, plain, "cpu", test=False)
    cfg = Config.from_dict({**SMALL, "ema": 0.998})
    folder = tmp_path / "ema" / "fold_0"
    engine.train_fold(data, folder, 0, cfg, "cpu", test=False)

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    raw, average = load(folder / "best_raw.pt"), load(folder / "best.pt")
    same = load(tmp_path / "plain" / "fold_0" / "best.pt")["model"]
    assert all(torch.equal(raw["model"][k], same[k]) for k in same)
    assert any(not torch.equal(raw["model"][k], average["model"][k]) for k in same)
    line = json.loads((folder / "log.jsonl").read_text().splitlines()[-1])
    assert line["stage"] == "joint" and "val_dice_raw" in line

    # a stopped run picks the average up again: pretend one more epoch is due
    last = load(folder / "last.pt")
    assert last["average"]["updates"] > 0
    last["config"]["epochs"] = 2
    torch.save(last, folder / "last.pt")
    more = Config.from_dict({**cfg.to_dict(), "epochs": 2})
    engine.train_fold(data, folder, 0, more, "cpu", test=False)
    assert (
        load(folder / "last.pt")["average"]["updates"]
        == 2 * (last["average"]["updates"])
    )
    result = oversample.judge(
        data, tmp_path, 0, "cpu", [("ema/best_raw.pt", "ema")], (0.001,), "ema.json"
    )
    assert (tmp_path / "ema.json").exists() and len(result["runs"]) == 2


def test_oversampling_repeats_only_small_training_tumours(data):
    from collections import Counter

    from kokorantumi import oversample

    train = load_split(data, 0, Config(**SMALL))["train"]
    assert oversample.repeat_small(train, 1) is train
    counts = Counter(r["image_path"] for r in oversample.repeat_small(train, 3))
    assert set(counts) == {r["image_path"] for r in train}  # nothing lost or added
    tumours = [r for r in train if r["has_tumour"]]
    repeated = [r for r in train if counts[r["image_path"]] == 3]
    assert len(repeated) == len(tumours) // 3
    assert all(r["has_tumour"] for r in repeated)
    assert set(counts.values()) == {1, 3}
    shares = oversample._shares(train)
    small = {Path(r["image_path"]).name for r in repeated}
    assert max(shares[n] for n in small) <= min(
        s for n, s in shares.items() if n not in small
    )


def test_oversampling_is_judged_without_the_test_images(data, tmp_path, monkeypatch):
    from kokorantumi import oversample

    pairs = (("full", "oversample"), ("full_seed43", "oversample_seed43"))
    for name in [n for pair in pairs for n in pair]:
        cfg = Config.from_dict({**SMALL, **ABLATIONS[name]})
        folder = tmp_path / name / "fold_0"
        engine.train_fold(data, folder, 0, cfg, "cpu", test=False)
        assert not (folder / "predictions.json").exists()
    monkeypatch.setattr(oversample, "MAX_FALSE_MASKS", 1.0)  # barely trained models
    result = oversample.judge(data, tmp_path, 0, "cpu", grid=(0.001, 0.5))
    assert result["part"] == "val" and len(result["runs"]) == 4
    assert len(result["dice_gain_by_seed"]) == 2
    assert result["adopted"] == (result["dice_gain"]["ci95"][0] > 0)
    assert not list(tmp_path.rglob("predictions*.json"))


@pytest.mark.parametrize("name", ["unet_resnet34", "segformer_b0"])
def test_whole_image_networks_train_score_and_join_the_leaderboard(
    name, data, tmp_path, monkeypatch
):
    pytest.importorskip("segmentation_models_pytorch")
    from kokorantumi import semantic
    from kokorantumi.data import load_split

    monkeypatch.setenv("KOKORANTUMI_NO_PRETRAINED", "1")
    cfg = Config.from_dict(SMALL)
    args = SimpleNamespace(variant=name, device="cpu", semantic_epochs=2)
    folder = tmp_path / "runs" / name / "fold_0"
    semantic.train(data, folder, 0, cfg, args)
    assert (folder / "best.pt").exists() and (folder / "last.pt").exists()
    semantic.train(data, folder, 0, cfg, args)  # a finished run is not redone
    result = semantic.score(data, folder, 0, cfg, args)
    assert result["settings"]["min_area"] in semantic.MIN_AREAS
    rows = json.loads((folder / "predictions.json").read_text())
    ours = [Path(r["image_path"]).name for r in load_split(data, 0, cfg)["test"]]
    assert [r["name"] for r in rows] == ours  # same images, same order as our model
    assert all(0.0 <= r["dice"] <= 1.0 and 0.0 <= r["probability"] <= 1.0 for r in rows)
    full = tmp_path / "runs" / "full" / "fold_0"
    full.mkdir(parents=True)
    (full / "predictions.json").write_text(json.dumps(rows))
    (full / "filter.json").write_text("null")
    board = engine.leaderboard(tmp_path / "runs", ["full", name], [0])
    assert [m["model"] for m in board["models"]] == ["full", name]
    assert board["models"][1]["dice_minus_full"] == pytest.approx(0.0)


def test_other_yolo_models_are_accepted_variants():
    from kokorantumi import baseline, cli

    assert cli._variant_name("yolo11s_seg") == "yolo11s_seg"
    assert baseline.YOLO_WEIGHTS["yolo11s_seg"] == "yolo11s-seg.pt"
    assert baseline.folder_name(0, "yolo11s_seg") == "yolo11s_seg"
