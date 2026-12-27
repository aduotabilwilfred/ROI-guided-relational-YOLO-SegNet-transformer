"""Run with: python -m pytest tests -q   (CPU)."""

import csv
import json
import random

import cv2
import numpy as np
import pytest
import torch
import yaml

from kokorantumi import cli
from kokorantumi.config import Config
from kokorantumi.data import filtering
from kokorantumi.data.dataset import HOLDOUT, load_split, prepare
from kokorantumi.evaluation import final_test, metrics, several
from kokorantumi.evaluation.predict import evaluate
from kokorantumi.models import yolo_baseline
from kokorantumi.models.network import Kokorantumi, budget
from kokorantumi.settings import DEFAULT, Settings
from kokorantumi.training.ema import WeightAverage
from kokorantumi.training.losses import Losses
from kokorantumi.training.train import train_fold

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


def make_btxrd(root, count=30, second_tumour=False):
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
            if second_tumour and i % 4 == 1:  # half of the tumour images
                corner = [[20, 20], [60, 20], [60, 60], [20, 60]]
                cv2.fillPoly(image, [np.array(corner, np.int32)], 230)
                shapes.append({"shape_type": "polygon", "points": corner})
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


def test_mask_depends_on_image_content():
    model = Kokorantumi(Config(**SMALL)).eval()
    boxes = [torch.tensor([[60.0, 60.0, 150.0, 170.0]])] * 1
    a = model.predict(torch.zeros(1, 3, 256, 256), boxes)[0]["mask"]
    b = model.predict(torch.rand(1, 3, 256, 256), boxes)[0]["mask"]
    assert not torch.allclose(a, b)
    assert a[:40, :].abs().sum() == 0  # nothing outside the region of interest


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


def test_both_filter_forms_are_calibrated_with_their_own_kernel():
    rng = np.random.default_rng(0)
    ramp = np.tile(np.linspace(0.2, 0.8, 128), (128, 1))
    ramp[40:90, 40:90] += 0.15
    images = [np.clip(ramp + rng.normal(0, 0.03, ramp.shape), 0, 1)]
    for mode in ("2d", "separable"):
        chosen = filtering.calibrate(images, iterations=3, mode=mode)
        assert chosen["mode"] == mode
    assert filtering.score(images, 9, 2, "2d") != filtering.score(
        images, 9, 2, "separable"
    )


def test_holdout_split_is_grouped_and_roughly_70_15_15(tmp_path):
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


def test_weight_average_is_the_running_mean_and_starts_close_to_the_model():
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


PARTS = {
    "as_reported": {},
    "no_filter": {"use_osgdf": False},
    "no_biformer": {"use_biformer": False},
    "no_relational_blocks": {"use_rtrb": False},
    "self_attention_only": {"attention": "sa"},
    "context_attention_only": {"attention": "ca"},
}


@pytest.mark.parametrize("part", PARTS)
def test_model_learns_with_and_without_each_part(part):
    random.seed(0)
    torch.manual_seed(0)
    cfg = Config(**{**SMALL, **PARTS[part]})
    model = Kokorantumi(cfg).train()
    batch = {
        "image": torch.rand(2, 3, 256, 256),
        "mask": torch.zeros(2, 1, 256, 256),
        "boxes": [torch.tensor([[60.0, 60.0, 150.0, 170.0]]), torch.zeros(0, 4)],
    }
    batch["mask"][0, 0, 60:170, 60:150] = 1
    total, parts = Losses(model)(model, batch, "cpu", joint=True)
    total.backward()
    assert torch.isfinite(total) and parts["segmentation"] > 0
    assert model.decoder.predict.weight.grad.abs().sum() > 0
    assert model.detector.model[0].conv.weight.grad.abs().sum() > 0


def test_model_size_is_the_reported_one():
    result = budget(Settings().config())
    assert result["total_parameters"] == 12_292_213
    assert abs(result["gflops_error_percent"]) < 5


def test_config_file_holds_the_reported_settings(tmp_path):
    settings = Settings()
    ours = settings.config("ema_seed44")
    assert (ours.seed, ours.det_epochs, ours.epochs, ours.ema) == (44, 100, 50, 0.998)
    assert settings.config().seed == 42  # the split's
    expected = json.loads(DEFAULT.with_name("expected.json").read_text())
    reported = {n: m["confidence"] for n, m in expected["models"].items()}
    assert settings.confidences() == reported
    # every setting of the model is written down, none is a hidden default
    named = set(settings.raw["ours"]["settings"]) | {"seed", "n_folds", "workers"}
    assert named == set(Config().to_dict())
    raw = yaml.safe_load(DEFAULT.read_text())
    raw["ours"]["settings"]["epoch"] = 5  # a typo must not pass silently
    (tmp_path / "typo.yaml").write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit, match="unknown settings"):
        Settings(tmp_path / "typo.yaml")


def test_averaging_does_not_change_training_and_a_stopped_run_resumes(data, tmp_path):
    def load(path):
        return torch.load(path, map_location="cpu", weights_only=False)

    plain, folder = tmp_path / "plain", tmp_path / "ema"
    train_fold(data, plain, 0, Config(**{**SMALL, "ema": 0.0}), "cpu")
    cfg = Config(**SMALL)
    train_fold(data, folder, 0, cfg, "cpu")
    raw, average = load(folder / "best_raw.pt"), load(folder / "best.pt")
    same = load(plain / "best.pt")["model"]
    assert all(torch.equal(raw["model"][k], same[k]) for k in same)
    assert any(not torch.equal(raw["model"][k], average["model"][k]) for k in same)
    with pytest.raises(SystemExit, match="different settings"):
        train_fold(data, folder, 0, Config(**{**SMALL, "lr": 1e-3}), "cpu")

    last = load(folder / "last.pt")  # pretend one more epoch is due
    last["config"]["epochs"] = 2
    torch.save(last, folder / "last.pt")
    train_fold(data, folder, 0, Config(**{**SMALL, "epochs": 2}), "cpu")
    updates = load(folder / "last.pt")["average"]["updates"]
    assert updates == 2 * last["average"]["updates"]


def test_checkpoints_saved_before_the_reorganisation_still_load(tmp_path):
    cfg = Config(**SMALL)
    model = Kokorantumi(cfg)
    old = {**cfg.to_dict(), "tta": 0, "mask_gate": 0.0, "decision": "classifier"}
    state = {"model": model.state_dict(), "sg": None, "config": old}
    torch.save(state, tmp_path / "best.pt")
    loaded, own, _ = final_test.load_model(tmp_path, 0.15, "cpu")
    assert own.conf == 0.15
    image = torch.rand(1, 3, 256, 256)
    model.cfg = own
    assert torch.equal(
        loaded.predict(image)[0]["mask"], model.predict(image)[0]["mask"]
    )


def test_every_command_from_raw_data_to_the_check(tmp_path, monkeypatch, capsys):
    make_btxrd(tmp_path / "raw", 60, second_tumour=True)
    raw = yaml.safe_load(DEFAULT.read_text())
    raw["ours"]["settings"].update(SMALL)
    raw["yolov8s_seg"].update(epochs=1, weights="yolov8s-seg.yaml")
    raw["min_normal_clean"] = 0.0  # barely trained models
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    monkeypatch.setattr(final_test.select, "__defaults__", ((0.001, 0.01),))
    monkeypatch.setattr(Config, "workers", 0)

    def command(*args):
        folders = [f"--{k}={tmp_path / k}" for k in ("raw", "data", "runs", "results")]
        config = f"--config={tmp_path / 'config.yaml'}"
        cli.main([*args, *folders, config, "--device=cpu"])

    command("prepare")
    for run in Settings().runs:
        command("train", "--run", run)
    command("select")
    assert not (tmp_path / "results").exists()  # test images not scored yet
    command("test", "--confidences", "selected")
    result = json.loads((tmp_path / "results" / "result.json").read_text())
    each = [result["models"][n]["dice"] for n in Settings().ours]
    assert result["ours"]["dice"] == pytest.approx(sum(each) / 2)
    assert list((tmp_path / "results" / "examples").glob("*.png"))

    expected = f"--expected={tmp_path / 'results' / 'result.json'}"
    command("check", expected)
    assert "REPRODUCED" in capsys.readouterr().out
    result["ours"]["dice"] += 0.01
    (tmp_path / "other.json").write_text(json.dumps(result))
    with pytest.raises(SystemExit, match="NOT REPRODUCED: 1"):
        command("check", f"--expected={tmp_path / 'other.json'}")

    monkeypatch.setattr(several.select, "__defaults__", ((0.001, 0.01),))
    with pytest.raises(SystemExit, match="several-select first"):
        command("several-test")
    command("several-select")
    command("several-test")
    result = json.loads((tmp_path / "results" / "several_result.json").read_text())
    assert set(result["one_box"]) == set(result["chosen"]) == {"ours", "yolov8s_seg"}
    assert result["images_with_several_tumours"] > 0
    assert list((tmp_path / "results" / "several_examples").glob("*.png"))

    # our two models alone, as published: same scores, no YOLO runs needed
    full = tmp_path / "full.json"
    (tmp_path / "results" / "result.json").rename(full)
    for name in Settings().yolo:
        (tmp_path / "runs" / name).rename(tmp_path / f"away_{name}")
    command("test", "--confidences", "selected", "--ours-only")
    alone = json.loads((tmp_path / "results" / "result.json").read_text())
    assert set(alone["models"]) == set(Settings().ours)
    assert "yolov8s_seg" not in alone and "dice_difference" not in alone
    command("check", f"--expected={full}")
    assert "comparison was not checked" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="NOT REPRODUCED"):  # still a real check
        command("check", f"--expected={tmp_path / 'other.json'}")


def test_yolo_rows_use_our_split_and_format(data, tmp_path):
    cfg = Config(**SMALL)
    yolo_baseline.train(
        data, tmp_path / "y", HOLDOUT, cfg, "cpu", "yolov8s-seg.yaml", 1
    )
    by_conf, boxes = yolo_baseline.rows_at(
        data, tmp_path / "y", HOLDOUT, cfg, "cpu", "test", (0.001, 0.5)
    )
    names = [r["name"] for r in by_conf[0.5]]
    records = load_split(data, HOLDOUT, cfg)["test"]
    assert names == [r["image_path"].rsplit("/", 1)[-1] for r in records]
    assert set(by_conf) == {0.001, 0.5} and len(boxes) == len(names)


def test_drawing_several_boxes_scores_like_the_model_itself(tmp_path, monkeypatch):
    make_btxrd(tmp_path / "raw", 40, second_tumour=True)
    prepare(tmp_path / "raw", tmp_path / "data", Config(**SMALL))
    cfg = Config(**SMALL)
    model = Kokorantumi(cfg).eval()
    model.decoder.predict.bias.data += 20  # every region is filled
    boxes = torch.tensor(  # the central tumour, the corner one, empty bone
        [
            [90.0, 90.0, 165.0, 165.0],
            [16.0, 48.0, 48.0, 80.0],
            [200.0, 60.0, 240.0, 90.0],
        ]
    )
    scores = torch.tensor([0.9, 0.6, 0.2])
    monkeypatch.setattr(
        model, "detections", lambda raw, *_: [(boxes, scores)] * len(raw[0])
    )
    monkeypatch.setattr(several, "load_model", lambda *_: (model, cfg, None))
    images = several._ours(tmp_path / "data", tmp_path, "cpu", "test")
    records = load_split(tmp_path / "data", HOLDOUT, cfg)["test"]
    drawn = []
    for conf, count in ((0.5, 1), (0.5, 5), (0.1, 2), (0.1, 5), (0.95, 5)):
        model.cfg = Config.from_dict({**cfg.to_dict(), "conf": conf, "max_rois": count})
        direct, _ = evaluate(model, records, model.cfg, None, "cpu")
        ours = several.rows(images, conf, count)
        for a, b in zip(direct, ours):
            assert all(a[k] == b[k] for k in a if k != "hd95")
        drawn.append(ours[0]["predicted_pixels"])
    one, both, same, three, none = drawn
    assert none == 0 < one < both == same < three
    two = [i for i in images if i["tumours"] == 2]
    assert two and all(i["drawn"][2]["dice"] > i["drawn"][1]["dice"] for i in two)
