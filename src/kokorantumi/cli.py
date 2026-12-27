"""Command line:  python -m kokorantumi.cli <command> ...

prepare   BTXRD folder -> images, labels and the 70/15/15 split
train     one run from reproduce/config.yaml, e.g. --run ema_seed44
select    choose every run's confidence on the validation images
test      score the test images
check     compare the scores with reproduce/expected.json
several-select, several-test
          is more than one tumour per X-ray better? See evaluation/several.py
budget    count parameters and FLOPs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .data.dataset import HOLDOUT, prepare
from .evaluation import final_test, several
from .models import yolo_baseline
from .models.network import budget
from .settings import DEFAULT, Settings
from .training.train import train_fold


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kokorantumi",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "command",
        choices=(
            "prepare",
            "train",
            "select",
            "test",
            "check",
            "several-select",
            "several-test",
            "budget",
        ),
    )
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--raw", type=Path, help="prepare: the BTXRD folder")
    parser.add_argument("--data", type=Path, default=Path("outputs/data"))
    parser.add_argument("--runs", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--results", type=Path, default=Path("outputs/results"))
    parser.add_argument("--run", help="train: a run named in the config")
    parser.add_argument(
        "--confidences",
        choices=("config", "selected"),
        default="config",
        help="test: the reported ones, or those `select` chose for your own models",
    )
    parser.add_argument(
        "--expected", type=Path, default=DEFAULT.with_name("expected.json")
    )
    parser.add_argument(
        "--ours-only", action="store_true", help="test: leave the YOLOv8s-seg runs out"
    )
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args(argv)
    settings = Settings(args.config)

    if args.command == "prepare":
        if args.raw is None:
            raise SystemExit("prepare needs --raw /path/to/BTXRD")
        args.data.mkdir(parents=True, exist_ok=True)
        prepare(args.raw, args.data, settings.config())
    elif args.command == "train":
        if args.run not in settings.runs:
            raise SystemExit(f"--run must be one of {', '.join(settings.runs)}")
        cfg, folder = (
            settings.config(args.run),
            args.runs / args.run / final_test.FOLDER,
        )
        if args.run in settings.ours:
            done = train_fold(args.data, folder, HOLDOUT, cfg, args.device)
            print(json.dumps(done, indent=2))
        else:
            yolo = settings.raw["yolov8s_seg"]
            yolo_baseline.train(
                args.data, folder, HOLDOUT, cfg, args.device,
                yolo["weights"], yolo["epochs"],
            )  # fmt: skip
    elif args.command == "select":
        chosen = final_test.select(args.data, args.runs, settings, args.device)
        print(json.dumps(chosen["confidence"], indent=2))
    elif args.command == "test":
        confidence = settings.confidences()
        if args.confidences == "selected":
            chosen = json.loads((args.runs / "confidences.json").read_text())
            confidence = chosen["confidence"]
        result = final_test.test(
            args.data,
            args.runs,
            args.results,
            settings,
            args.device,
            confidence,
            args.ours_only,
        )
        short = {k: v for k, v in result.items() if k != "models"}
        print(json.dumps(short, indent=2))
    elif args.command == "check":
        result = json.loads((args.results / "result.json").read_text())
        expected = json.loads(args.expected.read_text())
        problems = final_test.check(result, expected, args.tolerance)
        for name in ("ours", "yolov8s_seg"):
            if name not in result:
                print(f"{name:12} not tested, so the comparison was not checked")
                continue
            got, reported = result[name]["dice"], expected[name]["dice"]
            print(f"{name:12} Dice {got:.4f}, reported {reported:.4f}")
        if problems:
            print("\n".join(problems))
            raise SystemExit(f"NOT REPRODUCED: {len(problems)} scores differ")
        print(f"REPRODUCED: every score is within {args.tolerance} of the reported one")
    elif args.command == "several-select":
        chosen = several.select(args.data, args.runs, settings, args.device)
        print(json.dumps(chosen, indent=2))
    elif args.command == "several-test":
        result = several.test(args.data, args.runs, args.results, settings, args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "budget":
        print(json.dumps(budget(settings.config()), indent=2))


if __name__ == "__main__":
    main()
