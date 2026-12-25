"""Command line:  PYTHONPATH=src python -m kokorantumi.cli <command> ..."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import engine, fheo, final, oversample, rescue, verify
from .config import Config
from .data import HOLDOUT, prepare

# Gap 2 and 3 experiments: each changes one thing from the full model.
ABLATIONS = {
    "full": {},
    "no_osgdf": {"use_osgdf": False},
    "separable_filter": {"sg_mode": "separable"},
    "detector_aug": {"mosaic_prob": 0.5},
    # larger input; the batch is halved so the pixels per step stay similar
    "size_640": {"image_size": 640, "batch_size": 12},
    "size_768": {"image_size": 768, "batch_size": 8},
    "no_biformer": {"use_biformer": False},
    "no_rtrb": {"use_rtrb": False},
    "self_only": {"attention": "sa"},
    "cross_only": {"attention": "ca"},
    "multiply_residual": {"residual": "mul"},
    "context_1.5": {"context_scale": 1.5},
    "context_3.0": {"context_scale": 3.0},
    "ring": {"ring": True},
    "three_rois": {"max_rois": 3},
    # small-tumour training images shown three times; second seeds of both
    "oversample": {"small_repeat": 3},
    "full_seed43": {"seed": 43},
    "oversample_seed43": {"small_repeat": 3, "seed": 43},
    # averaged weights; each run also keeps its ordinary best model to compare with
    "ema_seed44": {"ema": 0.998, "seed": 44},
    "ema_seed45": {"ema": 0.998, "seed": 45},
}


def _variant_name(name: str) -> str:
    if name in ABLATIONS or name.startswith(("yolov8s_seg", "yolo11s_seg")):
        return name
    if name in ("unet_resnet34", "segformer_b0"):
        return name
    raise argparse.ArgumentTypeError(f"unknown variant {name!r}")


def build_config(args) -> Config:
    values = dict(ABLATIONS.get(args.variant, {}))
    if args.config:
        values = {**json.loads(Path(args.config).read_text()), **values}
    for item in args.set:
        key, _, raw = item.partition("=")
        default = getattr(Config(), key, None)
        if default is None:
            raise SystemExit(f"unknown setting {key!r}")
        if isinstance(default, bool):
            values[key] = raw.lower() in ("1", "true", "yes")
        else:
            values[key] = type(default)(raw)
    return Config.from_dict(values)


def tune(args, cfg: Config) -> None:
    """Proxy search on fold 0 (validation only), then the best quarter again
    with longer training (successive halving)."""
    seen: dict[str, float] = {}

    def run(params: dict, epochs: int) -> float:
        key = json.dumps({**params, "epochs": epochs}, sort_keys=True)
        if key not in seen:
            trial = Config.from_dict(
                {
                    **cfg.to_dict(),
                    **params,
                    "epochs": epochs,
                    "det_epochs": 0,
                    "warmup_epochs": 1,
                }
            )
            folder = args.out / "trials" / str(len(seen))
            try:
                seen[key] = engine.train_fold(
                    args.data, folder, 0, trial, args.device, test=False
                )["val_dice"]
            except engine.Diverged as error:  # a bad setting, not a failed search
                print(f"trial scored 0: {error}")
                seen[key] = 0.0
            for checkpoint in folder.glob("*.pt"):
                checkpoint.unlink()
            with (args.out / "trials.jsonl").open("a") as handle:
                handle.write(
                    json.dumps(
                        {"params": params, "epochs": epochs, "val_dice": seen[key]}
                    )
                    + "\n"
                )
        return seen[key]

    args.out.mkdir(parents=True, exist_ok=True)
    finished = args.out / "trials.jsonl"
    if finished.exists():  # the search is seeded, so finished trials replay
        for line in finished.read_text().splitlines():
            trial = json.loads(line)
            key = {**trial["params"], "epochs": trial["epochs"]}
            seen[json.dumps(key, sort_keys=True)] = trial["val_dice"]
    fheo.optimise(
        lambda x: run(fheo.decode(x), args.proxy_epochs),
        4,
        args.population,
        args.iterations,
        cfg.seed,
        log=lambda t, best: print(f"iteration {t}: best val dice {best:.4f}"),
    )
    ranked = sorted(seen, key=seen.get, reverse=True)
    finalists = [json.loads(k) for k in ranked[: max(1, args.population // 4)]]
    for params in finalists:
        params.pop("epochs")
    winner = max(finalists, key=lambda p: run(p, args.final_epochs))
    (args.out / "best_params.json").write_text(json.dumps(winner, indent=2))
    print(json.dumps(winner, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="kokorantumi")
    parser.add_argument(
        "command",
        choices=[
            "prepare",
            "train",
            "test",
            "pool",
            "summary",
            "leaderboard",
            "compare-tags",
            "compare",
            "choose-conf",
            "tune",
            "budget",
            "paper-numbers",
            "check-fheo",
            "check-filter",
            "check-confound",
            "check-misses",
            "check-boxes",
            "check-rescue",
            "tune-rescue",
            "judge-oversample",
            "judge-ema",
            "final-settings",
            "final-test",
            "baseline",
        ],
    )
    parser.add_argument("--raw", type=Path, help="BTXRD folder (prepare)")
    parser.add_argument("--data", type=Path, default=Path("outputs/kokorantumi/data"))
    parser.add_argument("--out", type=Path, default=Path("outputs/kokorantumi/runs"))
    parser.add_argument(
        "--fold", default="0", help="0-4, all, or holdout (the 70/15/15 split)"
    )
    parser.add_argument(
        "--part", default="test", choices=("test", "val"), help="test: images to score"
    )
    parser.add_argument(
        "--base-tag", default="", help="compare-tags: the tag to compare against"
    )
    parser.add_argument("--variant", default="full", type=_variant_name)
    parser.add_argument("--config", help="JSON file of settings, e.g. best_params.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=0,
        help="baseline training size (default: image_size)",
    )
    parser.add_argument("--baseline-epochs", type=int, default=150)
    parser.add_argument("--semantic-epochs", type=int, default=60)
    parser.add_argument(
        "--models", default="full", help="leaderboard: comma-separated variants"
    )
    parser.add_argument("--base", default="full", help="compare: what to compare with")
    parser.add_argument("--tag", default="", help="compare the _tuned results")
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--proxy-epochs", type=int, default=8)
    parser.add_argument("--final-epochs", type=int, default=20)
    parser.add_argument(
        "--no-test", action="store_true", help="train: leave the test images alone"
    )
    args = parser.parse_args(argv)
    cfg = build_config(args)

    if args.command == "prepare":
        if args.raw is None:
            raise SystemExit("prepare needs --raw /path/to/BTXRD")
        args.data.mkdir(parents=True, exist_ok=True)
        prepare(args.raw, args.data, cfg)
        return
    if args.command == "tune":
        tune(args, cfg)
        return

    run_dir = args.out / args.variant
    if args.fold == "holdout":
        folds = [HOLDOUT]
    else:
        folds = range(cfg.n_folds) if args.fold == "all" else [int(args.fold)]
    if args.command == "train":
        for fold in folds:
            result = engine.train_fold(
                args.data,
                run_dir / f"fold_{fold}",
                fold,
                cfg,
                args.device,
                test=not args.no_test,
            )
            print(json.dumps(result, indent=2))
    elif args.command == "test":
        for fold in folds:
            changed = {
                item.partition("=")[0]: getattr(cfg, item.partition("=")[0])
                for item in args.set
            }
            result = engine.test_fold(
                args.data,
                run_dir / f"fold_{fold}",
                fold,
                args.device,
                changed,
                tag=("_val" if args.part == "val" else "")
                + (
                    "_" + "_".join(f"{k}{v}" for k, v in changed.items())
                    if changed
                    else ""
                ),
                part=args.part,
            )
            print(json.dumps(result, indent=2))
    elif args.command == "choose-conf":
        for fold in folds:
            changed = {
                item.partition("=")[0]: getattr(cfg, item.partition("=")[0])
                for item in args.set
            }
            result = engine.choose_conf(
                args.data,
                run_dir / f"fold_{fold}",
                fold,
                args.device,
                settings=changed,
                tag="_tuned" + "".join(f"_{k}{v}" for k, v in changed.items()),
            )
            print(json.dumps(result, indent=2))
    elif args.command == "pool":
        print(json.dumps(engine.pooled(run_dir, cfg.n_folds), indent=2))
    elif args.command == "summary":
        result = engine.summary(
            args.out,
            args.variant,
            folds if args.fold == "holdout" else cfg.n_folds,
            tag=args.tag,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "compare-tags":
        print(
            json.dumps(
                engine.compare_tags(
                    args.out, args.variant, folds[0], args.tag, base_tag=args.base_tag
                ),
                indent=2,
            )
        )
    elif args.command == "compare":
        result = engine.compare(
            args.out,
            args.variant,
            folds if args.fold == "holdout" else cfg.n_folds,
            base=args.base,
            tag=args.tag,
        )
        print(json.dumps(result, indent=2))
    elif args.command == "leaderboard":
        print(
            json.dumps(
                engine.leaderboard(
                    args.out,
                    args.models.split(","),
                    folds if args.fold == "holdout" else cfg.n_folds,
                    base=args.base,
                ),
                indent=2,
            )
        )
    elif args.command == "budget":
        print(json.dumps(verify.budget(cfg), indent=2))
    elif args.command == "paper-numbers":
        print(json.dumps(verify.paper_numbers(), indent=2))
    elif args.command == "check-fheo":
        print(json.dumps(verify.fheo_against_random(), indent=2))
    elif args.command == "check-filter":
        print(json.dumps(verify.filter_table(args.data, cfg), indent=2))
    elif args.command == "baseline":
        from . import baseline, semantic

        variant = baseline.NAME if args.variant == "full" else args.variant
        module = semantic if variant in semantic.MODELS else baseline
        for fold in folds:
            folder = (
                args.out
                / (
                    variant
                    if module is semantic
                    else baseline.folder_name(args.imgsz, variant)
                )
                / f"fold_{fold}"
            )
            if module is semantic:
                module.train(args.data, folder, fold, cfg, args)
            else:
                module.train(args.data, folder, fold, cfg, args, variant)
            if args.no_test:
                continue
            print(
                json.dumps(module.score(args.data, folder, fold, cfg, args), indent=2)
            )
    elif args.command == "check-misses":
        print(
            json.dumps(
                verify.where_it_fails(
                    args.data, run_dir / f"fold_{folds[0]}", folds[0], args.tag
                ),
                indent=2,
            )
        )
    elif args.command == "check-boxes":
        print(
            json.dumps(
                verify.box_quality(
                    args.data, run_dir / f"fold_{folds[0]}", folds[0], args.device
                ),
                indent=2,
            )
        )
    elif args.command == "check-rescue":
        folder = run_dir / f"fold_{folds[0]}"
        result = rescue.diagnose(args.data, folder, folds[0], args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "tune-rescue":
        folder = run_dir / f"fold_{folds[0]}"
        result = rescue.tune(args.data, folder, folds[0], args.device)
        print(json.dumps(result, indent=2))
        if result["decision"]["adopted"]:
            comparison = engine.compare_tags(
                args.out, args.variant, folds[0], "_rescue"
            )
            print(json.dumps(comparison, indent=2))
    elif args.command == "judge-oversample":
        result = oversample.judge(args.data, args.out, folds[0], args.device)
        print(json.dumps(result, indent=2))
    elif args.command == "judge-ema":
        pairs = [(f"{n}/best_raw.pt", n) for n in ("ema_seed44", "ema_seed45")]
        result = oversample.judge(
            args.data, args.out, folds[0], args.device, pairs, save_as="ema_result.json"
        )
        print(json.dumps(result, indent=2))
    elif args.command == "final-settings":
        result = final.settle(args.data, args.out, folds[0], cfg, args)
        print(json.dumps(result, indent=2))
    elif args.command == "final-test":
        result = final.test(args.data, args.out, folds[0], cfg, args)
        print(json.dumps(result, indent=2))
    elif args.command == "check-confound":
        print(json.dumps(verify.source_confound(args.data, cfg), indent=2))


if __name__ == "__main__":
    main()
