"""The training loop: detector warm-up, then everything together."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..data import filtering
from ..data.dataset import Radiographs, load_example, load_split, loader
from ..evaluation import metrics
from ..evaluation.predict import evaluate
from ..models.network import Kokorantumi
from .ema import WeightAverage
from .losses import Losses


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Diverged(SystemExit):
    """Training produced a non-finite loss."""


def optimiser_for(model, cfg: Config, epochs: int, steps: int):
    decay, plain = [], []
    for parameter in model.parameters():
        (decay if parameter.ndim > 1 else plain).append(parameter)
    optimiser = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": plain, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
    )
    total, warmup = max(1, epochs * steps), cfg.warmup_epochs * steps

    def shape(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))

    return optimiser, torch.optim.lr_scheduler.LambdaLR(optimiser, shape)


def calibrate_filter(records, cfg: Config, sample: int = 40):
    """Choose the filter on training images of this fold only."""
    if not cfg.use_osgdf:
        return None
    step = max(1, len(records) // sample)
    images = [load_example(r, cfg.image_size)[0] for r in records[::step][:sample]]
    return filtering.calibrate(images, seed=cfg.seed, mode=cfg.sg_mode)


def save_state(path: Path, **state) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)  # a killed session never leaves half a file


def train_fold(
    data_dir: Path,
    out_dir: Path,
    fold: int,
    cfg: Config,
    device: str,
    resume: bool = True,
) -> dict:
    """Detector warm-up, then joint training. best.pt holds the weights of the
    best validation epoch. Rerun after a session ends to continue. The test
    images are never read here."""
    seed_everything(cfg.seed + fold)
    out_dir.mkdir(parents=True, exist_ok=True)
    split = load_split(data_dir, fold, cfg)
    last_path, best_path = out_dir / "last.pt", out_dir / "best.pt"
    state = None
    if resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        changed = {
            k
            for k, v in cfg.to_dict().items()
            if state["config"].get(k, getattr(Config(), k)) != v
            and k not in ("workers", "pretrained")
        }
        if changed:
            raise SystemExit(f"{last_path} used different settings: {sorted(changed)}")
    sg = state["sg"] if state else calibrate_filter(split["train"], cfg)
    (out_dir / "filter.json").write_text(json.dumps(sg, indent=2))

    model = Kokorantumi(cfg).to(device)
    losses = Losses(model)
    train_loader = loader(Radiographs(split["train"], cfg, sg, train=True), cfg, True)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    if state:
        model.load_state_dict(state["model"])

    best = state["best"] if state else -1.0
    best_raw = state.get("best_raw", -1.0) if state else -1.0  # used with cfg.ema only
    stages = (("detector", cfg.det_epochs), ("joint", cfg.epochs))
    for number, (stage, epochs) in enumerate(stages):
        if state and number < state["stage"]:
            continue
        optimiser, schedule = optimiser_for(model, cfg, epochs, len(train_loader))
        start, averaged = 0, None
        if state and number == state["stage"]:
            start = state["epoch"] + 1
            averaged = state.get("average")
            optimiser.load_state_dict(state["optimiser"])
            schedule.load_state_dict(state["schedule"])
            scaler.load_state_dict(state["scaler"])
        average = None
        if stage == "joint" and cfg.ema:
            average = WeightAverage(model, cfg.ema, averaged)
        for epoch in range(start, epochs):
            model.train()
            began, sums = time.time(), {}
            for batch in train_loader:
                optimiser.zero_grad(set_to_none=True)
                with torch.autocast("cuda", enabled=use_amp):
                    total, parts = losses(model, batch, device, stage == "joint")
                if not torch.isfinite(total):
                    raise Diverged(f"loss became {float(total)} at {stage} {epoch}")
                scaler.scale(total).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(optimiser)
                scaler.update()
                schedule.step()
                if average:
                    average.update(model)
                for key, value in parts.items():
                    sums[key] = sums.get(key, 0.0) + value / len(train_loader)
            line = {
                "stage": stage,
                "epoch": epoch,
                **sums,
                "seconds": round(time.time() - began, 1),
            }
            if stage == "joint":
                rows, _ = evaluate(
                    model, split["val"], cfg, sg, device, with_hd95=False
                )
                line["val_dice"] = metrics.summarise(rows)["dice_per_image"]
                judged = model
                if average:
                    # Validating both also keeps the random sequence of the
                    # reported runs, so do not drop the first evaluation.
                    # best_raw.pt is what training without averaging would give;
                    # best.pt holds the averaged weights
                    line["val_dice_raw"] = line["val_dice"]
                    if line["val_dice_raw"] > best_raw:
                        best_raw = line["val_dice_raw"]
                        save_state(
                            out_dir / "best_raw.pt",
                            model=model.state_dict(),
                            sg=sg,
                            config=cfg.to_dict(),
                        )
                    judged = average.model
                    rows, _ = evaluate(
                        judged, split["val"], cfg, sg, device, with_hd95=False
                    )
                    line["val_dice"] = metrics.summarise(rows)["dice_per_image"]
                if line["val_dice"] > best:
                    best = line["val_dice"]
                    save_state(
                        best_path,
                        model=judged.state_dict(),
                        sg=sg,
                        config=cfg.to_dict(),
                    )
            print(json.dumps(line), flush=True)
            with (out_dir / "log.jsonl").open("a") as handle:
                handle.write(json.dumps(line) + "\n")
            save_state(
                last_path,
                model=model.state_dict(),
                sg=sg,
                config=cfg.to_dict(),
                stage=number,
                epoch=epoch,
                best=best,
                best_raw=best_raw,
                average=average.state() if average else None,
                optimiser=optimiser.state_dict(),
                schedule=schedule.state_dict(),
                scaler=scaler.state_dict(),
            )
        state = None

    return {"fold": fold, "val_dice": best}
