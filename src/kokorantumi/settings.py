"""Read reproduce/config.yaml, the one place that holds every setting."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import yaml

from .config import Config

DEFAULT = Path(__file__).resolve().parents[2] / "reproduce" / "config.yaml"


class Settings:
    def __init__(self, path: Path = DEFAULT):
        self.raw = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(Config)}
        unknown = set(self.raw["ours"]["settings"]) - known
        if unknown:
            raise SystemExit(f"{path}: unknown settings {sorted(unknown)}")
        self.ours = self.raw["ours"]["runs"]
        self.yolo = self.raw["yolov8s_seg"]["runs"]
        self.runs = {**self.ours, **self.yolo}
        self.max_tumours = self.raw["max_tumours"]
        self.max_false_masks = round(1 - self.raw["min_normal_clean"], 6)

    def config(self, run: str = "") -> Config:
        """Settings of one training run; without a run, those that prepare the
        data (the seed is then the split's)."""
        seed = self.runs[run]["seed"] if run else self.raw["split"]["seed"]
        return Config.from_dict({**self.raw["ours"]["settings"], "seed": seed})

    def confidences(self) -> dict[str, float]:
        return {name: run["confidence"] for name, run in self.runs.items()}
