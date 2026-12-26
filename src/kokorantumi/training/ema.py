"""A running average of the weights, kept beside the model during training.

It only watches: gradients, optimiser and the model being trained are the same
with or without it. Validation Dice jumps from epoch to epoch because the
weights do; the average smooths that out. It adds no parameters to the final
model.

The average restarts when joint training starts, because the mask decoder is
untrained until then. The decay is 0.998, which looks back over about 500
steps (three epochs here). Ultralytics' 0.9999 suits longer runs."""

from __future__ import annotations

import copy

import torch


class WeightAverage:
    def __init__(self, model, decay: float, state: dict | None = None):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = decay, 0
        if state:
            self.model.load_state_dict(state["model"])
            self.updates = state["updates"]

    @torch.no_grad()
    def update(self, model) -> None:
        self.updates += 1
        # early on, follow the model closely instead of remembering the start
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        current = model.state_dict()
        for key, value in self.model.state_dict().items():
            if value.dtype.is_floating_point:
                value.lerp_(current[key].to(value.dtype), 1 - decay)
            else:
                value.copy_(current[key])

    def state(self) -> dict:
        return {"model": self.model.state_dict(), "updates": self.updates}
