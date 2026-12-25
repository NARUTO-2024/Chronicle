"""Checkpoint at the first optimizer update crossing each epoch fraction."""
from __future__ import annotations

import math

from transformers import TrainerCallback


class EpochIntervalCheckpointCallback(TrainerCallback):
    def __init__(self, interval: float):
        if not math.isfinite(interval) or not 0 < interval <= 1:
            raise ValueError("Checkpoint epoch interval must be in (0, 1]")
        self.interval = interval
        self.completed_intervals = 0

    def _intervals_at(self, epoch):
        return math.floor(float(epoch or 0) / self.interval + 1e-9)

    def on_train_begin(self, args, state, control, **kwargs):
        # Reconstruct from restored TrainerState, including resumes between saves.
        self.completed_intervals = self._intervals_at(state.epoch)
        return control

    def on_step_end(self, args, state, control, **kwargs):
        completed = self._intervals_at(state.epoch)
        if completed > self.completed_intervals:
            control.should_save = True
            self.completed_intervals = completed
        return control
