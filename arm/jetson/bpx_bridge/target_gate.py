"""Select a fresh target from one valid frame or a consistent sample window."""
from __future__ import annotations

from collections import deque
import math
import time


class TargetGate:
    def __init__(self, samples: int = 3, tolerance_mm: float = 8.0,
                 min_confidence: float = 0.65, max_age_ms: int = 750,
                 window_s: float = 3.0):
        if samples < 1 or not math.isfinite(tolerance_mm) or tolerance_mm <= 0 or not 0 <= min_confidence <= 1 or not 1 <= max_age_ms <= 2000 or not math.isfinite(window_s) or window_s <= 0:
            raise ValueError("Invalid target gate configuration")
        self.samples, self.tolerance_mm = samples, tolerance_mm
        self.min_confidence, self.max_age_ms = min_confidence, max_age_ms
        self.window_s = window_s
        self.history = deque(maxlen=samples)
        self.reason = "waiting"

    def reset(self, reason: str = "no target") -> None:
        self.history.clear()
        self.reason = reason

    def update(self, observation, now: float | None = None):
        now = time.monotonic() if now is None else now
        if observation is None:
            self.reset()
            return None
        xyz = observation.position_m
        age_ms = (now - observation.captured_monotonic) * 1000.0
        if not math.isfinite(age_ms) or age_ms < -10 or age_ms > self.max_age_ms:
            self.reset("stale observation")
            return None
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz) or xyz[2] <= 0:
            self.reset("invalid position")
            return None
        if not math.isfinite(observation.confidence) or observation.confidence < self.min_confidence:
            self.reset("low confidence")
            return None
        if self.history and observation.target_id != self.history[-1].target_id:
            self.reset("target switched")
        if self.history and observation.frame_number <= self.history[-1].frame_number:
            self.reason = "duplicate/older frame"
            return None
        while self.history and now - self.history[0].captured_monotonic > self.window_s:
            self.history.popleft()
        # Pairwise agreement, rather than a moving average that can hide drift.
        if any(math.dist(xyz, item.position_m) * 1000.0 > self.tolerance_mm for item in self.history):
            self.reset("target moving")
        self.history.append(observation)
        if len(self.history) < self.samples:
            self.reason = f"stabilizing {len(self.history)}/{self.samples}"
            return None
        self.reason = "single frame accepted" if self.samples == 1 else "stable"
        return observation
