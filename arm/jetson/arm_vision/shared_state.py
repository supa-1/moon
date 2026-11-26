"""Immutable per-observation records; no shared threaded pipeline."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class FrameBundle:
    color_bgr: np.ndarray
    depth_mm: np.ndarray
    intrinsics: tuple[float, float, float, float]
    frame_number: int
    captured_monotonic: float
    rgb_device_timestamp_s: float
    depth_device_timestamp_s: float

    def __post_init__(self):
        if self.color_bgr.ndim != 3 or self.color_bgr.shape[2] != 3:
            raise ValueError("Expected BGR HxWx3")
        if self.depth_mm.ndim != 2 or self.depth_mm.shape != self.color_bgr.shape[:2]:
            raise ValueError("RGB and aligned depth dimensions must match exactly")
        if len(self.intrinsics) != 4 or not np.all(np.isfinite(self.intrinsics)):
            raise ValueError("Invalid intrinsics")
        if self.intrinsics[0] <= 0 or self.intrinsics[1] <= 0:
            raise ValueError("Focal lengths must be positive")
        if not np.all(np.isfinite([self.captured_monotonic, self.rgb_device_timestamp_s,
                                   self.depth_device_timestamp_s])):
            raise ValueError("Invalid frame timestamps")
        self.color_bgr.setflags(write=False)
        self.depth_mm.setflags(write=False)

@dataclass(frozen=True)
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str

@dataclass(frozen=True)
class Observation:
    position_m: tuple[float, float, float]
    confidence: float
    target_id: int
    frame_number: int
    captured_monotonic: float
    normal: tuple[float, float, float] | None
    width_m: float  # Projected object span ONLY; not a gripper command.
    class_id: int
    class_name: str
    bbox_xyxy: tuple[float, float, float, float]
    valid_pixels: int
