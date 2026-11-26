"""JSON configuration; importing this module never opens hardware."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAMERA_PROFILE = "oak_camera_1080p_preview_640x360_calibration_mesh_default_k_v2"

@dataclass(frozen=True)
class VisionConfig:
    width: int = 640
    height: int = 360
    fps: int = 30
    frame_timeout_s: float = 2.0
    sync_tolerance_s: float = 0.015
    max_frame_age_s: float = 0.75
    calibration_path: str | None = None
    laser_intensity: float = 0.7
    flood_intensity: float = 0.0
    yolo_checkpoint: str = str(ROOT / "models" / "yolo.pt")
    yolo_confidence: float = 0.4
    yolo_image_size: int = 416
    target_class_id: int | None = None
    sam2_checkpoint: str = str(ROOT / "models" / "sam2.pt")
    sam2_model_config: str = "configs/sam2.1/sam2.1_hiera_t.yaml"
    min_depth_m: float = 0.20
    max_depth_m: float = 2.0
    min_valid_pixels: int = 40
    cluster_bin_m: float = 0.025
    cluster_tolerance_m: float = 0.045
    min_confidence: float = 0.30
    target_match_iou: float = 0.30
    target_match_center_px: float = 30.0

    def __post_init__(self):
        for name in ("fps", "frame_timeout_s", "sync_tolerance_s", "max_frame_age_s",
                     "min_depth_m", "max_depth_m", "cluster_bin_m", "cluster_tolerance_m",
                     "yolo_confidence", "min_confidence", "laser_intensity", "flood_intensity",
                     "target_match_iou", "target_match_center_px"):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if (self.width, self.height) != (640, 360):
            raise ValueError("Camera profile is fixed at 640x360; do not resize depth independently")
        if self.fps <= 0 or not 0 < self.sync_tolerance_s < 0.5 / self.fps:
            raise ValueError("Sync tolerance must be less than half a camera period")
        if not 0 < self.min_depth_m < self.max_depth_m:
            raise ValueError("Invalid depth range")
        if self.min_valid_pixels < 3 or self.cluster_bin_m <= 0 or self.cluster_tolerance_m <= 0:
            raise ValueError("Invalid depth clustering configuration")
        if self.frame_timeout_s <= 0 or self.max_frame_age_s <= 0:
            raise ValueError("Frame timeout and age must be positive")
        if not 0 <= self.min_confidence <= 1 or not 0 <= self.yolo_confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")
        if not 0 <= self.laser_intensity <= 1 or not 0 <= self.flood_intensity <= 1:
            raise ValueError("IR intensity must be between 0 and 1")
        if not 0 <= self.target_match_iou <= 1 or self.target_match_center_px < 0:
            raise ValueError("Invalid target association thresholds")

def load_config(path=None):
    if path is None:
        return VisionConfig()
    path = Path(path).expanduser().resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    data = data.get("vision", data)
    unknown = set(data) - {f.name for f in fields(VisionConfig)}
    if unknown:
        raise ValueError(f"Unknown vision settings: {sorted(unknown)}")
    for name in ("calibration_path", "yolo_checkpoint", "sam2_checkpoint"):
        if data.get(name):
            candidate = Path(data[name]).expanduser()
            data[name] = str(candidate if candidate.is_absolute() else path.parent / candidate)
    return VisionConfig(**data)
