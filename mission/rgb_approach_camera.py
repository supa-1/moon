"""Full-resolution RGB with synchronized, same-field lower-resolution depth."""
from dataclasses import dataclass, replace
from typing import Optional
import numpy as np

RGB_SIZES = {'360p': (640, 360), '720p': (1280, 720), '1080p': (1920, 1080)}


@dataclass
class RgbBundle:
    color_bgr: np.ndarray
    depth_mm: Optional[np.ndarray]
    sequence: int
    captured: float
    sync_delta_s: float


class RgbApproachCamera:
    def __init__(self, settings, vision_config):
        from arm_vision.camera import OakDCamera
        self.rgb_size = RGB_SIZES[settings.get('rgb_resolution', '360p')]
        self.depth_size = (vision_config.width, vision_config.height)
        self.camera=OakDCamera(replace(vision_config,
            fps=settings['mono_fps'],sync_tolerance_s=settings['depth_sync_tolerance_s'],
            laser_intensity=settings['ir_laser_intensity'],flood_intensity=settings['ir_flood_intensity']),
            rgb_size=self.rgb_size)

    def start(self):
        self.camera.start()
        return self

    def next_bundle(self, include_depth=True):
        rgb,depth,captured=self.camera._next_pair()
        image=self.camera._color_frame(rgb)
        depth_mm=depth.getFrame() if include_depth else None
        if (image.shape != (self.rgb_size[1], self.rgb_size[0], 3) or image.dtype!=np.uint8 or
                (include_depth and (depth_mm.shape != (self.depth_size[1], self.depth_size[0]) or
                                    depth_mm.dtype!=np.uint16))):
            raise RuntimeError('RGB/depth geometry or dtype mismatch; refusing depth measurement')
        delta=abs(rgb.getTimestampDevice().total_seconds()-depth.getTimestampDevice().total_seconds())
        return RgbBundle(image.copy(),None if depth_mm is None else depth_mm.copy(),
                         int(rgb.getSequenceNum()),captured,delta)

    def close(self):
        self.camera.close()
