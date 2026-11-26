"""Synchronous vision API consumed by the USB bridge."""
from __future__ import annotations
import time
from dataclasses import replace
from .config import load_config
from .shared_state import Observation
from .detector import TargetTracker, YoloDetector
from .grasp import clustered_depth_mask, estimate_surface

class VisionSystem:
    """One call consumes one synchronized RGB-D bundle; no stale result reuse.

    Only call from one thread. A missing/invalid/old target returns None and
    clears last_observation and target association immediately.
    """
    def __init__(self, config_path=None, device="auto", segmentation="bbox",
                 target_class_id=None, *, camera=None, detector=None, segmenter=None,
                 config=None, clock=time.monotonic):
        if segmentation not in ("bbox", "sam2"):
            raise ValueError("segmentation must be 'bbox' or 'sam2'")
        self.config = config or load_config(config_path)
        if target_class_id is not None:
            self.config = replace(self.config, target_class_id=target_class_id)
        self.device, self.segmentation = device, segmentation
        self.camera, self.detector, self.segmenter = camera, detector, segmenter
        self.tracker = TargetTracker(self.config)
        self.clock = clock
        self.started = False
        self.last_observation = None
        self.last_bundle = None
        self.last_mask = None
        self.last_reason = "not_started"
        self._last_frame = -1

    def start(self):
        if self.started:
            return self
        if self.camera is None:
            from .camera import OakDCamera
            self.camera = OakDCamera(self.config)
        if self.detector is None:
            self.detector = YoloDetector(self.config, self.device)
        if self.segmentation == "sam2" and self.segmenter is None:
            from .segmenter import Sam2Segmenter
            self.segmenter = Sam2Segmenter(self.config, self.device)
        try:
            # Validate/load models before opening the camera.
            self.detector.start()
            if self.segmentation == "sam2":
                self.segmenter.start()
            self.camera.start()
            self.started = True
            self.last_reason = "ready"
            return self
        except Exception:
            self.close()
            raise

    def _invalidate(self, reason):
        self.last_observation = None
        self.last_mask = None
        self.tracker.clear()
        self.last_reason = reason
        return None

    def observe(self):
        if not self.started:
            raise RuntimeError("Call VisionSystem.start() first")
        self.last_observation = None
        self.last_mask = None
        self.last_bundle = None
        try:
            bundle = self.camera.next_bundle()
            self.last_bundle = bundle
            age = self.clock()-bundle.captured_monotonic
            if not -0.005 <= age <= self.config.max_frame_age_s:
                return self._invalidate("stale_frame")
            if abs(bundle.rgb_device_timestamp_s-bundle.depth_device_timestamp_s) > self.config.sync_tolerance_s:
                return self._invalidate("unsynchronized_frame")
            if bundle.frame_number <= self._last_frame:
                return self._invalidate("duplicate_or_reordered_frame")
            self._last_frame = bundle.frame_number
            detections = self.detector.detect(bundle)
            if self.config.target_class_id is not None:
                detections = [d for d in detections if d.class_id == self.config.target_class_id]
            selection = self.tracker.select(detections, bundle.depth_mm.shape)
            if selection is None:
                return self._invalidate("no_target")
            target, target_id = selection
            mask, segmentation_score = None, 1.0
            if self.segmentation == "sam2":
                mask, segmentation_score = self.segmenter.segment(bundle, target)
            mask = clustered_depth_mask(bundle.depth_mm, target.bbox_xyxy, self.config, mask)
            estimate = estimate_surface(mask, bundle.depth_mm, bundle.intrinsics,
                                        target.confidence, segmentation_score, self.config)
            if estimate is None or estimate.confidence < self.config.min_confidence:
                return self._invalidate("invalid_depth_or_confidence")
            # Slow inference cannot relabel an old exposure as a fresh command.
            if self.clock()-bundle.captured_monotonic > self.config.max_frame_age_s:
                return self._invalidate("inference_result_expired")
            result = Observation(
                estimate.position_m, estimate.confidence, target_id, bundle.frame_number,
                bundle.captured_monotonic, estimate.normal, estimate.width_m, target.class_id,
                target.class_name, target.bbox_xyxy, estimate.valid_pixels)
            self.last_observation, self.last_mask, self.last_reason = result, mask, "ok"
            return result
        except TimeoutError:
            return self._invalidate("camera_timeout")
        except Exception:
            self._invalidate("error")
            raise

    def close(self):
        try:
            if self.camera is not None:
                self.camera.close()
        finally:
            self.started = False
            self._last_frame = -1
            self.last_bundle = None
            self._invalidate("closed")

    def __enter__(self):
        return self.start()

    def __exit__(self, *args):
        self.close()
