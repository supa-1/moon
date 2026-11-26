"""DepthAI 2.x RGB-D capture with bounded timestamp pairing.

Geometry follows Luxonis' RGB-depth-aligned Camera example: calibration mesh
and StereoDepth use the same EEPROM K, with default (unset) alpha. An explicit
1080p video field normally scales to the 640x360 depth grid. The dog adapter
can retain 1080p RGB and explicitly map its coordinates to the unchanged grid.
No host image resize, recrop, depth remap, or new camera matrix is mixed in.
"""
from __future__ import annotations
import time
import warnings
from collections import deque
from pathlib import Path
import numpy as np
from .config import VisionConfig, CAMERA_PROFILE
from .shared_state import FrameBundle

class TimestampSynchronizer:
    """Pair nearest device exposure timestamps, discard unpaired old messages."""
    def __init__(self, tolerance_s=0.015, capacity=12):
        self.tolerance_s = tolerance_s
        self.rgb = deque(maxlen=capacity)
        self.depth = deque(maxlen=capacity)

    def add(self, kind, packet):
        if kind not in ("rgb", "depth"):
            raise ValueError(kind)
        getattr(self, kind).append(packet)

    def pop_pair(self):
        if not self.rgb or not self.depth:
            return None
        candidates = []
        for i, rgb in enumerate(self.rgb):
            rt = rgb.getTimestampDevice().total_seconds()
            for j, depth in enumerate(self.depth):
                dt = depth.getTimestampDevice().total_seconds()
                delta = abs(rt-dt)
                if delta <= self.tolerance_s:
                    candidates.append((min(rt, dt), -delta, i, j))
        if not candidates:
            # Keep only packets which could still pair with a later arrival.
            while self.rgb and self.depth:
                rt = self.rgb[0].getTimestampDevice().total_seconds()
                dt = self.depth[0].getTimestampDevice().total_seconds()
                if rt < dt-self.tolerance_s:
                    self.rgb.popleft()
                elif dt < rt-self.tolerance_s:
                    self.depth.popleft()
                else:
                    break
            return None
        _, _, i, j = max(candidates)
        rgb, depth = self.rgb[i], self.depth[j]
        for _ in range(i+1):
            self.rgb.popleft()
        for _ in range(j+1):
            self.depth.popleft()
        return rgb, depth

def capture_monotonic(packet_host_timestamps_s, dai_now_s, host_now_s):
    """DepthAI getTimestamp is in dai.Clock's host-synchronized clock domain.

    Explicitly convert the oldest exposure time into Python monotonic time.
    Reading an old queued packet never turns it into a fresh measurement.
    """
    return float(host_now_s - (dai_now_s - min(packet_host_timestamps_s)))

def load_calibration(path, size, device_id=None, lens_position=None):
    """Only accept raw calibration from this profile and this physical camera."""
    with np.load(Path(path), allow_pickle=False) as data:
        actual = tuple(map(int, np.asarray(data["image_size"]).ravel()))
        if actual != tuple(size):
            raise ValueError(f"Calibration resolution {actual} does not match {size}; old 640x480 is incompatible")
        if "profile" not in data or str(data["profile"].item()) != CAMERA_PROFILE:
            raise ValueError("Calibration profile missing or incompatible")
        if "image_space" not in data or str(data["image_space"].item()) != "raw":
            raise ValueError("Calibration must be measured on the raw RGB stream")
        if device_id is not None and ("device_id" not in data or str(data["device_id"].item()) != device_id):
            raise ValueError("Calibration belongs to a different/unspecified camera")
        if lens_position is not None and ("lens_position" not in data or int(data["lens_position"]) != lens_position):
            raise ValueError("Calibration lens position mismatch")
        k = np.asarray(data["camera_matrix"], dtype=float)
        d = np.asarray(data["dist_coeffs"], dtype=float).ravel()
    if k.shape != (3, 3) or not np.all(np.isfinite(k)) or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera matrix")
    if not np.allclose(k[2], [0, 0, 1]) or d.size not in (4, 5, 8, 12, 14) or not np.all(np.isfinite(d)):
        raise ValueError("Invalid distortion or homogeneous matrix")
    # DepthAI's calibration mesh supports the first eight Brown coefficients.
    if d.size > 8 and np.any(np.abs(d[8:]) > 1e-12):
        raise ValueError("Unsupported nonzero higher-order distortion coefficients")
    return k, d[:8]

class OakDCamera:
    def __init__(self, config=None, *, raw_rgb=False, rgb_size=None):
        self.config = config or VisionConfig()
        self.raw_rgb = raw_rgb
        self.rgb_size = tuple(rgb_size or (self.config.width, self.config.height))
        if self.rgb_size not in ((640, 360), (1280, 720), (1920, 1080)):
            raise ValueError("RGB output must use the existing 16:9 1080p camera field")
        if raw_rgb and self.rgb_size != (self.config.width, self.config.height):
            raise ValueError("Raw calibration must retain the original calibration profile")
        self.device = None
        self.dai = None
        self.q_rgb = self.q_depth = None
        self.rgb_intrinsics = None
        self.calibration_info = None
        self.sync = TimestampSynchronizer(self.config.sync_tolerance_s)

    def start(self):
        if self.device is not None:
            return
        import depthai as dai
        if str(dai.__version__).split(".")[0] != "2":
            raise RuntimeError("This driver requires DepthAI 2.x (validated API target: 2.29); not DepthAI 3.x")
        self.dai = dai
        self.device = dai.Device()
        try:
            calibration = self.device.readCalibration2()
            socket = dai.CameraBoardSocket.CAM_A
            device_id = str(self.device.getMxId())
            lens_position = int(calibration.getLensPosition(socket))
            size = (self.config.width, self.config.height)
            k = np.array(calibration.getCameraIntrinsics(socket, *size), dtype=float)
            distortion = np.array(calibration.getDistortionCoefficients(socket), dtype=float)[:8]
            custom = self.config.calibration_path
            if custom:
                k, distortion = load_calibration(custom, size, device_id, lens_position)
                # RAM-only RGB update. EEPROM and every stereo/extrinsic entry remain intact.
                calibration.setCameraIntrinsics(socket, k.tolist(), *size)
                calibration.setDistortionCoefficients(socket, distortion.tolist())
            self.rgb_intrinsics = (float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2]))
            self.calibration_info = {
                "profile": CAMERA_PROFILE, "image_size": list(size), "device_id": device_id,
                "lens_position": lens_position, "camera_matrix": k.tolist(),
                "dist_coeffs": distortion.tolist(), "source": str(custom or "EEPROM"),
                "alpha": None, "image_space": "raw" if self.raw_rgb else "rectified",
            }
            pipeline = self._create_pipeline(calibration, lens_position)
            self.device.startPipeline(pipeline)
            self.q_rgb = self.device.getOutputQueue("rgb", maxSize=8, blocking=False)
            self.q_depth = self.device.getOutputQueue("depth", maxSize=8, blocking=False)
            try:
                self.device.setIrLaserDotProjectorIntensity(self.config.laser_intensity)
                self.device.setIrFloodLightIntensity(self.config.flood_intensity)
            except RuntimeError as exc:
                warnings.warn(f"IR configuration unavailable: {exc}")
        except Exception:
            self.close()
            raise

    def _create_pipeline(self, calibration, lens_position):
        dai, cfg = self.dai, self.config
        pipeline = dai.Pipeline()
        pipeline.setCalibrationData(calibration)
        rgb = pipeline.create(dai.node.Camera)
        rgb.setBoardSocket(dai.CameraBoardSocket.CAM_A)
        # DepthAI 2.x Camera has separate sensor, video and preview sizes.
        # Keep the 16:9 video field intact and downscale through preview; a small
        # video size can crop the field instead of matching the scaled EEPROM K.
        rgb.setSize(1920, 1080)
        rgb.setVideoSize(1920, 1080)
        rgb.setPreviewSize(*self.rgb_size)
        # Camera (unlike ColorCamera) defaults to BGR/interleaved/keep-aspect;
        # both sizes are 16:9, so preview adds no further aspect-ratio crop.
        rgb.setFps(cfg.fps)
        rgb.initialControl.setManualFocus(lens_position)
        if not self.raw_rgb:
            rgb.setMeshSource(dai.CameraProperties.WarpMeshSource.CALIBRATION)
        else:
            rgb.setMeshSource(dai.CameraProperties.WarpMeshSource.NONE)
        # Deliberately no setCalibrationAlpha / setAlphaScaling. Both use original K.
        left = pipeline.create(dai.node.MonoCamera)
        right = pipeline.create(dai.node.MonoCamera)
        for cam, socket in ((left, dai.CameraBoardSocket.CAM_B), (right, dai.CameraBoardSocket.CAM_C)):
            cam.setBoardSocket(socket)
            cam.setResolution(dai.MonoCameraProperties.SensorResolution.THE_720_P)
            cam.setFps(cfg.fps)
        stereo = pipeline.create(dai.node.StereoDepth)
        stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.HIGH_DENSITY)
        stereo.setLeftRightCheck(True)
        stereo.setExtendedDisparity(True)
        stereo.setSubpixel(False)
        stereo.setDepthAlign(dai.CameraBoardSocket.CAM_A)
        stereo.setOutputSize(cfg.width, cfg.height)
        stereo.setOutputKeepAspectRatio(True)
        left.out.link(stereo.left)
        right.out.link(stereo.right)
        for name, output in (("rgb", rgb.preview), ("depth", stereo.depth)):
            xout = pipeline.create(dai.node.XLinkOut)
            xout.setStreamName(name)
            output.link(xout.input)
        return pipeline

    def _next_pair(self):
        if self.device is None:
            raise RuntimeError("Camera has not been started")
        deadline = time.monotonic() + self.config.frame_timeout_s
        while time.monotonic() < deadline:
            for kind, queue in (("rgb", self.q_rgb), ("depth", self.q_depth)):
                for packet in queue.tryGetAll():
                    self.sync.add(kind, packet)
            pair = self.sync.pop_pair()
            if pair is not None:
                host_now = time.monotonic()
                clock_now = self.dai.Clock.now().total_seconds()
                captured = capture_monotonic(
                    [p.getTimestamp().total_seconds() for p in pair], clock_now, host_now)
                age = host_now-captured
                if -0.005 <= age <= self.config.max_frame_age_s:
                    return pair[0], pair[1], captured
            time.sleep(0.001)
        raise TimeoutError("No fresh RGB/depth pair within timestamp tolerance")

    def _color_frame(self, packet):
        color = packet.getCvFrame()
        expected = (self.rgb_size[1], self.rgb_size[0], 3)
        if color.shape != expected:
            raise RuntimeError(
                f"Unexpected RGB size {color.shape}; expected {expected}. "
                "Check Camera.preview size/output link; do not resize RGB or depth on the host")
        return color

    def next_bundle(self):
        if self.raw_rgb:
            raise RuntimeError("Raw calibration camera cannot provide geometric RGB-D observations")
        if self.rgb_size != (self.config.width, self.config.height):
            raise RuntimeError("Use the dog RGB adapter to map high-resolution RGB to depth coordinates")
        rgb, depth, captured = self._next_pair()
        color, depth_mm = self._color_frame(rgb), depth.getFrame()
        expected_depth = (self.config.height, self.config.width)
        if depth_mm.shape != expected_depth:
            raise RuntimeError(
                f"Unexpected depth size {depth_mm.shape}; expected {expected_depth}. "
                "Check StereoDepth alignment/output size; do not resize depth on the host")
        return FrameBundle(
            color.copy(), depth_mm.copy(), self.rgb_intrinsics, int(rgb.getSequenceNum()), captured,
            rgb.getTimestampDevice().total_seconds(), depth.getTimestampDevice().total_seconds())

    def calibration_image(self):
        if not self.raw_rgb:
            raise RuntimeError("Calibration images must be acquired with raw_rgb=True")
        rgb, _, _ = self._next_pair()
        return self._color_frame(rgb)

    def close(self):
        if self.device is not None:
            try:
                self.device.close()
            finally:
                self.device = None
        self.q_rgb = self.q_depth = None
        self.sync = TimestampSynchronizer(self.config.sync_tolerance_s)

    stop = close
