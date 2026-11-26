"""Keep static calibration but remove dynamic history at localization reset.

TransformListener writes through this wrapper. A delayed callback from the old
session cannot reinsert pre-session dynamics after clear. The wrapped tf2
buffer performs interpolation and lookup as usual; timestamps are unmodified.
This module has no ROS import so the ordering contract can be tested directly.
"""
import math
import threading


class EpochTransformBuffer:
    def __init__(self, buffer, *, now=None, future_tolerance_s=.05):
        self._buffer = buffer
        self._now = now
        self._future_tolerance_s = future_tolerance_s
        self._lock = threading.Lock()
        self._static = {}
        self._not_before_s = None
        self.rejected_dynamic = 0

    def __getattr__(self, name):
        return getattr(self._buffer, name)

    def set_transform(self, transform, authority):
        stamp = transform.header.stamp
        stamp_s = float(stamp.sec) + float(stamp.nanosec) * 1.e-9
        with self._lock:
            if (not math.isfinite(stamp_s) or self._not_before_s is not None
                    and stamp_s < self._not_before_s
                    or self._now is not None and stamp_s > self._now() + self._future_tolerance_s):
                self.rejected_dynamic += 1
                return
            self._buffer.set_transform(transform, authority)

    def set_transform_static(self, transform, authority):
        with self._lock:
            key = (transform.header.frame_id, transform.child_frame_id)
            self._static[key] = (transform, authority)
            self._buffer.set_transform_static(transform, authority)

    def reset(self, not_before_s):
        if not_before_s is not None and (not math.isfinite(not_before_s) or not_before_s < 0):
            raise ValueError('TF session floor must be finite and nonnegative')
        with self._lock:
            self._not_before_s = not_before_s
            self._buffer.clear()
            for transform, authority in self._static.values():
                self._buffer.set_transform_static(transform, authority)
