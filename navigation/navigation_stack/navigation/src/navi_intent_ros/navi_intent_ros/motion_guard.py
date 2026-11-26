"""ROS-independent, conservative grid check of a short constant-twist rollout.

This validates a navigation suggestion against one map snapshot. It does not
model actuator delay, stopping distance, moving obstacles or localization error.
The execution controller still owns those protections.
"""
from dataclasses import dataclass
import math
import numbers

import numpy as np


def _finite(value):
    return (not isinstance(value, bool) and isinstance(value, numbers.Real)
            and math.isfinite(value))


@dataclass(frozen=True)
class _Map:
    frame: str
    stamp: float
    resolution: float
    origin_x: float
    origin_y: float
    free: np.ndarray


class MotionGuard:
    """Accept OccupancyGrid-shaped messages without importing ROS.

    ``ingest(message)`` replaces the map and returns None on success, or a
    diagnostic on failure. A bad replacement invalidates the previous map.
    ``check(record, pose, now, extra_allowed=None)`` returns None if a valid
    suggestion passes, otherwise a reason. Invalid records are already stopped
    and are left alone. ``pose`` has x/y/yaw/stamp_s attributes; an optional
    ``extra_allowed(x, y)`` checks each predicted center against another region.

    Occupancy values 0..34 are known free by default. The producer rounds
    probabilities to integer percent: 35 can represent either side of the
    planner's strict p < .35 boundary, so it is conservatively blocked here.
    """

    def __init__(self, radius_m=.28, horizon_s=2., max_map_age_s=1.,
                 max_pose_age_s=2., future_tolerance_s=.05, free_threshold=34,
                 max_step_m=.025, max_step_rad=.05, max_step_s=.05):
        for name, value in (
                ('radius_m', radius_m), ('horizon_s', horizon_s),
                ('max_map_age_s', max_map_age_s), ('max_pose_age_s', max_pose_age_s),
                ('max_step_m', max_step_m), ('max_step_rad', max_step_rad),
                ('max_step_s', max_step_s)):
            if not _finite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        if not _finite(future_tolerance_s) or future_tolerance_s < 0:
            raise ValueError('future_tolerance_s must be finite and nonnegative')
        if type(free_threshold) is not int or not 0 <= free_threshold < 50:
            raise ValueError('free_threshold must be an integer in 0..49')
        self.radius_m = float(radius_m)
        self.horizon_s = float(horizon_s)
        self.max_map_age_s = float(max_map_age_s)
        self.max_pose_age_s = float(max_pose_age_s)
        self.future_tolerance_s = float(future_tolerance_s)
        self.free_threshold = free_threshold
        self.max_step_m = float(max_step_m)
        self.max_step_rad = float(max_step_rad)
        self.max_step_s = float(max_step_s)
        self._map = None
        self._error = 'motion_waiting_for_map'

    def ingest(self, message):
        self._map = None
        self._error = 'motion_map_invalid'
        try:
            frame = message.header.frame_id
            stamp_message = message.header.stamp
            sec, nanosec = stamp_message.sec, stamp_message.nanosec
            if (isinstance(sec, bool) or not isinstance(sec, numbers.Integral)
                    or isinstance(nanosec, bool) or not isinstance(nanosec, numbers.Integral)
                    or sec < 0 or not 0 <= nanosec < 1_000_000_000):
                raise ValueError('stamp')
            stamp = float(sec) + float(nanosec) * 1.e-9
            if not math.isfinite(stamp) or stamp <= 0:
                raise ValueError('stamp')
            if not isinstance(frame, str) or not frame or frame.startswith('/'):
                raise ValueError('frame')
            info = message.info
            resolution, width, height = info.resolution, info.width, info.height
            if not _finite(resolution) or resolution <= 0:
                raise ValueError('resolution')
            if (isinstance(width, bool) or not isinstance(width, numbers.Integral)
                    or isinstance(height, bool) or not isinstance(height, numbers.Integral)
                    or width <= 0 or height <= 0 or width * height > 4_000_000):
                raise ValueError('size')
            p, q = info.origin.position, info.origin.orientation
            if not all(_finite(v) for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w)):
                raise ValueError('origin')
            # The planner publishes a horizontal, unrotated map. Refuse any
            # rotation rather than silently treating it as identity.
            if (abs(p.z) > 1.e-6 or abs(q.x) > 1.e-6 or abs(q.y) > 1.e-6
                    or abs(q.z) > 1.e-6 or abs(abs(q.w) - 1.) > 1.e-6):
                raise ValueError('origin_rotation')
            values = np.asarray(message.data)
            if (values.ndim != 1 or values.size != width * height
                    or not np.issubdtype(values.dtype, np.integer)
                    or np.any(values < -1) or np.any(values > 100)):
                raise ValueError('data')
            free = ((values >= 0) & (values <= self.free_threshold)).reshape(
                int(height), int(width)).copy()
            self._map = _Map(frame, stamp, float(resolution), float(p.x), float(p.y), free)
            self._error = None
        except (AttributeError, TypeError, ValueError, OverflowError) as error:
            detail = str(error) if isinstance(error, ValueError) else 'structure'
            allowed = {'stamp', 'frame', 'resolution', 'size', 'origin',
                       'origin_rotation', 'data', 'structure'}
            self._error = 'motion_map_invalid_' + (detail if detail in allowed else 'structure')
        return self._error

    def check(self, record, pose, now, extra_allowed=None):
        if record.get('valid') is not True:
            return None
        if self._map is None:
            return self._error or 'motion_waiting_for_map'
        grid = self._map
        if record.get('global_frame') != grid.frame:
            return 'motion_map_frame_mismatch'
        if not _finite(now):
            return 'motion_time_invalid'
        age = float(now) - grid.stamp
        if age < -self.future_tolerance_s:
            return 'motion_map_in_future'
        if age > self.max_map_age_s:
            return 'motion_map_stale'
        try:
            x, y, yaw, pose_stamp = pose.x, pose.y, pose.yaw, pose.stamp_s
        except AttributeError:
            return 'motion_pose_invalid'
        if not all(_finite(v) for v in (x, y, yaw, pose_stamp)) or pose_stamp <= 0:
            return 'motion_pose_invalid'
        if now - pose_stamp < -self.future_tolerance_s:
            return 'motion_pose_in_future'
        if now - pose_stamp > self.max_pose_age_s:
            return 'motion_pose_stale'
        vx, vy, wz = (record.get(name) for name in ('vx_mps', 'vy_mps', 'wz_rps'))
        if not all(_finite(v) for v in (vx, vy, wz)):
            return 'motion_velocity_invalid'
        speed = math.hypot(vx, vy)
        steps_float = max(1., speed * self.horizon_s / self.max_step_m,
                          abs(wz) * self.horizon_s / self.max_step_rad,
                          self.horizon_s / self.max_step_s)
        if not math.isfinite(steps_float) or steps_float > 2000:
            return 'motion_prediction_too_long'
        steps = int(math.ceil(steps_float))
        # Half a spatial sampling interval covers the continuous center curve
        # between samples; half a cell diagonal covers every touched cell.
        extent = (self.radius_m + grid.resolution / math.sqrt(2.)
                  + speed * self.horizon_s / steps / 2.)
        for index in range(steps + 1):
            t = self.horizon_s * index / steps
            angle = yaw + wz * t
            if abs(wz) > 1.e-9:
                px = x + vx / wz * (math.sin(angle) - math.sin(yaw)) + vy / wz * (math.cos(angle) - math.cos(yaw))
                py = y - vx / wz * (math.cos(angle) - math.cos(yaw)) + vy / wz * (math.sin(angle) - math.sin(yaw))
            else:
                px = x + (vx * math.cos(yaw) - vy * math.sin(yaw)) * t
                py = y + (vx * math.sin(yaw) + vy * math.cos(yaw)) * t
            if not math.isfinite(px) or not math.isfinite(py):
                return 'motion_prediction_invalid'
            if extra_allowed is not None:
                try:
                    allowed = bool(extra_allowed(px, py))
                except (TypeError, ValueError, OverflowError):
                    allowed = False
                if not allowed:
                    return 'motion_outside_allowed_region'
            reason = self._footprint_reason(px, py, extent)
            if reason is not None:
                return ('motion_footprint_' if index == 0 else 'motion_arc_') + reason
        return None

    def _footprint_reason(self, x, y, extent):
        grid = self._map
        column = (x - grid.origin_x) / grid.resolution
        row = (y - grid.origin_y) / grid.resolution
        radius_cells = extent / grid.resolution
        if not all(math.isfinite(v) for v in (column, row, radius_cells)):
            return 'outside_map'
        # This also bounds work for a malformed but positive tiny resolution.
        # A disk larger than the whole map cannot fit anywhere in that map.
        if radius_cells > math.hypot(*grid.free.shape):
            return 'outside_map'
        # Fail before constructing an enormous index range for an outlying pose.
        if not (0 <= column < grid.free.shape[1] and 0 <= row < grid.free.shape[0]):
            return 'outside_map'
        left, right = math.floor(column - radius_cells), math.floor(column + radius_cells)
        bottom, top = math.floor(row - radius_cells), math.floor(row + radius_cells)
        for rr in range(bottom, top + 1):
            cy = grid.origin_y + (rr + .5) * grid.resolution
            for cc in range(left, right + 1):
                cx = grid.origin_x + (cc + .5) * grid.resolution
                if math.hypot(cx - x, cy - y) > extent:
                    continue
                if not (0 <= rr < grid.free.shape[0] and 0 <= cc < grid.free.shape[1]):
                    return 'outside_map'
                if not grid.free[rr, cc]:
                    return 'not_known_free'
        return None
