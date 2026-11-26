"""Small-scan availability gate, independent of planner and TF heartbeats.

Finite projected returns establish observation availability, not ICP quality or
proof that FAST-LIO performed a successful LiDAR correction. No poses, sensor
timestamps or maps are changed here. Only the published navigation advice is
withheld when its independent scan input is missing or unusable.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ScanValidityConfig:
    enabled: bool = True
    reception_timeout_s: float = .5
    max_age_s: float = .5
    future_tolerance_s: float = .05
    min_valid_beams: int = 8
    recovery_frames: int = 3
    base_frame: str = 'base_link'

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('scan guard enabled must be boolean')
        for name in ('reception_timeout_s', 'max_age_s', 'future_tolerance_s'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('scan guard ' + name + ' must be finite and positive')
        for name in ('min_valid_beams', 'recovery_frames'):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError('scan guard ' + name + ' must be a positive integer')
        if not self.base_frame or self.base_frame.startswith('/'):
            raise ValueError('scan guard base frame must not be empty or start with /')


class ScanValidityGate:
    def __init__(self, config=None):
        self.config = config or ScanValidityConfig()
        self._last_ros_now = None
        self._last_seen_stamp_ns = None
        self._good_stamp_s = None
        self._good_received_at = None
        self._good_frames = 0
        self._reason = 'waiting_for_scan_observations'
        self._last_message_received = None
        self._last_message_stamp_s = None
        self._last_valid_beams = None
        self._not_before_s = None

    def reset_session(self, not_before_s):
        if type(not_before_s) not in (int, float) or not math.isfinite(not_before_s) or not_before_s < 0:
            raise ValueError('scan session floor must be finite and nonnegative')
        self._not_before_s = not_before_s
        self._last_ros_now = self._last_seen_stamp_ns = None
        self._good_stamp_s = self._good_received_at = None
        self._last_message_received = self._last_message_stamp_s = self._last_valid_beams = None
        self._block('waiting_for_current_session_scan_observations')

    def _block(self, reason):
        self._good_frames = 0
        self._reason = reason
        return reason

    def _observe_clock(self, now):
        if not math.isfinite(now):
            self._block('scan_clock_invalid')
            return False
        if self._last_ros_now is not None and now < self._last_ros_now - .001:
            self._last_seen_stamp_ns = None
            self._good_stamp_s = None
            self._good_received_at = None
            self._block('scan_clock_changed_waiting_for_frames')
        self._last_ros_now = now
        return True

    def reason(self, now, monotonic_now):
        """Return None only while distinct usable frames remain current."""
        if not self.config.enabled:
            return None
        if not self._observe_clock(now) or not math.isfinite(monotonic_now):
            return self._block('scan_clock_invalid')
        if self._good_frames == 0:
            return self._reason
        if self._good_received_at is not None:
            gap = monotonic_now - self._good_received_at
            if gap < 0 or gap > self.config.reception_timeout_s:
                return self._block('scan_observation_reception_expired')
        if self._good_stamp_s is not None:
            age = now - self._good_stamp_s
            if age < -self.config.future_tolerance_s:
                return self._block('scan_observation_stamp_in_future')
            if age > self.config.max_age_s:
                return self._block('scan_observation_data_stale')
        if self._good_frames < self.config.recovery_frames:
            return self._reason
        return None

    def ingest(self, message, now, monotonic_now):
        self._last_message_received = monotonic_now if math.isfinite(monotonic_now) else None
        self._last_message_stamp_s = self._last_valid_beams = None
        if not self.config.enabled:
            return
        # A long gap must restart the consecutive-frame recovery even when the
        # first post-gap callback happens before the next output timer tick.
        self.reason(now, monotonic_now)
        if not math.isfinite(now) or not math.isfinite(monotonic_now):
            return
        try:
            stamp = message.header.stamp
            sec, nsec = int(stamp.sec), int(stamp.nanosec)
            if not 0 <= nsec < 1_000_000_000:
                raise ValueError('stamp nanoseconds out of range')
            stamp_ns = sec * 1_000_000_000 + nsec
            stamp_s = stamp_ns * 1.e-9
            self._last_message_stamp_s = stamp_s
            if self._not_before_s is not None and stamp_s < self._not_before_s:
                self._block('scan_observation_before_current_session')
                return
            if stamp_ns <= 0:
                self._block('scan_observation_stamp_invalid')
                return
            age = now - stamp_s
            if age < -self.config.future_tolerance_s:
                self._block('scan_observation_stamp_in_future')
                return
            if age > self.config.max_age_s:
                self._block('scan_observation_data_stale')
                return
            if message.header.frame_id.lstrip('/') != self.config.base_frame:
                self._block('scan_observation_frame_mismatch')
                return
            minimum, maximum = float(message.range_min), float(message.range_max)
            increment, angle_min = float(message.angle_increment), float(message.angle_min)
            if (not all(math.isfinite(v) for v in (minimum, maximum, increment, angle_min))
                    or minimum < 0 or maximum <= minimum or increment == 0):
                self._block('scan_observation_metadata_invalid')
                return
            valid = 0
            for raw in message.ranges:
                value = float(raw)
                if math.isfinite(value) and value > 0 and minimum <= value <= maximum:
                    valid += 1
            self._last_valid_beams = valid
            if valid < self.config.min_valid_beams:
                self._block('scan_observation_insufficient_returns')
                return
            if self._last_seen_stamp_ns is not None:
                if stamp_ns < self._last_seen_stamp_ns:
                    self._block('scan_observation_stamp_regressed')
                    return
                if stamp_ns == self._last_seen_stamp_ns:
                    # Inspect content first: a bad duplicate blocks promptly.
                    # A usable replay is not another sample and must not
                    # refresh reception age or the recovery count.
                    return
            self._last_seen_stamp_ns = stamp_ns
        except (AttributeError, TypeError, ValueError, OverflowError):
            self._block('scan_observation_invalid')
            return
        self._good_stamp_s = stamp_s
        self._good_received_at = monotonic_now
        self._good_frames = min(self.config.recovery_frames, self._good_frames + 1)
        self._reason = 'scan_observation_recovering'

    def snapshot(self, now, monotonic_now):
        def age(current, stamp):
            return current - stamp if stamp is not None and math.isfinite(current) else None
        reason = self.reason(now, monotonic_now)
        return dict(enabled=self.config.enabled, ready=reason is None, reason=reason,
                    good_frames=self._good_frames, valid_beams=self._last_valid_beams,
                    session_not_before_s=self._not_before_s,
                    source_stamp_s=self._last_message_stamp_s,
                    good_source_stamp_s=self._good_stamp_s,
                    message_receipt_age_s=age(monotonic_now, self._last_message_received),
                    good_receipt_age_s=age(monotonic_now, self._good_received_at),
                    source_age_s=age(now, self._last_message_stamp_s),
                    good_source_age_s=age(now, self._good_stamp_s))

    def apply(self, record, now, monotonic_now):
        reason = self.reason(now, monotonic_now)
        if reason is None:
            return record
        result = dict(record)
        # An existing plan/pose/frame failure remains the primary diagnostic.
        if result.get('valid') is True:
            result['reason'] = reason
        result.update(valid=False, speed_mps=0., vx_mps=0., vy_mps=0., wz_rps=0.)
        for field in ('relative_direction_rad', 'relative_direction_deg', 'target_distance_m',
                      'target_body_x_m', 'target_body_y_m', 'goal_xy'):
            result[field] = None
        return result
