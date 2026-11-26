"""Require current, explicitly corrected FAST-LIO frames before giving advice.

This consumes the estimator's small quality report, not a point cloud. It does
not alter poses or timestamps, certify geometry, or pair independently arriving
TF and quality messages. The estimator owns correspondence/quality thresholds.
"""
from dataclasses import dataclass
import json
import math
from .session_epoch import LocalizationSessionTracker


@dataclass(frozen=True)
class LioQualityConfig:
    required: bool = True
    reception_timeout_s: float = .5
    max_age_s: float = .5
    future_tolerance_s: float = .05
    recovery_frames: int = 3
    global_frame: str = 'camera_init'
    body_frame: str = 'body'

    def __post_init__(self):
        if type(self.required) is not bool:
            raise ValueError('LiO quality required must be boolean')
        for field in ('reception_timeout_s', 'max_age_s', 'future_tolerance_s'):
            value = getattr(self, field)
            if not math.isfinite(value) or value <= 0:
                raise ValueError('LiO quality ' + field + ' must be finite and positive')
        if type(self.recovery_frames) is not int or self.recovery_frames < 1:
            raise ValueError('LiO quality recovery_frames must be a positive integer')
        for frame in (self.global_frame, self.body_frame):
            if not isinstance(frame, str) or not frame or frame.startswith('/'):
                raise ValueError('LiO quality frame must not be empty or start with /')


def _number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


class LioQualityGate:
    def __init__(self, config=None):
        self.config = config or LioQualityConfig()
        self._last_ros_now = None
        self._last_sequence = None
        self._last_source = None
        self._good_source = None
        self._good_received = None
        self._good_frames = 0
        self._restart_required = False
        self._restart_reason = 'localization_restart_detected_restart_navigation_required'
        self._reason = 'waiting_for_quality'
        self.sessions = LocalizationSessionTracker()
        self._last_message_received = None
        self._last_message_source = None
        self._last_message_published = None
        self._good_published = None
        self._replayed_reports = 0
        self._last_message_sequence = None
        self._metrics = {}

    @property
    def current_session(self):
        return self.sessions.current_session

    @property
    def pending_session(self):
        return self.sessions.pending_session

    @property
    def localization_session_id(self):
        return self.current_session[0] if self.current_session else None

    @property
    def session_started_s(self):
        return self.current_session[1] if self.current_session else None

    def acknowledge_session(self, session_id, started_s, navigation_id):
        changed = self.pending_session is not None
        # A numerical/time regression in the same estimator process cannot be
        # cured by resetting only navigation. FAST-LIO must start a new epoch.
        if self._restart_required and not changed:
            return False
        if not self.sessions.acknowledge(session_id, started_s, navigation_id):
            return False
        if changed:
            self._restart_required = False
            self._restart_reason = 'localization_restart_detected_restart_navigation_required'
            self._last_ros_now = self._last_sequence = self._last_source = None
            self._good_source = self._good_received = self._good_published = None
            self._block('recovering_corrected_frames')
        return True

    def _block(self, reason):
        self._good_frames = 0
        self._reason = reason
        return reason

    def reason(self, now, monotonic_now):
        if not self.config.required:
            return None
        if self.sessions.reason is not None:
            return self.sessions.reason
        if self._restart_required:
            return self._restart_reason
        if not _number(now) or not _number(monotonic_now):
            return self._block('clock_invalid')
        if self._last_ros_now is not None and now < self._last_ros_now - .001:
            self._restart_required = True
            return self._block('localization_restart_detected_restart_navigation_required')
        self._last_ros_now = now
        # A current explicit rejection is more informative than the age of an
        # earlier good frame. All independent ages remain visible in snapshot.
        if self._good_frames == 0:
            return self._reason
        if self._good_received is not None:
            gap = monotonic_now - self._good_received
            if gap < 0 or gap > self.config.reception_timeout_s:
                return self._block('reception_expired')
        if self._good_source is not None:
            age = now - self._good_source
            if age < -self.config.future_tolerance_s:
                return self._block('source_stamp_in_future')
            if age > self.config.max_age_s:
                return self._block('source_data_stale')
        return None if self._good_frames >= self.config.recovery_frames else self._reason

    def ingest_json(self, raw, now, monotonic_now):
        self._last_message_received = monotonic_now if _number(monotonic_now) else None
        self._last_message_source = self._last_message_published = None
        self._last_message_sequence = None
        self._metrics = {}
        if not self.config.required:
            return
        # Expire a gap before accepting the first post-gap frame, even when
        # this callback arrives before the output timer.
        self.reason(now, monotonic_now)
        if not _number(now) or not _number(monotonic_now):
            return
        try:
            value = json.loads(raw)
            required = ('schema', 'sequence', 'stamp_s', 'source_stamp_s', 'valid',
                        'corrected', 'reason', 'global_frame', 'body_frame',
                        'effective_points', 'downsampled_points', 'match_ratio',
                        'mean_residual_m', 'pose_information_ratio',
                        'localization_session_id', 'session_started_s')
            if not isinstance(value, dict) or any(key not in value for key in required):
                raise ValueError('missing quality fields')
            if value['schema'] != 'fastlio-quality-v1':
                raise ValueError('unknown schema')
            sequence, source, published = value['sequence'], value['source_stamp_s'], value['stamp_s']
            if type(sequence) is not int or sequence < 0:
                raise ValueError('invalid sequence')
            if type(value['valid']) is not bool or type(value['corrected']) is not bool:
                raise ValueError('invalid boolean')
            corrected = value['valid'] and value['corrected']
            if (source is not None and (not _number(source) or source < 0)
                    or not _number(published) or published <= 0):
                raise ValueError('invalid timestamp')
            if value['valid'] and (source is None or source == 0):
                raise ValueError('corrected frame needs a source timestamp')
            self._last_message_source, self._last_message_published = source, published
            self._last_message_sequence = sequence
            self._metrics = {key: value.get(key) if _number(value.get(key)) else None for key in (
                'effective_points', 'downsampled_points', 'match_ratio', 'mean_residual_m',
                'pose_information_ratio', 'lidar_callback_age_s', 'imu_callback_age_s',
                'frame_age_s', 'processing_s', 'current_frame_before_quality_s',
                'matched_lidar_queue_wait_s', 'previous_timer_total_s',
                'previous_frame_total_s', 'previous_frame_source_stamp_s',
                'previous_map_publish_total_s', 'previous_map_publish_source_stamp_s',
                'lidar_queue_depth', 'imu_queue_depth')}
            session_reason = self.sessions.observe(value['localization_session_id'], value['session_started_s'])
            if value['session_started_s'] > published + self.config.future_tolerance_s:
                raise ValueError('session starts after publication')
            if session_reason == 'retired_session_ignored':
                return  # A known old process can neither renew nor revoke the current lease.
            if session_reason is not None:
                self._block(session_reason)
                return
            if self._restart_required:
                return
            if (not isinstance(value['reason'], str) or not value['reason'].isascii()
                    or len(value['reason']) > 256):
                raise ValueError('invalid reason')
            if (value['global_frame'] != self.config.global_frame
                    or value['body_frame'] != self.config.body_frame):
                self._block('frame_mismatch')
                return
            if type(value.get('restart_required', False)) is not bool:
                raise ValueError('invalid restart flag')
            if value.get('restart_required', False):
                self._restart_required = True
                self._restart_reason = value['reason'] or self._restart_reason
                self._block(self._restart_reason)
                return
            if self._last_sequence is not None and sequence < self._last_sequence:
                self._replayed_reports += 1
                return  # Explicit session identity makes this an ordered replay, not a restart.
            if (source is not None and self._last_source is not None and source < self._last_source
                    and (self._last_sequence is None or sequence > self._last_sequence)):
                # An estimator/time epoch change invalidates the navigation
                # map too. Do not recover into that old map automatically.
                self._restart_required = True
                self._block('localization_restart_detected_restart_navigation_required')
                return
            ages = [now - published] + ([now - source] if source is not None and source > 0 else [])
            if min(ages) < -self.config.future_tolerance_s:
                self._block('source_or_publication_stamp_in_future')
                return
            if max(ages) > self.config.max_age_s:
                self._block('source_or_publication_data_stale')
                return
            for key in ('effective_points', 'downsampled_points'):
                if value[key] is None and not corrected:
                    continue
                if type(value[key]) is not int or value[key] < 0:
                    raise ValueError('invalid point count')
            for key in ('match_ratio', 'mean_residual_m', 'pose_information_ratio'):
                metric = value[key]
                if metric is not None and (not _number(metric) or metric < 0):
                    raise ValueError('invalid quality metric')
            if value['match_ratio'] is not None and value['match_ratio'] > 1:
                raise ValueError('invalid match ratio')
            # Check failures before duplicate detection: a repeated failed
            # report must not leave a previously accepted frame usable.
            if not value['valid'] or not value['corrected']:
                self._remember_failed_frame(sequence, source)
                self._block(value['reason'] or 'lidar_correction_unavailable')
                return
            if (value['effective_points'] == 0 or value['downsampled_points'] == 0
                    or value['effective_points'] > value['downsampled_points']
                    or value['match_ratio'] is None or value['match_ratio'] <= 0
                    or value['mean_residual_m'] is None):
                self._remember_failed_frame(sequence, source)
                self._block('no_valid_lidar_matches')
                return
            information = value['pose_information_ratio']
            if information is None or not 0 < information <= 1:
                self._remember_failed_frame(sequence, source)
                self._block('pose_information_unavailable')
                return
        except (ValueError, TypeError, OverflowError):
            self._block('malformed_quality')
            return
        if self._last_sequence is not None:
            if sequence == self._last_sequence or source == self._last_source:
                return  # Replays do not refresh age or recovery count.
        self._last_sequence, self._last_source = sequence, source
        self._good_source, self._good_received = source, monotonic_now
        self._good_published = published
        self._good_frames = min(self.config.recovery_frames, self._good_frames + 1)
        self._reason = 'recovering_corrected_frames'

    def snapshot(self, now, monotonic_now):
        def age(current, stamp):
            return current - stamp if _number(current) and _number(stamp) else None
        reason = self.reason(now, monotonic_now)
        return dict(required=self.config.required, ready=reason is None, reason=reason,
                    localization_session_id=self.localization_session_id,
                    session_started_s=self.session_started_s,
                    pending_session=list(self.pending_session) if self.pending_session else None,
                    navigation_session_id=self.sessions.navigation_session_id,
                    last_sequence=self._last_sequence, good_frames=self._good_frames,
                    last_message_sequence=self._last_message_sequence,
                    source_stamp_s=self._last_message_source,
                    publication_stamp_s=self._last_message_published,
                    good_source_stamp_s=self._good_source, metrics=dict(self._metrics),
                    retired_packet_count=self.sessions.retired_packet_count,
                    replayed_report_count=self._replayed_reports,
                    message_receipt_age_s=age(monotonic_now, self._last_message_received),
                    good_receipt_age_s=age(monotonic_now, self._good_received),
                    source_age_s=age(now, self._last_message_source),
                    publication_age_s=age(now, self._last_message_published),
                    good_source_age_s=age(now, self._good_source))

    def _remember_failed_frame(self, sequence, source):
        # A failed source frame cannot later be replayed as a new recovery
        # sample. Recording its identity never refreshes the last good time.
        if source is None:
            # Initialization/input faults may precede the first synchronized
            # frame. Keep sequence ordering without inventing a source frame.
            self._last_sequence = sequence
        elif self._last_source is None or source >= self._last_source:
            self._last_sequence, self._last_source = sequence, source

    def apply(self, record, now, monotonic_now):
        reason = self.reason(now, monotonic_now)
        if reason is None:
            return record
        result = dict(record)
        if result.get('valid') is True:
            result['reason'] = 'localization_quality: ' + reason
        result.update(valid=False, speed_mps=0., vx_mps=0., vy_mps=0., wz_rps=0.)
        for field in ('relative_direction_rad', 'relative_direction_deg', 'target_distance_m',
                      'target_body_x_m', 'target_body_y_m', 'goal_xy'):
            result[field] = None
        return result
