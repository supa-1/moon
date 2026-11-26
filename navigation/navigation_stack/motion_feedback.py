"""Bounded SDK feedback and execution evidence; no ROS imports or connections.

The caller supplies the existing SDK session. Device timestamps are uint32 ms,
not wall time. Freshness requires observed timestamp progress, not repeated reads
of cached values. SDK call completion is never described as a hardware ACK.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import queue
import threading
import time


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def vector(value, length):
    try:
        result = list(value)
    except (TypeError, ValueError):
        return None
    if len(result) != length or not all(finite(v) for v in result):
        return None
    return [float(v) for v in result]


def pose_from_odom(value):
    if not isinstance(value, dict):
        return None
    position = vector(value.get('position'), 3)
    orientation = vector(value.get('orientation'), 4)
    if position is None or orientation is None:
        return None
    norm = math.hypot(*orientation)
    if not math.isfinite(norm) or norm < 1e-9:
        return None
    x, y, z, w = [v/norm for v in orientation]
    return dict(position=position, orientation_xyzw=[x, y, z, w],
                yaw_rad=math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)),
                velocity_body_mps=vector(value.get('velocity_body'), 3),
                angular_velocity_rps=vector(value.get('angular_velocity'), 3))


class TimestampProgress:
    def __init__(self):
        self.value = self.last_progress = None
        self.advanced = False
        self.regressions = 0

    def update(self, value, now):
        if not finite(value) or int(value) != value or not 0 <= value <= 0xffffffff:
            return False
        value = int(value)
        if self.value is None:
            self.value = value
            return True
        delta = (value-self.value) & 0xffffffff
        if delta == 0:
            return True
        self.value = value
        if delta >= 0x80000000:
            self.advanced = False
            self.last_progress = None
            self.regressions += 1
            return False
        self.advanced = True
        self.last_progress = now
        return True

    def age(self, now):
        return None if self.last_progress is None else max(0., now-self.last_progress)

    def fresh(self, now, timeout):
        return self.advanced and 0 <= now-self.last_progress <= timeout


class ExternalPoseProgress:
    """Validate relayed, quality-matched base pose without calling ROS or SDK.

    Source choice is explicit. Never replace a failing SDK stream automatically.
    Source/session progress and both source and local receipt leases are required.
    """
    def __init__(self):
        self.session = None
        self.discontinuity = False
        self.reset_progress()

    def reset_progress(self):
        self.pose = None
        self.source_stamp = self.sequence = self.receipt = None
        self.source_age_at_receipt = None
        self.advanced = False
        self.error = 'waiting_for_fastlio_feedback'
        self.last_input = None
        self.last_rejection = None

    def ingest(self, packet, wall, now):
        if self.discontinuity:
            return
        self.last_input = dict(received_wall_s=wall, received_monotonic_s=now)
        if isinstance(packet, dict):
            for key in ('sequence', 'source_stamp_s', 'stamp_s'):
                value = packet.get(key)
                self.last_input[key] = value if finite(value) else None
            for key, age_key in (('source_stamp_s', 'source_age_at_validation_s'),
                                 ('stamp_s', 'publication_age_at_validation_s')):
                value = self.last_input[key]
                self.last_input[age_key] = (
                    wall-value if value is not None and finite(wall) else None)
        try:
            if not isinstance(packet, dict) or packet.get('schema') != 'fastlio-motion-pose-v1':
                raise ValueError('missing_fastlio_feedback')
            if type(packet.get('publisher_count')) is not int or packet['publisher_count'] != 1:
                raise ValueError('fastlio_feedback_publisher_count_not_one')
            if packet.get('global_frame') != 'camera_init' or packet.get('body_frame') != 'base_link':
                raise ValueError('fastlio_feedback_frame_mismatch')
            if packet.get('valid') is not True:
                raise ValueError('fastlio_feedback: ' + str(packet.get('reason', 'invalid'))[:160])
            session = packet.get('localization_session_id')
            seq, stamp, publication = (packet.get(k) for k in ('sequence', 'source_stamp_s', 'stamp_s'))
            if not isinstance(session, str) or not session or len(session) > 256:
                raise ValueError('fastlio_feedback_session_missing')
            if type(seq) is not int or seq < 0 or not all(finite(v) for v in (wall, now, stamp, publication)):
                raise ValueError('fastlio_feedback_stamp_invalid')
            if stamp <= 0 or publication <= 0 or publication < stamp - .05:
                raise ValueError('fastlio_feedback_stamp_invalid')
            pose = pose_from_odom(packet.get('pose'))
            if pose is None:
                raise ValueError('fastlio_feedback_pose_invalid')
            if self.session is not None and session != self.session:
                self.discontinuity = True
                raise ValueError('fastlio_feedback_session_changed_restart_motion_required')
            if self.source_stamp is not None:
                if stamp < self.source_stamp or seq < self.sequence:
                    self.discontinuity = True
                    raise ValueError('fastlio_feedback_stamp_or_sequence_regressed')
            # A timing hold must not hide a session, geometry or clock defect.
            if any(wall-v < -.05 for v in (stamp, publication)):
                raise ValueError('fastlio_feedback_future')
            if any(wall-v > .4 for v in (stamp, publication)):
                raise ValueError('fastlio_feedback_stale')
            if self.source_stamp is not None:
                if stamp == self.source_stamp or seq == self.sequence:
                    return  # Repeated packets cannot renew the receipt/progress lease.
                self.advanced = True
            self.session, self.source_stamp, self.sequence = session, stamp, seq
            self.pose, self.receipt = pose, now
            self.source_age_at_receipt = wall-stamp
            self.error = ''
        except (ValueError, TypeError, KeyError) as exc:
            self.error = str(exc)
            self.last_rejection = dict(self.last_input, reason=self.error)

    def readiness_reason(self, now):
        if not finite(now):
            return 'fastlio_feedback_monotonic_clock_invalid'
        if self.receipt is not None and now < self.receipt:
            return 'fastlio_feedback_monotonic_clock_regressed'
        if self.error:
            return self.error
        if not self.advanced:
            return 'fastlio_feedback_waiting_for_timestamp_progress'
        if self.receipt is None or not 0 <= now-self.receipt <= .4:
            return 'fastlio_feedback_reception_expired'
        if self.source_age_at_receipt + now-self.receipt > .4:
            return 'fastlio_feedback_source_expired'
        return ''

    def snapshot(self, now):
        age = None if self.receipt is None else now-self.receipt
        return dict(ready=not self.readiness_reason(now), reason=self.readiness_reason(now),
                    localization_session_id=self.session, sequence=self.sequence,
                    source_stamp_s=self.source_stamp, receipt_age_s=age,
                    source_age_s=None if age is None else self.source_age_at_receipt+age,
                    advanced=self.advanced, discontinuity=self.discontinuity,
                    last_input=self.last_input, last_rejection=self.last_rejection,
                    evidence='quality_corrected_fastlio_base_link_tf_not_joint_encoder_ack')


class FeedbackMonitor:
    """Bounded zero-only timing holds; hard faults still require a new run."""
    REQUIRED = ('getCurrentMotionState', 'getMotionStateTimestamp',
                'getOdometryTimestamp', 'getLegOdom')
    TIMING_HOLD_S = 2.0
    RECOVERY_FRAMES = 3
    RECOVERY_STABLE_S = .2
    MOTION_STATE_BAD_READ_LIMIT = 3
    MOTION_STATE_BAD_READ_LEASE_S = .3
    MOTION_TIMESTAMP_BAD_READ_LIMIT = 3
    MOTION_TIMESTAMP_BAD_READ_LEASE_S = .3
    CONTROL_MODE_POLL_S = 1.0
    TEMPERATURE_POLL_S = 5.0
    TRANSIENT_POSE_REASONS = frozenset((
        'fastlio_feedback_stale', 'fastlio_feedback_source_expired',
        'fastlio_feedback_reception_expired',
        'fastlio_feedback: exact_source_transform_unavailable',
        'fastlio_feedback: stale_quality_source_stamp_s',
        'fastlio_feedback: stale_quality_stamp_s',
        'fastlio_feedback: stale_quality_reception'))

    def __init__(self, robot, odometry_source='sdk'):
        if odometry_source not in ('sdk', 'fastlio'):
            raise ValueError('unsupported feedback odometry source')
        self.robot = robot
        self.odometry_source = odometry_source
        required = self.REQUIRED if odometry_source == 'sdk' else self.REQUIRED[:2]
        self.missing_required = [name for name in required if not callable(getattr(robot, name, None))]
        # Some installed Python bindings omit isConnected although connect()
        # and timestamped UDP state getters work. Do not invent a TCP result.
        absent = object()
        connection_query_error = None
        try:
            connection_query = getattr(robot, 'isConnected', absent)
        except Exception as exc:
            connection_query = absent
            connection_query_error = type(exc).__name__ + ': ' + str(exc)[:160]
        self.connection_query_present = connection_query is not absent or connection_query_error is not None
        if callable(connection_query):
            self.connection_query_mode = 'callable'
        elif isinstance(connection_query, bool):
            self.connection_query_mode = 'bool_property'
        elif connection_query is absent and connection_query_error is None:
            self.connection_query_mode = 'missing'
        else:
            self.connection_query_mode = 'invalid'
        self.connection_query_available = self.connection_query_mode in ('callable', 'bool_property')
        self.connection_query_invalid = self.connection_query_mode == 'invalid'
        self.sdk_connection_reported = None
        self.motion_clock, self.odom_clock = TimestampProgress(), TimestampProgress()
        self.battery_clock = TimestampProgress()
        self.control_mode = None
        self.last_poll = self.last_control_mode_poll = self.last_temperature_poll = None
        self.connected = self.motion_state = self.odom = None
        self.motion_state_sample_valid = False
        self.last_valid_motion_state = None
        self.motion_state_bad_reads = 0
        self.motion_state_bad_since = None
        self.motion_timestamp_bad_reads = 0
        self.motion_timestamp_bad_since = None
        self.motion_stamp_valid = self.odom_stamp_valid = False
        self.errors = {}
        if connection_query_error is not None:
            self.errors['isConnected'] = connection_query_error
        self.temperatures = dict(motor_c=None, driver_c=None, battery_timestamp_ms=None,
                                 sampled_wall_s=None, reason='not_observed')
        self.activated_at = None
        self.ever_ready = False
        self.fault = None
        self.fault_evidence = None
        self.hold = None
        self.holds_started = self.holds_recovered = 0
        self.last_hold = None
        self.windows = {}
        self.progress_diagnostics = {}
        self.last_command_at = None
        self.external_pose = ExternalPoseProgress()
        self.sdk_odom = None
        self.raw_odom_timestamp = None
        self.odom_return_type = None

    def read(self, name):
        try:
            method = getattr(self.robot, name, None)
            if not callable(method):
                self.errors[name] = 'getter_unavailable'
                return None
            value = method()
            self.errors.pop(name, None)
            return value
        except Exception as exc:
            self.errors[name] = type(exc).__name__ + ': ' + str(exc)[:160]
            return None

    def activate(self, now):
        if self.activated_at is not None:
            raise RuntimeError('feedback activation may occur only once per process')
        self.activated_at = now
        # Require new observed progress after the posture/velocity enable sequence.
        self.motion_clock, self.odom_clock = TimestampProgress(), TimestampProgress()
        self.motion_stamp_valid = self.odom_stamp_valid = False
        self.motion_state_bad_reads = 0
        self.motion_state_bad_since = None
        self.motion_timestamp_bad_reads = 0
        self.motion_timestamp_bad_since = None
        self.last_poll = None
        self.external_pose.reset_progress()

    def trip(self, reason):
        if self.fault is None:
            self.fault = str(reason)
            self.fault_evidence = dict(
                motion_state=self.motion_state, motion_timestamp_ms=self.motion_clock.value,
                fastlio_last_input=self.external_pose.last_input,
                fastlio_last_rejection=self.external_pose.last_rejection,
                timing_hold=dict(self.hold) if self.hold is not None else None)
        self.windows.clear()

    def _timing_reason(self, reason):
        return self.odometry_source == 'fastlio' and reason in self.TRANSIENT_POSE_REASONS

    def _start_hold(self, reason, now):
        self.holds_started += 1
        self.hold = dict(started_monotonic_s=now, deadline_monotonic_s=now+self.TIMING_HOLD_S,
                         first_reason=reason, latest_reason=reason, recovery_frames=0,
                         recovery_started_monotonic_s=None,
                         last_sequence=self.external_pose.sequence,
                         last_source_stamp_s=self.external_pose.source_stamp)
        self.windows.clear()
        self.progress_diagnostics.clear()
        self.last_command_at = None

    def _advance_hold(self, reason, now):
        hold = self.hold
        if reason and not self._timing_reason(reason):
            self.trip(reason)
        elif now >= hold['deadline_monotonic_s']:
            # A late fresh packet cannot undo expiration or renew this deadline.
            self.trip('fastlio_feedback_hold_timeout')
        elif reason:
            hold.update(latest_reason=reason, recovery_frames=0,
                        recovery_started_monotonic_s=None,
                        last_sequence=self.external_pose.sequence,
                        last_source_stamp_s=self.external_pose.source_stamp)
        else:
            seq, stamp = self.external_pose.sequence, self.external_pose.source_stamp
            if (seq != hold['last_sequence'] and stamp != hold['last_source_stamp_s']):
                if hold['recovery_started_monotonic_s'] is None:
                    hold['recovery_started_monotonic_s'] = now
                hold.update(last_sequence=seq, last_source_stamp_s=stamp,
                            recovery_frames=hold['recovery_frames']+1, latest_reason='recovering_fresh_frames')
                # Check only on an advancing frame, not repeated cached samples.
                if (hold['recovery_frames'] >= self.RECOVERY_FRAMES and
                        now-hold['recovery_started_monotonic_s'] >= self.RECOVERY_STABLE_S-1e-9):
                    self.holds_recovered += 1
                    self.last_hold = dict(hold, recovered_monotonic_s=now)
                    self.hold = None

    def poll(self, now):
        if self.last_poll is not None:
            if now < self.last_poll:
                self.trip('monotonic_clock_regressed')
            elif now-self.last_poll < .1-1e-9:
                return
        self.last_poll = now
        if self.connection_query_mode == 'callable':
            connection = self.read('isConnected')
            self.sdk_connection_reported = connection if isinstance(connection, bool) else None
        elif self.connection_query_mode == 'bool_property':
            try:
                connection = getattr(self.robot, 'isConnected')
                if not isinstance(connection, bool):
                    self.errors['isConnected'] = 'bool_property_became_nonbool'
                    connection = None
                else:
                    self.errors.pop('isConnected', None)
            except Exception as exc:
                self.errors['isConnected'] = type(exc).__name__ + ': ' + str(exc)[:160]
                connection = None
            self.sdk_connection_reported = connection if isinstance(connection, bool) else None
        state = self.read('getCurrentMotionState')
        state_valid = finite(state) and int(state) == state and 0 <= state <= 255
        self.motion_state_sample_valid = bool(state_valid)
        if state_valid:
            self.motion_state = int(state)
            self.last_valid_motion_state = self.motion_state
            self.motion_state_bad_reads = 0
            self.motion_state_bad_since = None
        else:
            # A single malformed/cached-getter exception stops this cycle, but
            # does not permanently release control. Repeated failures do.
            self.motion_state = None
            self.motion_state_bad_reads += 1
            if self.motion_state_bad_since is None:
                self.motion_state_bad_since = now
        self.motion_stamp_valid = self.motion_clock.update(self.read('getMotionStateTimestamp'), now)
        if self.motion_stamp_valid:
            self.motion_timestamp_bad_reads = 0
            self.motion_timestamp_bad_since = None
        else:
            self.motion_timestamp_bad_reads += 1
            if self.motion_timestamp_bad_since is None:
                self.motion_timestamp_bad_since = now
        if self.odometry_source == 'sdk':
            raw_stamp = self.read('getOdometryTimestamp')
            self.raw_odom_timestamp = {'type': type(raw_stamp).__name__,
                                       'repr': repr(raw_stamp)[:160]}
            self.odom_stamp_valid = self.odom_clock.update(raw_stamp, now)
            raw_odom = self.read('getLegOdom')
            self.odom_return_type = type(raw_odom).__name__
            self.sdk_odom = pose_from_odom(raw_odom)
        else:
            # FAST-LIO is the explicitly selected pose source. Avoid optional
            # SDK odometry getters which add blocking/failure paths but cannot
            # contribute to readiness in this mode.
            self.raw_odom_timestamp = {'type': None, 'repr': 'not_polled_fastlio_mode'}
            self.odom_return_type = 'not_polled_fastlio_mode'
            self.odom_stamp_valid = False
            self.sdk_odom = None
        self.odom = (self.sdk_odom if self.odometry_source == 'sdk' else self.external_pose.pose)
        self.connected = self.connection_state(now)
        # Optional diagnostics are sampled only before activation. Once command
        # execution is possible, no diagnostic getter may block the stop/send
        # path; the snapshot labels the retained values stale by policy.
        if self.activated_at is None:
            if (self.last_control_mode_poll is None or
                    now-self.last_control_mode_poll >= self.CONTROL_MODE_POLL_S):
                self.last_control_mode_poll = now
                self.control_mode = self.read('getControlMode')
                if not isinstance(self.control_mode, (int, str)) or isinstance(self.control_mode, bool):
                    self.control_mode = None
            if (self.last_temperature_poll is None or
                    now-self.last_temperature_poll >= self.TEMPERATURE_POLL_S):
                self.last_temperature_poll = now
                stamp = self.read('getBatteryTimestamp')
                self.battery_clock.update(stamp, now)
                self.temperatures = dict(
                    motor_c=vector(self.read('getMotorTemperature'), 12),
                    driver_c=vector(self.read('getDriverTemperature'), 12),
                    battery_timestamp_ms=int(stamp) if finite(stamp) and int(stamp) == stamp else None,
                    sampled_wall_s=time.time(), sampled_monotonic_s=now,
                    timestamp_basis='battery_group_timestamp_proxy_not_individual_temperature_acquisition',
                    reason='diagnostic_only_no_vendor_alarm_or_threshold_evaluated')
        self.check(now)

    def connection_state(self, now):
        if self.connection_query_invalid:
            return None
        if self.connection_query_available:
            return self.sdk_connection_reported
        # This means live telemetry has been observed, not that TCP command
        # delivery is acknowledged. Both clocks must advance after activation.
        odom_ready = (self.odom_stamp_valid and not self.odom_clock.regressions
                      and self.sdk_odom is not None and self.odom_clock.fresh(now, .4))
        # In explicit FAST-LIO mode only live BPX state is connection evidence;
        # localization readiness is checked independently, not called a TCP ACK.
        if (self.motion_stamp_valid and not self.motion_clock.regressions
                and self.motion_state is not None and self.motion_clock.fresh(now, .6)
                and (self.odometry_source == 'fastlio' or odom_ready)):
            return True
        return None

    def readiness_reason(self, now):
        if self.missing_required:
            return 'required_sdk_getter_missing: ' + ','.join(self.missing_required)
        if self.connection_query_invalid:
            return 'sdk_connection_query_invalid'
        if self.connection_query_available and self.sdk_connection_reported is not True:
            return 'sdk_disconnected_or_connection_unavailable'
        if not self.motion_state_sample_valid:
            return 'motion_state_read_invalid_or_unavailable'
        if self.motion_state != 6:
            return 'live_motion_state_not_6: ' + str(self.motion_state)
        if self.motion_clock.regressions or (self.odometry_source == 'sdk' and self.odom_clock.regressions):
            return 'sdk_device_timestamp_regressed'
        if not self.motion_stamp_valid:
            return 'motion_state_timestamp_unavailable'
        if self.odometry_source == 'sdk' and not self.odom_stamp_valid:
            return 'odometry_timestamp_unavailable'
        if not self.motion_clock.fresh(now, .6):
            return 'motion_state_timestamp_not_advancing_or_stale'
        if self.odometry_source == 'fastlio':
            return self.external_pose.readiness_reason(now)
        if not self.odom_clock.fresh(now, .4):
            return 'odometry_timestamp_not_advancing_or_stale'
        if self.odom is None:
            return 'sdk_odometry_pose_invalid_or_unavailable'
        return ''

    def check(self, now):
        reason = self.readiness_reason(now)
        if self.activated_at is not None and not self.fault:
            bad_read_elapsed = (None if self.motion_state_bad_since is None else
                                max(0., now-self.motion_state_bad_since))
            bad_timestamp_elapsed = (None if self.motion_timestamp_bad_since is None else
                                     max(0., now-self.motion_timestamp_bad_since))
            transient_bad_state_read = (
                not self.motion_state_sample_valid and not self.missing_required and
                self.motion_state_bad_reads < self.MOTION_STATE_BAD_READ_LIMIT and
                bad_read_elapsed is not None and
                bad_read_elapsed < self.MOTION_STATE_BAD_READ_LEASE_S)
            transient_bad_timestamp_read = (
                not self.motion_stamp_valid and not self.missing_required and
                not self.motion_clock.regressions and
                self.motion_timestamp_bad_reads < self.MOTION_TIMESTAMP_BAD_READ_LIMIT and
                bad_timestamp_elapsed is not None and
                bad_timestamp_elapsed < self.MOTION_TIMESTAMP_BAD_READ_LEASE_S)
            hard_fault = None
            if self.missing_required:
                hard_fault = reason
            elif self.connection_query_invalid:
                hard_fault = reason
            elif self.motion_state_sample_valid and self.motion_state != 6:
                # A real state transition out of walking is never treated as a
                # flaky getter read, including explicit state 0 or 3.
                hard_fault = reason
            elif (not self.motion_state_sample_valid and
                  (self.motion_state_bad_reads >= self.MOTION_STATE_BAD_READ_LIMIT or
                   (bad_read_elapsed is not None and
                    bad_read_elapsed >= self.MOTION_STATE_BAD_READ_LEASE_S))):
                hard_fault = 'motion_state_feedback_bad_read_limit'
            elif (not self.motion_stamp_valid and
                  (self.motion_timestamp_bad_reads >= self.MOTION_TIMESTAMP_BAD_READ_LIMIT or
                   (bad_timestamp_elapsed is not None and
                    bad_timestamp_elapsed >= self.MOTION_TIMESTAMP_BAD_READ_LEASE_S))):
                hard_fault = 'motion_state_timestamp_bad_read_limit'
            elif self.connection_query_available and self.sdk_connection_reported is not True:
                hard_fault = reason
            elif self.motion_clock.regressions or (
                    self.odometry_source == 'sdk' and self.odom_clock.regressions):
                hard_fault = reason
            elif self.odometry_source == 'fastlio' and self.external_pose.discontinuity:
                hard_fault = reason
            if hard_fault:
                self.trip(hard_fault)
            elif transient_bad_state_read or transient_bad_timestamp_read:
                # Keep an existing FAST-LIO timing hold intact. This sample is
                # still not ready and therefore commands zero, but a single
                # flaky SDK state read must not turn that hold into a hard fault.
                pass
            elif self.hold is not None:
                self._advance_hold(reason, now)
            elif self.ever_ready and self._timing_reason(reason):
                self._start_hold(reason, now)
            elif not reason:
                self.ever_ready = True
            elif self.ever_ready or now-self.activated_at >= 3.:
                self.trip(reason)
        return self.activated_at is not None and not self.fault and self.hold is None and not reason

    def ingest_envelope(self, payload, wall, now, session):
        if self.odometry_source != 'fastlio':
            return
        try:
            envelope = json.loads(payload)
            if (not isinstance(envelope, dict) or envelope.get('session') != session
                    or envelope.get('schema') != 'motion-relay-v1'):
                return
            self.external_pose.ingest(envelope.get('feedback_pose'), wall, now)
            self.odom = self.external_pose.pose
            # A queued later valid packet must not erase a fault already seen
            # after execution became ready during this bounded drain pass.
            if self.ever_ready:
                self.check(now)
        except (ValueError, TypeError, RecursionError):
            return

    def record_command(self, nav_forward, nav_yaw, sdk_forward, sdk_yaw, now, phase):
        """Called only after successful send; count response using fresh SDK pose."""
        if not self.check(now) or not all(finite(v) for v in (nav_forward, nav_yaw, sdk_forward, sdk_yaw)):
            self.windows.clear()
            return
        if self.last_command_at is not None and now-self.last_command_at > .3:
            self.windows.clear()
        self.last_command_at = now
        for axis, nav, sdk, minimum, threshold in (
                ('forward', nav_forward, sdk_forward, .02, .03),
                ('turn', nav_yaw, sdk_yaw, .03, math.radians(3.))):
            if abs(nav) < minimum or abs(sdk) < 1e-8:
                self.windows.pop(axis, None)
                self.progress_diagnostics.pop(axis, None)
                continue
            key = (1 if nav > 0 else -1, phase, 1 if sdk > 0 else -1)
            current = self.windows.get(axis)
            if current is None or current['key'] != key:
                current = dict(key=key, at=now, position=self.odom['position'][:],
                               yaw=self.odom['yaw_rad'], max_progress=0.)
                self.windows[axis] = current
            if axis == 'forward':
                progress = math.hypot(self.odom['position'][0]-current['position'][0],
                                      self.odom['position'][1]-current['position'][1])
            else:
                delta = self.odom['yaw_rad']-current['yaw']
                progress = abs(math.atan2(math.sin(delta), math.cos(delta)))
            current['max_progress'] = max(current['max_progress'], progress)
            elapsed = now-current['at']
            self.progress_diagnostics[axis] = dict(window_s=elapsed,
                max_progress=current['max_progress'], required_progress=threshold,
                units='m' if axis == 'forward' else 'rad',
                observation='sdk_leg_odometry' if self.odometry_source == 'sdk' else 'fastlio_base_link_pose')
            if elapsed >= 4.:
                if current['max_progress'] < threshold:
                    self.trip('command_response_stalled_' + axis)
                    return
                self.windows.pop(axis, None)

    def snapshot(self, now):
        # No getter, command, or window advancement from status sampling.
        reason = self.fault or ('fastlio_feedback_hold: '+self.hold['latest_reason']
                               if self.hold is not None else self.readiness_reason(now))
        hold_status = dict(active=self.hold is not None and self.fault is None,
                           maximum_s=self.TIMING_HOLD_S, required_fresh_frames=self.RECOVERY_FRAMES,
                           required_stable_s=self.RECOVERY_STABLE_S,
                           holds_started=self.holds_started, holds_recovered=self.holds_recovered,
                           last_recovered_hold=self.last_hold)
        if self.hold is not None:
            hold_status.update(self.hold, elapsed_s=now-self.hold['started_monotonic_s'],
                               remaining_s=max(0., self.hold['deadline_monotonic_s']-now))
        return dict(policy='feedback-monitor-v5-preactivation-diagnostics', activated=self.activated_at is not None,
                    ready=self.activated_at is not None and not reason,
                    fault_latched=self.fault is not None, fault_reason=self.fault,
                    fault_evidence=self.fault_evidence, timing_hold=hold_status,
                    reason=reason, connected=self.connection_state(now), motion_state=self.motion_state,
                    connection_query_available=self.connection_query_available,
                    connection_query_present=self.connection_query_present,
                    sdk_connection_reported=self.sdk_connection_reported,
                    connection_query_mode=self.connection_query_mode,
                    connection_evidence=(('sdk_isConnected_' + self.connection_query_mode)
                        if self.connection_query_available else
                        ('sdk_isConnected_invalid_fail_closed' if self.connection_query_invalid else
                        ('advancing_motion_state_timestamp_not_tcp_ack' if self.odometry_source == 'fastlio' else
                         'advancing_motion_and_odometry_timestamps_not_tcp_ack'))),
                    motion_timestamp_ms=self.motion_clock.value, odometry_timestamp_ms=self.odom_clock.value,
                    motion_progress_age_s=self.motion_clock.age(now), odom_progress_age_s=self.odom_clock.age(now),
                    motion_state_fresh=self.motion_stamp_valid and self.motion_clock.fresh(now, .6),
                    odom_fresh=(self.odom_stamp_valid and self.odom_clock.fresh(now, .4)
                        if self.odometry_source == 'sdk' else not self.external_pose.readiness_reason(now)),
                    sdk_odom_fresh=self.odom_stamp_valid and self.odom_clock.fresh(now, .4),
                    odometry=self.odom, control_mode=self.control_mode,
                    odometry_source=self.odometry_source, sdk_odometry=self.sdk_odom,
                    sdk_odometry_timestamp_return=self.raw_odom_timestamp,
                    sdk_odometry_return_type=self.odom_return_type,
                    live_readiness_reason=self.readiness_reason(now),
                    motion_state_sample_valid=self.motion_state_sample_valid,
                    last_valid_motion_state=self.last_valid_motion_state,
                    motion_state_bad_reads=self.motion_state_bad_reads,
                    motion_state_bad_read_age_s=(None if self.motion_state_bad_since is None else
                        max(0., now-self.motion_state_bad_since)),
                    motion_timestamp_bad_reads=self.motion_timestamp_bad_reads,
                    motion_timestamp_bad_read_age_s=(None if self.motion_timestamp_bad_since is None else
                        max(0., now-self.motion_timestamp_bad_since)),
                    fastlio_feedback=self.external_pose.snapshot(now) if self.odometry_source == 'fastlio' else None,
                    diagnostic_getter_policy='pre_activation_only',
                    diagnostic_getters_enabled=self.activated_at is None,
                    control_mode_sample_age_s=(None if self.last_control_mode_poll is None else
                        max(0., now-self.last_control_mode_poll)),
                    temperatures=dict(self.temperatures,
                        sample_age_s=(None if self.last_temperature_poll is None else
                            max(0., now-self.last_temperature_poll)),
                        sample_current=(self.activated_at is None and
                            self.last_temperature_poll is not None and
                            now-self.last_temperature_poll <= self.TEMPERATURE_POLL_S),
                        stale_after_activation=self.activated_at is not None,
                        group_timestamp_progress_age_s=self.battery_clock.age(now),
                        group_timestamp_fresh=(self.activated_at is None and
                            self.battery_clock.fresh(now, self.TEMPERATURE_POLL_S))),
                    getter_errors=dict(self.errors), required_getters_missing=list(self.missing_required),
                    response_progress={k: dict(v) for k, v in self.progress_diagnostics.items()},
                    evidence_limit='SDK cached feedback; completion is not hardware acknowledgement; no thermal alarm diagnosis')


class MotionExecutor:
    """Timing holds send zero; hard faults release once and require a new run."""
    def __init__(self, controller, feedback, shaper, emit_event=lambda record: None):
        self.controller, self.feedback, self.shaper = controller, feedback, shaper
        self.emit_event = emit_event
        self.released = False
        self.last_send = dict(sent_sdk_forward=None, sent_sdk_yaw=None,
                              sdk_send_completed_wall_s=None, sdk_send_completed_monotonic_s=None,
                              sdk_send_result='no_send_completed')

    def event(self, action, result, **extra):
        self.emit_event(dict(kind='action', action=action, result=result, stamp_s=time.time(), **extra))

    def _send(self, forward, yaw):
        try:
            result = self.controller.send(forward, yaw)
            if result is False:
                raise RuntimeError('controller.send returned False')
        except Exception as exc:
            self.event('controller.send', 'failed', forward=forward, yaw=yaw, error=str(exc)[:200])
            raise
        self.last_send = dict(sent_sdk_forward=forward, sent_sdk_yaw=yaw,
                              sdk_send_completed_wall_s=time.time(),
                              sdk_send_completed_monotonic_s=time.monotonic(),
                              sdk_send_result='call_completed_without_ack' if result is None else 'call_returned_success_not_hardware_ack')

    def stop_release_once(self, now):
        if self.released:
            return
        self.released = True  # Do not reissue control/posture requests on later ticks.
        self.shaper.update(0., 0., now, enabled=False)
        try:
            self._send(0., 0.)
            self.event('fault_zero_velocity', self.last_send['sdk_send_result'])
        except Exception:
            pass  # Release is attempted independently even if zero-send failed.
        try:
            result = self.controller.robot.setVelocityControlFlag(False)
            self.event('setVelocityControlFlag_false',
                       'returned_false' if result is False else 'call_completed_not_hardware_ack')
        except Exception as exc:
            self.event('setVelocityControlFlag_false', 'failed', error=str(exc)[:200])
        self.controller.velocity_enabled = False

    def step(self, snapshot, now, *, enabled, phase, sample_latest=None, can_execute=None):
        self.feedback.poll(now)
        # SDK getters are documented cache reads, but an installed backend can
        # still block. Production rechecks both leases after all getter calls.
        if sample_latest is not None:
            snapshot = sample_latest()
            now = time.monotonic()
        ready = self.feedback.check(now)
        if self.feedback.fault:
            self.stop_release_once(now)
            return False
        moving = enabled and ready and snapshot.get('ready', False) and not self.released
        forward, yaw = self.shaper.update(snapshot['sdk_forward'] if moving else 0.,
                                          snapshot['sdk_yaw'] if moving else 0., now, enabled=moving)
        if not self.controller.velocity_enabled or self.released:
            return False
        # Recheck an asynchronous stop after getters and command preparation.
        if can_execute is not None and can_execute() is not True:
            moving = False
            forward, yaw = self.shaper.update(0., 0., now, enabled=False)
        try:
            self._send(forward, yaw)
        except Exception:
            self.feedback.trip('sdk_send_failed')
            self.stop_release_once(now)
            return False
        if sample_latest is not None:
            now = time.monotonic()
        self.feedback.record_command(snapshot['requested_vx_mps'] if moving else 0.,
                                     snapshot['requested_wz_rps'] if moving else 0.,
                                     forward, yaw, now,
                                     (phase, snapshot.get('planner_state'), snapshot.get('motion_mode')))
        if self.feedback.fault:
            self.stop_release_once(now)
            return False
        return moving


class BoundedHistory:
    """Nonblocking enqueue, finite queue, three bounded JSONL files, daemon writer."""
    def __init__(self, directory, max_bytes=4*1024*1024, capacity=256):
        self.path = Path(directory) / 'motion_history.jsonl'
        self.max_bytes = max_bytes
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.error = None
        self.closed = threading.Event()
        self.thread = threading.Thread(target=self._run, name='motion-history', daemon=True)
        self.thread.start()

    def append(self, record):
        if self.closed.is_set():
            return
        try:
            encoded = json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
            if len(encoded.encode('utf-8')) > 60000:
                self.dropped += 1
                return
            self.queue.put_nowait(encoded)
        except (queue.Full, TypeError, ValueError):
            self.dropped += 1

    def _run(self):
        try:
            while not self.closed.is_set() or not self.queue.empty():
                try:
                    encoded = self.queue.get(timeout=.1)
                except queue.Empty:
                    continue
                if self.path.exists() and self.path.stat().st_size + len(encoded.encode('utf-8')) > self.max_bytes:
                    older = self.path.with_suffix('.jsonl.2')
                    previous = self.path.with_suffix('.jsonl.1')
                    if older.exists():
                        older.unlink()
                    if previous.exists():
                        previous.rename(older)
                    self.path.rename(previous)
                with self.path.open('a', encoding='utf-8', newline='\n') as stream:
                    stream.write(encoded)
        except Exception as exc:
            self.error = type(exc).__name__ + ': ' + str(exc)[:200]

    def close(self):
        self.closed.set()
        self.thread.join(timeout=2.)
