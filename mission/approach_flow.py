"""Dog-only candidate stop, one stationary depth lock, odometry-only approach.

Pure state machine: no SDK, camera, serial, or arm imports.
"""
import math
from .debug_flow import DebugMachine
from .target_classes import accepts_class


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


class ApproachMachine(DebugMachine):
    moving_phases = ('WALK_READY', 'WALK')
    depth_phases = ('PRECISION', 'FREEZE_VISION', 'APPROACH', 'APPROACH_BRAKE')

    def __init__(self, config, now=0.):
        super().__init__(config, now)
        self.reason='waiting for camera, target model and fresh robot feedback'
        self.approach = config['dog_approach']
        self.reference = None
        self.detected_at = None
        self.start_position = None
        self.latest_measurement = None
        self.final_cause = None
        self.locked_depth_m = None
        self.requested_travel_m = None
        self.forward_progress_m = 0.
        self.remaining_m = None
        self.anchor_yaw = None
        self.previous_position = None
        self.pose_seen_at = None
        self.vision_frozen = False
        self.last_progress_at = None
        self.progress_mark_m = 0.
        self.confirmation_diagnostic = None
        self.diagnostic_telemetry = None

    def valid_candidate(self, observation, now):
        if not isinstance(observation, dict):
            return False
        captured = observation.get('captured_monotonic')
        confidence = observation.get('confidence')
        bbox = observation.get('bbox_xyxy', [])
        return (self.phase in self.moving_phases and number(captured) and
                self.since < captured <= now and now-captured <= self.config['trigger_max_age_s'] and
                number(confidence) and self.approach['candidate_confidence'] <= confidence <= 1 and
                accepts_class(self.config, observation.get('class_id')) and
                type(observation.get('frame_number')) is int and observation['frame_number'] >= 0 and
                isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(number(v) for v in bbox) and
                bbox[2] > bbox[0] and bbox[3] > bbox[1])

    def measurement_valid(self, observation, now, after=None):
        if not self.reference or not isinstance(observation, dict):
            return False
        captured = observation.get('captured_monotonic')
        distance = observation.get('depth_m')
        confidence = observation.get('confidence')
        return (observation.get('valid') is True and observation.get('stable') is True and
                number(captured) and 0 <= now-captured <= self.approach['max_measurement_age_s'] and
                (after is None or captured > after) and
                type(observation.get('frame_number')) is int and
                observation['frame_number'] > self.reference['frame_number'] and
                accepts_class(self.config, observation.get('class_id')) and
                observation.get('class_id') == self.reference.get('class_id', self.config['class_id']) and
                number(confidence) and self.approach['confirm_confidence'] <= confidence <= 1 and
                number(distance) and self.approach['depth_min_m'] <= distance <= self.approach['depth_max_m'] and
                type(observation.get('stable_samples')) is int and
                observation['stable_samples'] >= self.approach['depth_batch_min_valid'] and
                observation.get('aggregation') == 'center_inlier_mean' and
                type(observation.get('sample_count')) is int and
                observation['sample_count'] >= self.approach['depth_batch_size'] and
                number(observation.get('sample_span_s')) and
                0 <= observation['sample_span_s'] <= self.approach['depth_batch_window_s'])

    def forward_allowed(self, now):
        return (self.phase == 'APPROACH' and now-self.since < self.approach['advance_pulse_s'] and
                self.vision_frozen and self.locked_depth_m is not None and self.remaining_m is not None and
                self.remaining_m > self.approach['odometry_stop_tolerance_m'] and
                self.pose_seen_at is not None and 0 <= now-self.pose_seen_at <= self.config['status_timeout_s'] and
                now-self.detected_at < self.approach['approach_timeout_s'])

    @staticmethod
    def yaw(quaternion):
        if len(quaternion) != 4 or not all(number(v) for v in quaternion):
            raise ValueError('invalid quaternion')
        norm=math.sqrt(sum(v*v for v in quaternion))
        if norm < 1e-9:raise ValueError('invalid quaternion')
        x,y,z,w=(v/norm for v in quaternion)
        return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))

    def lock_distance(self, sample, telemetry, now):
        pose=telemetry['pose']
        position=tuple(pose['position'])
        if len(position)!=3 or not all(number(v) for v in position):
            raise ValueError('invalid starting odometry')
        self.anchor_yaw=self.yaw(pose['orientation_xyzw'])
        self.start_position=self.previous_position=position
        self.locked_depth_m=sample['depth_m']
        self.requested_travel_m=max(0.,(self.locked_depth_m-self.approach['stop_distance_m'])/
                                   self.approach['camera_depth_per_forward_meter'])
        self.forward_progress_m=0.
        self.remaining_m=self.requested_travel_m
        self.pose_seen_at=now

    def update_progress(self, telemetry, now):
        if telemetry.get('pose_fresh') is not True:
            raise ValueError('approach odometry is stale')
        pose=telemetry['pose'];position=tuple(pose['position'])
        if len(position)!=3 or not all(number(v) for v in position):
            raise ValueError('invalid approach odometry')
        if math.sqrt(sum((a-b)**2 for a,b in zip(position,self.previous_position))) > self.approach['odometry_jump_m']:
            raise ValueError('approach odometry jumped')
        dx,dy=position[0]-self.start_position[0],position[1]-self.start_position[1]
        c,s=math.cos(self.anchor_yaw),math.sin(self.anchor_yaw)
        self.forward_progress_m=dx*c+dy*s
        lateral=-dx*s+dy*c
        yaw=self.yaw(pose['orientation_xyzw'])
        delta=math.atan2(math.sin(yaw-self.anchor_yaw),math.cos(yaw-self.anchor_yaw))
        if abs(lateral)>self.approach['max_lateral_drift_m'] or abs(delta)>math.radians(self.approach['max_yaw_drift_deg']):
            raise ValueError('approach heading/lateral drift exceeds tolerance')
        if self.forward_progress_m < -self.approach['max_backward_drift_m']:
            raise ValueError('unexpected backward movement')
        age=telemetry.get('odometry_age_s',0.)
        if not number(age) or not 0<=age<=self.config['status_timeout_s']:
            raise ValueError('approach odometry age is invalid')
        self.pose_seen_at=now-age
        self.previous_position=position
        self.remaining_m=self.requested_travel_m-self.forward_progress_m
        if self.forward_progress_m-self.progress_mark_m>=self.approach['progress_min_m']:
            self.last_progress_at=now
            self.progress_mark_m=self.forward_progress_m

    def progress(self,now=None,telemetry=None):
        if telemetry is not None:self.diagnostic_telemetry=telemetry
        if now is not None and self.phase=='PRECISION':
            from .depth_diagnostics import confirmation_diagnostics
            self.confirmation_diagnostic=confirmation_diagnostics(self,now,self.diagnostic_telemetry)
        return dict(locked_depth_m=self.locked_depth_m, stop_distance_m=self.approach['stop_distance_m'],
                    planned_travel_m=self.requested_travel_m, travelled_m=round(self.forward_progress_m,3),
                    controller_phase=self.phase,controller_reason=self.reason,outcome=self.outcome,
                    confirmation=self.confirmation_diagnostic,
                    remaining_travel_m=None if self.remaining_m is None else round(self.remaining_m,3))

    def brake(self, now, reason):
        self.change('APPROACH_BRAKE', now, reason)

    def finish(self, now, cause, reason):
        if cause=='confirmation_failed':
            from .depth_diagnostics import confirmation_diagnostics
            self.confirmation_diagnostic=confirmation_diagnostics(self,now,self.diagnostic_telemetry)
        self.final_cause = cause
        self.outcome = cause
        self.change('FINAL_STOP', now, reason)
        return ['zero']

    def latch_candidate(self, observation, now, telemetry):
        self.reference = dict(observation)
        self.detected_at = now
        pose = telemetry.get('pose') or {}
        self.start_position = tuple(pose.get('position', []))
        self.change('SEARCH_STOP', now, 'candidate detected; zero immediately, then confirm stationary depth; search timer cancelled')
        return ['zero']

    def tick(self, now, telemetry, *, preview_ready=False, vision_alive=True, target=False,
             candidate=None, measurement=None, vision_frozen=False, preview_closed=False, arm_done=False, arm_failed=False):
        phase = self.phase
        if phase in ('WAIT_READY', 'STAND', 'RELEASE', 'SIT', 'SETTLE', 'DONE', 'FAULT'):
            return super().tick(now, telemetry, preview_ready=preview_ready, vision_alive=vision_alive,
                                preview_closed=preview_closed, arm_done=False, arm_failed=False)
        if telemetry.get('hard_estop') == 1:
            return self.fail(now, 'hard estop pressed')
        if telemetry.get('fresh') is not True:
            return self.fail(now, 'robot state feedback lost')
        if telemetry.get('state') != self.debug['walking_state']:
            return self.fail(now, 'standing/walking posture lost')
        if not vision_alive:
            return self.fail(now, 'camera vision stopped responding')
        if telemetry.get('control_mode') not in (None, 2):
            return self.fail(now, 'navigator control mode changed')

        if phase in self.moving_phases:
            if self.valid_candidate(candidate, now):
                return self.latch_candidate(candidate, now, telemetry)
            if phase == 'WALK_READY':
                if telemetry.get('pose_fresh'):
                    self.change('WALK', now, 'camera search; first candidate stops immediately')
                elif now-self.since > self.debug['stand_timeout_s']:
                    return self.fail(now, 'fresh odometry not received after walking activation')
                return ['zero']
            if not telemetry.get('pose_fresh'):
                return self.fail(now, 'walking pose feedback lost')
            timeout = self.approach['search_timeout_s']
            if timeout is not None and now-self.since >= timeout:
                return self.finish(now, 'search_time_limit', 'no candidate before search deadline; stop and sit')
            return ['forward']

        if measurement is not None and self.locked_depth_m is None:
            self.latest_measurement = measurement
        if phase in self.depth_phases and self.detected_at is not None:
            if now-self.detected_at >= self.approach['approach_timeout_s']:
                return self.finish(now, 'approach_time_limit', 'approach/confirmation time limit; stop and sit')
        if self.locked_depth_m is not None and phase in ('APPROACH','APPROACH_BRAKE','FINAL_STOP'):
            try:self.update_progress(telemetry,now)
            except (KeyError,TypeError,ValueError) as exc:return self.fail(now,str(exc))
            if self.forward_progress_m > self.approach['max_approach_travel_m']:
                return self.finish(now,'approach_travel_limit','approach travel limit exceeded; stop and sit')
            if (phase in ('APPROACH','APPROACH_BRAKE') and self.last_progress_at is not None and
                    self.remaining_m>self.approach['odometry_stop_tolerance_m'] and
                    now-self.last_progress_at>=self.approach['no_progress_timeout_s']):
                return self.finish(now,'approach_no_progress','forward progress not observed; stop instead of continuing to push')

        if phase == 'SEARCH_STOP':
            if now-self.since > self.config['stop_timeout_s']:
                return self.fail(now, 'candidate stop could not be confirmed')
            if self.proof.update(telemetry, now, self.config['settle_s']):
                self.change('PRECISION', now, 'stationary; target detection and synchronized aligned-depth averaging')
                if not self.start_position:
                    self.start_position = tuple(telemetry['pose']['position'])
            return ['zero']

        if phase == 'PRECISION':
            sample = self.latest_measurement
            if self.measurement_valid(sample, now, after=self.since):
                if sample.get('center_ok') is True and telemetry.get('pose_fresh'):
                    try:self.lock_distance(sample,telemetry,now)
                    except (KeyError,TypeError,ValueError) as exc:return self.fail(now,str(exc))
                    if self.requested_travel_m > self.approach['max_approach_travel_m']:
                        return self.finish(now,'requested_travel_too_far','initial depth requires more than configured approach distance; remain stopped and sit')
                    if self.remaining_m <= self.approach['odometry_stop_tolerance_m']:
                        return self.finish(now,'target_already_close','initial depth is already within stopping distance; no forward movement')
                    self.change('FREEZE_VISION', now, 'depth locked once; wait for camera closed acknowledgment before forward movement')
                    return ['zero']
            if now-self.since >= self.approach['confirm_timeout_s']:
                return self.finish(now, 'confirmation_failed', 'target, depth, or forward alignment not confirmed; remain stopped and sit')
            return ['zero']

        if phase == 'FREEZE_VISION':
            if now-self.since >= self.approach['confirm_timeout_s']:
                return self.finish(now,'camera_freeze_timeout','camera shutdown not acknowledged; do not approach')
            if vision_frozen and self.proof.update(telemetry,now,self.approach['pause_settle_s']):
                self.start_position=self.previous_position=tuple(telemetry['pose']['position'])
                self.anchor_yaw=self.yaw(telemetry['pose']['orientation_xyzw'])
                self.pose_seen_at=now
                self.vision_frozen=True
                self.last_progress_at=now
                self.change('APPROACH',now,'camera closed and body stationary; use locked depth and odometry only')
            return ['zero']

        if phase == 'APPROACH':
            if self.remaining_m <= self.approach['odometry_stop_tolerance_m']:
                return self.finish(now, 'odometry_distance_reached', 'planned odometry distance reached; zero immediately (no final visual ranging)')
            if not self.forward_allowed(now):
                self.brake(now, 'forward pulse ended; zero and verify odometry stability without camera recognition')
                return ['zero']
            return ['approach_forward']

        if phase == 'APPROACH_BRAKE':
            if now-self.since > self.config['stop_timeout_s']:
                return self.fail(now, 'approach pause could not be confirmed')
            if self.proof.update(telemetry, now, self.approach['pause_settle_s']):
                if self.remaining_m <= self.approach['odometry_stop_tolerance_m']:
                    return self.finish(now,'odometry_distance_reached','planned travel completed; prepare final stop and sit')
                self.change('APPROACH', now, 'standing still after pulse; continue remaining locked odometry distance without re-detection')
            return ['zero']

        if phase == 'FINAL_STOP':
            if now-self.since > self.config['stop_timeout_s']:
                return self.fail(now, 'final measured stop not confirmed')
            if self.proof.update(telemetry, now, self.config['settle_s']):
                self.change('RELEASE', now, 'final stop confirmed; release velocity control before sitting')
                self.release_count = 0
            return ['zero']
        return self.fail(now, 'unknown approach phase: '+phase)
