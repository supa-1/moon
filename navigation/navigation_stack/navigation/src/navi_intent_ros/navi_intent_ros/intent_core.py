"""ROS-independent navigation intent, with no robot transport or actuation."""
from dataclasses import dataclass
import math
import json

from navi_intent_core.exploration.forward_escape import FORWARD_ESCAPE_RESERVE_M


# Frozen public wire contract from the 2026-10-04 navi-intent-v1 release.
# Internal state-machine diagnostics must not leak into this envelope.
INTENT_V1_FIELDS = (
    'schema', 'sequence', 'stamp_s', 'frame_id', 'global_frame',
    'source_stamp_s', 'pose_stamp_s', 'plan_age_s', 'pose_age_s',
    'decision_receipt_age_s', 'valid', 'reason', 'planner_state',
    'planner_reason', 'paused', 'relative_direction_rad',
    'relative_direction_deg', 'target_distance_m', 'target_body_x_m',
    'target_body_y_m', 'goal_xy', 'speed_mps', 'vx_mps', 'vy_mps',
    'wz_rps', 'actuation_enabled',
)


def public_intent_record(record):
    """Publish the original v1 fields without changing their values or meaning."""
    return {key: record[key] for key in INTENT_V1_FIELDS}


@dataclass(frozen=True)
class IntentConfig:
    max_speed_mps: float = 0.2
    max_yaw_rate_rps: float = 0.1
    heading_gain: float = 1.0
    turn_in_place_enter_deg: float = 60.0
    turn_in_place_exit_deg: float = 30.0
    back_up_speed_mps: float = 0.10
    goal_tolerance_m: float = 0.1
    slowdown_distance_m: float = 0.4
    max_plan_age_s: float = 2.0
    max_pose_age_s: float = 2.0
    max_route_age_s: float = 15.0
    future_tolerance_s: float = 0.05
    global_frame: str = 'odom'
    base_frame: str = 'base_link'

    def __post_init__(self):
        for key in ('max_speed_mps', 'max_yaw_rate_rps', 'heading_gain',
                    'goal_tolerance_m', 'slowdown_distance_m', 'max_plan_age_s',
                    'max_pose_age_s', 'future_tolerance_s', 'back_up_speed_mps',
                    'max_route_age_s'):
            value = getattr(self, key)
            if not finite_number(value) or value <= 0:
                raise ValueError(key + ' must be finite and positive')
        if self.slowdown_distance_m <= self.goal_tolerance_m:
            raise ValueError('slowdown_distance_m must exceed goal_tolerance_m')
        if (not all(finite_number(v) for v in (self.turn_in_place_enter_deg,
                                               self.turn_in_place_exit_deg))
                or not 0 < self.turn_in_place_exit_deg < self.turn_in_place_enter_deg < 180):
            # Enter thresholds beyond 90° are allowed: near-perpendicular
            # waypoints then rotate toward the goal instead of stalling.
            raise ValueError('turn thresholds must satisfy 0 < exit < enter < 180 degrees')
        for key in ('global_frame', 'base_frame'):
            value = getattr(self, key)
            if not isinstance(value, str) or not value or value.startswith('/'):
                raise ValueError(key + ' must be a nonempty TF frame without leading slash')


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    stamp_s: float


def finite_number(value):
    try:
        return (not isinstance(value, bool) and isinstance(value, (int, float))
                and math.isfinite(value))
    except (ValueError, OverflowError):
        return False


def age_or_none(now, stamp):
    if not finite_number(stamp):
        return None
    age = now-stamp
    return age if finite_number(age) else None


def pose_from_transform(transform):
    """Project latest TF pose onto the horizontal plane; normalize quaternion."""
    t, q = transform.transform.translation, transform.transform.rotation
    numbers = (t.x, t.y, q.x, q.y, q.z, q.w)
    if not all(finite_number(value) for value in numbers):
        raise ValueError('nonfinite TF pose')
    norm = math.hypot(q.x, q.y, q.z, q.w)
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError('invalid TF quaternion')
    x, y, z, w = (value/norm for value in (q.x, q.y, q.z, q.w))
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    stamp = transform.header.stamp
    return Pose(float(t.x), float(t.y), yaw, float(stamp.sec)+float(stamp.nanosec)*1e-9)


def forward_ray_matches_pose(decision, goal, pose):
    """Keep a short escape inside the producer's checked straight-ray tube.

    A new TF pointing toward the same goal is not necessarily the same ray:
    it can start laterally displaced. Check its origin and heading explicitly.
    The producer reserves an extra centimetre outside the physical footprint.
    """
    origin = decision.get('decision_pose_xy_yaw')
    if (not isinstance(origin, (list, tuple)) or len(origin) != 3
            or not all(finite_number(v) for v in origin)):
        return False
    c, s = math.cos(origin[2]), math.sin(origin[2])
    gx, gy = goal[0]-origin[0], goal[1]-origin[1]
    px, py = pose.x-origin[0], pose.y-origin[1]
    ray_length, goal_cross = c*gx+s*gy, -s*gx+c*gy
    along, cross = c*px+s*py, -s*px+c*py
    yaw_delta = pose.yaw-origin[2]
    if not all(finite_number(v) for v in (ray_length, goal_cross, along, cross, yaw_delta)):
        return False
    yaw_delta = math.atan2(math.sin(yaw_delta), math.cos(yaw_delta))
    if (not 0. < ray_length <= .251 or abs(goal_cross) > 1e-6
            or abs(cross) > .003 or abs(yaw_delta) > math.radians(.5)
            or along < -.003 or along > ray_length+.003):
        return False
    endpoint_excess = max(-along, along-ray_length, 0.)
    deviation = (math.hypot(cross, endpoint_excess)
                 + max(0., ray_length-along)*abs(math.tan(yaw_delta)))
    return deviation <= FORWARD_ESCAPE_RESERVE_M


class IntentEngine:
    """One atomic planner decision in; a body-relative advisory record out.

    This is not a motion validator. It contains no BPX state, enabled flag,
    collision envelope, acceleration limiter, hardware watchdog or fault latch.
    Input validity only describes whether the numerical suggestion is current.
    """
    def __init__(self, config=None):
        self.config = config or IntentConfig()
        self.decision = None
        self.received_at = None
        self.last_message_received_at = None
        self.last_good_received_at = None
        self.last_good_source_stamp_s = None
        self._decision_identity = None
        self._decision_fingerprint = None
        self._navigation_session_id = None
        self._retired_navigation_sessions = set()
        self.ignored_planner_replays = 0
        self.ingest_error = None
        self.paused = False
        self.last_ros_time = None
        self.sequence = 0
        self._aligning = False

    def observe_clock(self, now):
        if not finite_number(now):
            raise ValueError('ROS time must be finite')
        if self.last_ros_time is not None and now < self.last_ros_time - .001:
            self.decision = None
            self.received_at = None
            self.ingest_error = 'clock_changed_waiting_for_plan'
            self._aligning = False
            self._decision_identity = None
        self.last_ros_time = now

    def ingest(self, payload, received_at):
        self.last_message_received_at = received_at
        if not isinstance(payload, dict):
            self.reject('planner_message_is_not_an_object')
            return
        navigation_id = payload.get('navigation_session_id')
        if isinstance(navigation_id, str) and navigation_id in self._retired_navigation_sessions:
            self.ignored_planner_replays += 1
            return
        # Callback input comes from a single status publication, never from
        # joining the latest path with an independently arriving status.
        fields = ('state', 'should_stop', 'scan_stamp_s', 'global_plan_stamp_s',
                  'global_frame', 'base_frame', 'waypoint_xy', 'motion_mode',
                  'decision_pose_xy_yaw',
                  'target_yaw_rad', 'target_yaw_tolerance_rad', 'turn_direction',
                  'revalidation_stamp_s', 'revalidation_pose_stamp_s', 'route_revalidated',
                  'localization_session_id', 'navigation_session_id')
        fingerprint = json.dumps({key: payload.get(key) for key in fields}, sort_keys=True)
        if 'decision_id' in payload:
            value = payload['decision_id']
            if type(value) is not int or value < 0:
                self.reject('invalid_planner_decision_id')
                return
            identity = (payload.get('navigation_session_id'), value)
            if self._decision_identity is not None and identity == self._decision_identity:
                if fingerprint != self._decision_fingerprint:
                    self.reject('planner_decision_changed_without_new_id')
                    return
            elif (self._decision_identity is not None and len(self._decision_identity) == 2
                  and identity[0] == self._decision_identity[0]
                  and type(self._decision_identity[1]) is int and value < self._decision_identity[1]):
                self.ignored_planner_replays += 1
                return
        else:
            identity = ('legacy', fingerprint)
        if identity != self._decision_identity:
            self.received_at = received_at
        self._decision_identity, self._decision_fingerprint = identity, fingerprint
        if isinstance(navigation_id, str) and payload.get('session_acknowledged') is True:
            if self._navigation_session_id is not None and self._navigation_session_id != navigation_id:
                self._retired_navigation_sessions.add(self._navigation_session_id)
            self._navigation_session_id = navigation_id
        self.decision = dict(payload)
        self.ingest_error = None

    def reject(self, reason, received_at=None):
        if received_at is not None:
            self.last_message_received_at = received_at
        self.decision = None
        self.received_at = None
        self.ingest_error = str(reason)
        self._aligning = False

    def sample(self, now, monotonic_now, pose=None, pose_error=None):
        self.observe_clock(now)
        self.sequence += 1
        decision = self.decision or {}
        source_stamp = decision.get('global_plan_stamp_s', decision.get('scan_stamp_s'))
        pose_stamp = pose.stamp_s if pose is not None else None
        plan_age = age_or_none(now, source_stamp)
        pose_age = age_or_none(now, pose_stamp)
        receipt_age = (max(0., monotonic_now-self.received_at)
                       if self.received_at is not None else None)
        record = dict(
            schema='navi-intent-v1', sequence=self.sequence, stamp_s=now,
            frame_id=self.config.base_frame, global_frame=self.config.global_frame,
            source_stamp_s=source_stamp if finite_number(source_stamp) else None,
            pose_stamp_s=pose_stamp if finite_number(pose_stamp) else None,
            plan_age_s=plan_age, pose_age_s=pose_age,
            decision_receipt_age_s=receipt_age, valid=False, reason='waiting_for_plan',
            planner_state=str(decision.get('state', 'unavailable')),
            planner_reason=str(decision.get('reason', '')),
            mission_phase=str(decision.get('mission_phase', 'exploring')),
            motion_mode='track', target_yaw_rad=None, turn_error_rad=None,
            paused=self.paused, relative_direction_rad=None, relative_direction_deg=None,
            target_distance_m=None, target_body_x_m=None, target_body_y_m=None,
            goal_xy=None, speed_mps=0., vx_mps=0., vy_mps=0., wz_rps=0.,
            actuation_enabled=False)

        def invalid(reason):
            self._aligning = False
            record['reason'] = reason
            return record

        if self.paused:
            return invalid('paused_by_request')
        if self.ingest_error:
            return invalid(self.ingest_error)
        if self.decision is None:
            return record
        if decision.get('global_frame') != self.config.global_frame or decision.get('base_frame') != self.config.base_frame:
            return invalid('planner_frame_mismatch')
        floor = decision.get('session_scan_not_before_s')
        if floor is not None:
            # Continuous turn actions have no cached route revalidation and
            # explicitly publish revalidation_stamp_s=None. dict.get's default
            # only handles an absent key, so select the clock actually in use.
            # An asserted route revalidation must still supply a valid stamp.
            used_stamp = (decision.get('revalidation_stamp_s')
                          if decision.get('route_revalidated') is True
                          else decision.get('scan_stamp_s'))
            if (not finite_number(floor) or not finite_number(used_stamp) or used_stamp < floor
                    or pose_stamp is None or pose_stamp < floor):
                return invalid('waiting_for_current_session_scan_and_pose')
        if decision.get('should_stop') is not False:
            return invalid('planner_stop_or_missing_stop_state')
        if decision.get('state') not in ('track', 'verify_exit'):
            return invalid('planner_has_no_active_target')
        if not finite_number(source_stamp) or source_stamp <= 0 or plan_age is None:
            return invalid('invalid_plan_stamp')
        if plan_age < -self.config.future_tolerance_s:
            return invalid('plan_stamp_in_future')
        if plan_age > self.config.max_route_age_s:
            return invalid('global_route_data_stale')
        revalidated = decision.get('route_revalidated') is True
        if plan_age > self.config.max_plan_age_s and not revalidated:
            return invalid('plan_data_stale')
        if revalidated:
            validation_age = age_or_none(now, decision.get('revalidation_stamp_s'))
            validation_pose_age = age_or_none(now, decision.get('revalidation_pose_stamp_s'))
            # This is the historical TF used to check the scan, not the latest
            # output pose. Both checked inputs share the planner's deadline;
            # the independent current-pose deadline is enforced below.
            if (validation_age is None or validation_pose_age is None
                    or min(validation_age, validation_pose_age) < -self.config.future_tolerance_s
                    or validation_age > self.config.max_plan_age_s
                    or validation_pose_age > self.config.max_plan_age_s
                    or abs(validation_age-validation_pose_age) > self.config.max_pose_age_s):
                return invalid('route_revalidation_stale_or_invalid')
        if receipt_age is None or receipt_age > self.config.max_plan_age_s:
            return invalid('planner_not_updating')
        goal = decision.get('waypoint_xy')
        if not isinstance(goal, (list, tuple)) or len(goal) != 2 or not all(finite_number(v) for v in goal):
            return invalid('no_finite_waypoint')
        if pose is None:
            return invalid(pose_error or 'waiting_for_pose')
        if (not all(finite_number(v) for v in (pose.x, pose.y, pose.yaw, pose.stamp_s))
                or pose.stamp_s <= 0 or pose_age is None):
            return invalid('invalid_pose')
        if pose_age < -self.config.future_tolerance_s:
            return invalid('pose_stamp_in_future')
        if pose_age > self.config.max_pose_age_s:
            return invalid('pose_data_stale')
        motion_mode = decision.get('motion_mode', 'track')
        if motion_mode not in ('track', 'turn_in_place', 'back_up', 'forward_straight'):
            return invalid('unknown_motion_mode')
        if motion_mode == 'turn_in_place':
            target_yaw = decision.get('target_yaw_rad')
            tolerance = decision.get('target_yaw_tolerance_rad')
            direction = decision.get('turn_direction')
            if (not finite_number(target_yaw) or not finite_number(tolerance)
                    or not 0 < tolerance < math.pi/4
                    or isinstance(direction, bool) or direction not in (-1, 1)):
                return invalid('invalid_turnaround_request')
            delta = target_yaw-pose.yaw
            if not finite_number(delta):
                return invalid('invalid_turnaround_request')
            turn_error = math.atan2(math.sin(delta), math.cos(delta))
            # Keep the selected direction across +/-pi localization jitter.
            if abs(turn_error) >= math.pi-.1:
                turn_error = math.copysign(abs(turn_error), direction)

        dx, dy = float(goal[0])-pose.x, float(goal[1])-pose.y
        if not all(finite_number(v) for v in (dx, dy)):
            return invalid('waypoint_geometry_overflow')
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        body_x, body_y = c*dx+s*dy, -s*dx+c*dy
        distance = math.hypot(body_x, body_y)
        if not all(finite_number(v) for v in (body_x, body_y, distance)):
            return invalid('waypoint_geometry_overflow')
        bearing = math.atan2(body_y, body_x) if distance > 1e-9 else 0.
        if motion_mode == 'forward_straight':
            # A clearance escape was checked as a straight segment. A later TF
            # must not silently turn it into a pure-pursuit arc. Larger heading
            # or cross-track changes need the planner's next geometric check.
            if (not forward_ray_matches_pose(decision, goal, pose)
                    or (distance > self.config.goal_tolerance_m
                        and (body_x <= 0. or abs(bearing) > math.radians(.5)))):
                return invalid('forward_escape_needs_revalidation')
        record.update(valid=True, goal_xy=list(goal),
                      relative_direction_rad=bearing, relative_direction_deg=math.degrees(bearing),
                      target_distance_m=distance, target_body_x_m=body_x, target_body_y_m=body_y)
        self.last_good_received_at = self.received_at
        self.last_good_source_stamp_s = source_stamp
        if motion_mode == 'forward_straight':
            self._aligning = False
            record['motion_mode'] = motion_mode
            if distance <= self.config.goal_tolerance_m:
                record['reason'] = 'waypoint_reached'
                return record
            approach = min(1., max(0., (distance-self.config.goal_tolerance_m) /
                (self.config.slowdown_distance_m-self.config.goal_tolerance_m)))
            speed = self.config.max_speed_mps * approach
            record.update(reason='forward_clearance_escape', speed_mps=speed,
                          vx_mps=speed, wz_rps=0.)
            return record
        if motion_mode == 'back_up':
            # Contract extension 2026-10-09: during recovery the advice may be a
            # backward speed; vx_mps is negative and speed_mps stays a magnitude.
            self._aligning = False
            record['motion_mode'] = motion_mode
            if distance <= self.config.goal_tolerance_m:
                record['reason'] = ('reverse_retrace_waypoint_reached'
                    if decision.get('reason') == 'continuous_trail_retrace'
                    else 'recover_back_up_done')
                return record
            # After an external takeover the old retreat waypoint need not be
            # behind the current body. First point the tail toward it; a fixed
            # negative vx would otherwise increase the waypoint distance.
            reverse_error = math.atan2(-body_y, -body_x)
            if body_x >= 0. or abs(reverse_error) >= math.pi / 3.:
                if decision.get('reason') == 'continuous_trail_retrace':
                    # A frozen-trail retreat is never allowed to hide an
                    # in-place turn inside back_up.  Wait for a fresh planner
                    # waypoint instead of recreating the dead-end collision.
                    record['valid'] = False
                    return invalid('reverse_retrace_geometry_unavailable')
                wz = max(-self.config.max_yaw_rate_rps,
                         min(self.config.max_yaw_rate_rps,
                             self.config.heading_gain * reverse_error))
                record.update(reason='recover_aligning_for_reverse', wz_rps=wz)
                return record
            approach = min(1., max(0., (distance-self.config.goal_tolerance_m) /
                (self.config.slowdown_distance_m-self.config.goal_tolerance_m)))
            speed = (min(self.config.back_up_speed_mps, self.config.max_speed_mps)
                     * math.cos(reverse_error) * approach)
            # The same circle through the waypoint applies while reversing.
            # For a rear-left target, vx < 0 and curvature > 0 give wz < 0:
            # the nose turns right while the tail moves toward the target.
            curvature = 2.0 * (body_y / distance) / distance
            if abs(curvature) > 1e-12:
                speed = min(speed, self.config.max_yaw_rate_rps / abs(curvature))
            vx = -speed
            wz = max(-self.config.max_yaw_rate_rps,
                     min(self.config.max_yaw_rate_rps, curvature * vx))
            record.update(reason=('reverse_retracing_trail'
                                  if decision.get('reason') == 'continuous_trail_retrace'
                                  else 'recover_backing_up'), speed_mps=speed,
                          vx_mps=vx, wz_rps=wz)
            return record
        if motion_mode == 'turn_in_place':
            self._aligning = False
            aligned = abs(turn_error) <= tolerance
            wz = 0. if aligned else max(-self.config.max_yaw_rate_rps,
                min(self.config.max_yaw_rate_rps, self.config.heading_gain*turn_error))
            record.update(motion_mode=motion_mode, target_yaw_rad=target_yaw,
                          turn_error_rad=turn_error, wz_rps=wz,
                          reason='turnaround_aligned' if aligned else 'turnaround_in_place')
            return record
        if distance <= self.config.goal_tolerance_m:
            self._aligning = False
            record['reason'] = 'waypoint_reached'
            return record
        threshold = (self.config.turn_in_place_exit_deg if self._aligning
                     else self.config.turn_in_place_enter_deg)
        self._aligning = abs(math.degrees(bearing)) >= threshold
        if self._aligning:
            wz = max(-self.config.max_yaw_rate_rps,
                     min(self.config.max_yaw_rate_rps, self.config.heading_gain*bearing))
            record.update(reason='turning_to_waypoint', wz_rps=wz)
            return record
        alignment = max(0., math.cos(bearing))
        approach = min(1., max(0., (distance-self.config.goal_tolerance_m)/
                              (self.config.slowdown_distance_m-self.config.goal_tolerance_m)))
        vx = self.config.max_speed_mps * alignment * approach
        # Pure-pursuit circle through the body-relative waypoint.  Limiting
        # yaw independently of forward speed destroys this circle and can
        # produce metre-scale arcs for a waypoint only 0.45m away.
        # Divide in this order to avoid squaring/overflowing a large distance.
        curvature = 2.0 * (body_y / distance) / distance
        if abs(curvature) > 1e-12:
            vx = min(vx, self.config.max_yaw_rate_rps / abs(curvature))
        wz = max(-self.config.max_yaw_rate_rps,
                 min(self.config.max_yaw_rate_rps, curvature * vx))
        if vx < 1e-6 and abs(math.degrees(bearing)) < threshold:
            # A waypoint near ±90° zeroes alignment while staying below the
            # turn-in-place threshold; rotate toward it instead of stalling.
            wz = max(-self.config.max_yaw_rate_rps,
                     min(self.config.max_yaw_rate_rps, self.config.heading_gain*bearing))
            record.update(reason='turning_to_waypoint', wz_rps=wz)
            return record
        record.update(reason='turning_to_waypoint' if vx == 0. else 'tracking_waypoint',
                      speed_mps=vx, vx_mps=vx, wz_rps=wz)
        return record
