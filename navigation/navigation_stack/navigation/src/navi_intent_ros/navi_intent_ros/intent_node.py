"""ROS 2 direction/speed suggestion publisher. No robot SDK or command topics."""
import json
import math
import time

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rcl_interfaces.msg import ParameterDescriptor
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from .intent_core import IntentConfig, IntentEngine, pose_from_transform, public_intent_record
from .scan_validity import ScanValidityConfig, ScanValidityGate
from .lio_quality import LioQualityConfig, LioQualityGate
from .health import build_health
from .epoch_tf import EpochTransformBuffer


# Intent and Twist remain at the control publication rate.  The health record
# contains a large planner/runtime diagnostic tree, so rebuilding and encoding
# it at 20 Hz wastes CPU and DDS bandwidth without improving command latency.
# State transitions still publish immediately; stable diagnostics are sampled
# at this bounded rate.
HEALTH_PUBLISH_PERIOD_S = 0.5


class IntentNode(Node):
    def __init__(self):
        super().__init__('navi_intent_output')
        defaults = dict(vars(IntentConfig()), publish_hz=20.,
                        planner_status_topic='/navi/planner/status',
                        planner_runtime_topic='/navi/planner/runtime_status',
                        intent_topic='/navi/intent', twist_topic='/navi/intent/twist',
                        health_topic='/navi/health',
                        scan_guard_enabled=True, scan_guard_topic='/navi/scan',
                        scan_guard_reception_timeout_s=.5, scan_guard_max_age_s=.5,
                        scan_guard_future_tolerance_s=.05, scan_guard_min_valid_beams=8,
                        scan_guard_recovery_frames=3,
                        lio_quality_required=True, lio_quality_topic='/fast_lio/localization_status',
                        lio_quality_reception_timeout_s=.5, lio_quality_max_age_s=.5,
                        lio_quality_future_tolerance_s=.05, lio_quality_recovery_frames=3,
                        lio_quality_global_frame='camera_init', lio_quality_body_frame='body')
        for key, value in defaults.items():
            self.declare_parameter(key, value, ParameterDescriptor(
                read_only=True, description='Startup setting: edit navigation.yaml and restart the output node.'))
        get = lambda key: self.get_parameter(key).value
        self.engine = IntentEngine(IntentConfig(**{key: get(key) for key in vars(IntentConfig())}))
        self.scan_gate = ScanValidityGate(ScanValidityConfig(
            enabled=get('scan_guard_enabled'),
            reception_timeout_s=get('scan_guard_reception_timeout_s'),
            max_age_s=get('scan_guard_max_age_s'),
            future_tolerance_s=get('scan_guard_future_tolerance_s'),
            min_valid_beams=get('scan_guard_min_valid_beams'),
            recovery_frames=get('scan_guard_recovery_frames'), base_frame=self.engine.config.base_frame))
        self.lio_quality_gate = LioQualityGate(LioQualityConfig(
            required=get('lio_quality_required'),
            reception_timeout_s=get('lio_quality_reception_timeout_s'),
            max_age_s=get('lio_quality_max_age_s'),
            future_tolerance_s=get('lio_quality_future_tolerance_s'),
            recovery_frames=get('lio_quality_recovery_frames'),
            global_frame=get('lio_quality_global_frame'), body_frame=get('lio_quality_body_frame')))
        hz = float(get('publish_hz'))
        if not math.isfinite(hz) or not 0 < hz <= 100:
            raise ValueError('publish_hz must be in (0, 100]')
        self.tf_buffer = EpochTransformBuffer(Buffer(cache_time=Duration(seconds=10.)),
            now=lambda: self.get_clock().now().nanoseconds*1.e-9,
            future_tolerance_s=self.engine.config.future_tolerance_s)
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.publisher = self.create_publisher(String, get('intent_topic'), 1)
        self.twist_publisher = self.create_publisher(TwistStamped, get('twist_topic'), 1)
        self.health_publisher = self.create_publisher(String, get('health_topic'), 1)
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.subscription = self.create_subscription(String, get('planner_status_topic'), self.on_status, qos)
        self.runtime_subscription = self.create_subscription(
            String, get('planner_runtime_topic'), self.on_runtime, qos)
        self.scan_subscription = self.create_subscription(
            LaserScan, get('scan_guard_topic'), self.on_scan, qos)
        self.lio_quality_subscription = self.create_subscription(
            String, get('lio_quality_topic'), self.on_lio_quality, qos)
        self.pause_service = self.create_service(SetBool, '~/set_paused', self.on_pause)
        self.timer = self.create_timer(1./hz, self.publish_intent)
        self.last_reason = None
        self._acknowledged_session = None
        self._runtime_status = None
        self._runtime_received_at = None
        self.get_logger().info('Navigation intent output ready: %s. No robot connection or enable required.' % get('intent_topic'))

    def on_status(self, message):
        self.engine.observe_clock(self.get_clock().now().nanoseconds*1e-9)
        try:
            payload = json.loads(message.data)
            self.engine.ingest(payload, time.monotonic())
        except (ValueError, TypeError, json.JSONDecodeError):
            self.engine.reject('malformed_planner_json', time.monotonic())

    def on_scan(self, message):
        self.scan_gate.ingest(message, self.get_clock().now().nanoseconds*1e-9, time.monotonic())

    def on_runtime(self, message):
        self._runtime_received_at = time.monotonic()
        try:
            payload = json.loads(message.data)
            if not isinstance(payload, dict):
                raise ValueError('runtime status must be an object')
            self._runtime_status = payload
        except (ValueError, TypeError):
            self._runtime_status = {'error': 'malformed_planner_runtime_status'}
        self._health_dirty = True

    def on_lio_quality(self, message):
        self.lio_quality_gate.ingest_json(
            message.data, self.get_clock().now().nanoseconds*1e-9, time.monotonic())

    def on_pause(self, request, response):
        self.engine.paused = bool(request.data)
        self.publish_intent()
        response.success = True
        response.message = ('Intent paused; suggested velocity is zero. Physical stop is handled downstream.'
                            if request.data else 'Intent resumed; waiting for a valid current plan and pose.')
        return response

    def _publish_health_if_due(self, stamp_s, monotonic_now, base_record, record,
                               scan, extra_blockers):
        decision = self.engine.decision or {}
        fingerprint = (
            record.get('valid'), record.get('reason'),
            decision.get('navigation_session_id'),
            decision.get('localization_session_id'), decision.get('decision_id'),
            decision.get('state'), decision.get('reason'), tuple(extra_blockers))
        last_at = getattr(self, '_last_health_publish_monotonic', None)
        changed = fingerprint != getattr(self, '_last_health_fingerprint', None)
        due = (last_at is None or monotonic_now < last_at
               or monotonic_now-last_at >= HEALTH_PUBLISH_PERIOD_S)
        if not (changed or due or getattr(self, '_health_dirty', False)):
            return
        health = build_health(self.engine,
                              self.lio_quality_gate.snapshot(stamp_s, monotonic_now),
                              scan, stamp_s, monotonic_now, base_record, record,
                              extra_blockers, getattr(self, '_runtime_status', None),
                              getattr(self, '_runtime_received_at', None))
        self.health_publisher.publish(String(data=json.dumps(
            health, ensure_ascii=True, allow_nan=False)))
        self._last_health_publish_monotonic = monotonic_now
        self._last_health_fingerprint = fingerprint
        self._health_dirty = False

    def publish_intent(self):
        pose, pose_error = None, None
        try:
            transform = self.tf_buffer.lookup_transform(self.engine.config.global_frame,
                                                       self.engine.config.base_frame, Time())
            pose = pose_from_transform(transform)
        except (TransformException, ValueError, TypeError):
            pose_error = 'waiting_for_valid_tf'
        now = self.get_clock().now()
        monotonic_now = time.monotonic()
        stamp_s = now.nanoseconds*1e-9
        decision = self.engine.decision or {}
        extra_blockers = []
        if self.lio_quality_gate.config.required:
            floor = decision.get('session_scan_not_before_s',
                                 decision.get('localization_session_started_s'))
            acknowledged = (decision.get('session_acknowledged') is True
                and type(floor) in (int, float) and math.isfinite(floor) and floor >= 0
                and self.lio_quality_gate.acknowledge_session(
                    decision.get('localization_session_id'),
                    decision.get('localization_session_started_s'),
                    decision.get('navigation_session_id')))
            if not acknowledged:
                extra_blockers.append(('session', 'waiting_for_matching_navigation_session_ack'))
            else:
                session = (decision.get('navigation_session_id'),
                           decision.get('localization_session_id'),
                           decision.get('localization_session_started_s'))
                previous = getattr(self, '_acknowledged_session', None)
                if previous is not None and previous != session:
                    self.scan_gate.reset_session(floor)
                    self.tf_buffer.reset(floor)
                    # The lookup above preceded clearing the old epoch.
                    pose, pose_error = None, 'waiting_for_current_session_tf'
                elif previous is None:
                    self.scan_gate._not_before_s = floor
                    if (self.scan_gate._good_stamp_s is not None
                            and self.scan_gate._good_stamp_s < floor):
                        self.scan_gate.reset_session(floor)
                self._acknowledged_session = session
            if type(decision.get('decision_id')) is not int:
                extra_blockers.append(('planner', 'waiting_for_identified_planner_decision'))
        base_record = self.engine.sample(stamp_s, monotonic_now, pose, pose_error)
        record = self.lio_quality_gate.apply(base_record, stamp_s, monotonic_now)
        record = self.scan_gate.apply(record, stamp_s, monotonic_now)
        scan = self.scan_gate.snapshot(stamp_s, monotonic_now)
        if decision.get('route_revalidated') is True:
            used, latest = decision.get('revalidation_stamp_s'), scan['good_source_stamp_s']
            if (type(used) not in (int, float) or latest is None
                    or not math.isfinite(used)
                    or abs(latest-used) > self.engine.config.max_plan_age_s):
                extra_blockers.append(('route', 'route_revalidation_scan_outdated'))
        if extra_blockers:
            record = dict(record)
            if record['valid']:
                record['reason'] = extra_blockers[0][1]
            record.update(valid=False, speed_mps=0., vx_mps=0., vy_mps=0., wz_rps=0.)
            for field in ('relative_direction_rad', 'relative_direction_deg', 'target_distance_m',
                          'target_body_x_m', 'target_body_y_m', 'goal_xy'):
                record[field] = None
        record = public_intent_record(record)
        self.publisher.publish(String(data=json.dumps(record, ensure_ascii=True, allow_nan=False)))
        self._publish_health_if_due(stamp_s, monotonic_now, base_record, record,
                                    scan, extra_blockers)
        twist = TwistStamped()
        twist.header.stamp = now.to_msg()
        twist.header.frame_id = self.engine.config.base_frame
        twist.twist.linear.x = record['vx_mps']
        twist.twist.linear.y = record['vy_mps']
        twist.twist.angular.z = record['wz_rps']
        self.twist_publisher.publish(twist)
        reason = record['reason']
        if reason != self.last_reason:
            self.get_logger().info('intent valid=%s: %s' % (record['valid'], reason))
            self.last_reason = reason


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = IntentNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
