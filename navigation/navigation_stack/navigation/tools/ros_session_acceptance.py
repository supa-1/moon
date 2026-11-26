#!/usr/bin/env python3
"""Target ROS 2 session regression using real planner/output processes.

Run after sourcing ROS and the rebuilt navigation workspace:
  python3 navigation/tools/ros_session_acceptance.py --domain 86 --timeout 120

Only synthetic observations, TF and diagnostic/control-state inputs are sent.
No LiDAR, robot SDK, motion process, command topic or arming service is started.
The selected domain must be empty. This module imports no ROS at import time.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import uuid


def isolated_environment(domain, environment=None):
    if type(domain) is not int or not 1 <= domain <= 232:
        raise ValueError('Use a dedicated ROS domain between 1 and 232 (default 86)')
    result = dict(os.environ if environment is None else environment)
    for key in ('ROS_DISCOVERY_SERVER', 'CYCLONEDDS_URI', 'FASTRTPS_DEFAULT_PROFILES_FILE',
                'FASTDDS_DEFAULT_PROFILES_FILE', 'ROS_STATIC_PEERS', 'ROS_AUTOMATIC_DISCOVERY_RANGE'):
        result.pop(key, None)
    result.update(ROS_DOMAIN_ID=str(domain), ROS_LOCALHOST_ONLY='1')
    return result


def quality_payload(session, started_s, sequence, stamp_s, *, valid=True):
    return dict(schema='fastlio-quality-v1', localization_session_id=session,
                session_started_s=started_s, sequence=sequence, stamp_s=stamp_s,
                source_stamp_s=stamp_s-.03, valid=valid, corrected=valid,
                reason='acceptance_corrected' if valid else 'acceptance_transient_outage',
                global_frame='camera_init', body_frame='body', effective_points=100 if valid else 0,
                downsampled_points=200, match_ratio=.5 if valid else 0.,
                mean_residual_m=.01 if valid else None, pose_information_ratio=.02 if valid else None)


def invalid_zero(value):
    return (isinstance(value, dict) and value.get('valid') is False
            and all(value.get(key) == 0. for key in ('speed_mps', 'vx_mps', 'vy_mps', 'wz_rps'))
            and all(value.get(key) is None for key in ('relative_direction_rad', 'relative_direction_deg',
                'target_distance_m', 'target_body_x_m', 'target_body_y_m', 'goal_xy')))


def child_commands():
    common = ['--ros-args', '-p', 'global_frame:=odom', '-p', 'base_frame:=base_link']
    return [
        ['ros2', 'run', 'navi_intent_ros', 'exploration_node'] + common + [
            '-p', 'lio_quality_required:=true', '-p', 'shadow_only:=true',
            '-p', 'worker_max_input_age_s:=0.5', '-p', 'worker_max_result_age_s:=0.8',
            '-p', 'map_size_x_m:=6.0', '-p', 'map_size_y_m:=6.0',
            '-p', 'exit_detection_enabled:=false', '-p', 'require_upper_evidence:=false'],
        ['ros2', 'run', 'navi_intent_ros', 'intent_node'] + common + [
            '-p', 'lio_quality_required:=true', '-p', 'max_plan_age_s:=0.8',
            '-p', 'max_pose_age_s:=0.5', '-p', 'scan_guard_recovery_frames:=3',
            '-p', 'lio_quality_recovery_frames:=3'],
    ]


class RosAcceptance:
    def __init__(self, args, report):
        if os.name != 'posix':
            raise RuntimeError('Run this acceptance on the Linux ROS target; process-group cleanup requires POSIX')
        if 'rclpy' in sys.modules:
            raise RuntimeError('ROS was imported before isolated domain configuration')
        self.args, self.report = args, report
        self.environment = isolated_environment(args.domain)
        for key in ('ROS_DISCOVERY_SERVER', 'CYCLONEDDS_URI', 'FASTRTPS_DEFAULT_PROFILES_FILE',
                    'FASTDDS_DEFAULT_PROFILES_FILE', 'ROS_STATIC_PEERS', 'ROS_AUTOMATIC_DISCOVERY_RANGE'):
            os.environ.pop(key, None)
        os.environ.update(self.environment)
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from geometry_msgs.msg import TransformStamped
        from sensor_msgs.msg import LaserScan
        from std_msgs.msg import String, Bool
        from std_srvs.srv import Trigger
        from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
        self.rclpy, self.String, self.Bool = rclpy, String, Bool
        self.TransformStamped, self.LaserScan, self.Trigger = TransformStamped, LaserScan, Trigger
        rclpy.init(args=[])
        report['ros_executed'] = True
        self.name = 'navi_session_acceptance_' + uuid.uuid4().hex[:8]
        self.node = Node(self.name)
        self.processes, self.logs = [], []
        self.latest, self.counts = {}, {}
        self.deadline = time.monotonic() + args.timeout
        self.next_emit = 0.
        self.control_active = self.execute = False
        self.active_session = 'acceptance-a-' + uuid.uuid4().hex
        self.session_a = self.active_session
        self.sessions = {self.active_session: self.ros_now()-.1}
        self.sequences = {self.active_session: 0}
        self.bad_quality = False
        self.feed = True
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        # FAST-LIO offers reliable quality. Planner requests reliable while
        # output requests best effort; a reliable offer satisfies both.
        quality_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.quality_pub = self.node.create_publisher(String, '/fast_lio/localization_status', quality_qos)
        self.scan_pub = self.node.create_publisher(LaserScan, '/navi/scan', qos)
        self.control_pub = self.node.create_publisher(Bool, '/navi/planner/control_active', 1)
        self.motion_pub = self.node.create_publisher(String, '/navi/motion/status', 1)
        self.tf = TransformBroadcaster(self.node)
        self.static_tf = StaticTransformBroadcaster(self.node)
        self.subscriptions = []
        for topic, key in (('/navi/intent', 'intent'), ('/navi/health', 'health'),
                           ('/navi/planner/status', 'planner'), ('/navi/planner/runtime_status', 'runtime')):
            self.subscriptions.append(self.node.create_subscription(String, topic,
                lambda message, key=key: self.receive(key, message.data), qos))
        self.reset_client = self.node.create_client(Trigger, '/navi/planner/reset_session')

    def ros_now(self):
        return self.node.get_clock().now().nanoseconds * 1.e-9

    def receive(self, key, raw):
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError('non-object status')
        except (TypeError, ValueError):
            raise AssertionError('Malformed real node publication on ' + key)
        self.latest[key] = value
        self.counts[key] = self.counts.get(key, 0) + 1

    def stamp(self, value, seconds):
        nanos = round(seconds * 1.e9)
        value.sec, value.nanosec = divmod(nanos, 1_000_000_000)

    def transform(self, parent, child, stamp):
        value = self.TransformStamped()
        value.header.frame_id, value.child_frame_id = parent, child
        self.stamp(value.header.stamp, stamp)
        value.transform.rotation.w = 1.
        return value

    def emit_quality(self, session=None):
        session = session or self.active_session
        self.sequences[session] += 1
        payload = quality_payload(session, self.sessions[session], self.sequences[session],
                                  self.ros_now(), valid=not self.bad_quality)
        self.quality_pub.publish(self.String(data=json.dumps(payload, allow_nan=False)))

    def emit(self):
        stamp = self.ros_now()-.03
        self.tf.sendTransform(self.transform('camera_init', 'body', stamp))
        scan = self.LaserScan()
        scan.header.frame_id = 'base_link'
        self.stamp(scan.header.stamp, stamp)
        scan.angle_min, scan.angle_max = -math.pi, math.pi-math.pi/90.
        scan.angle_increment, scan.scan_time = math.pi/90., .1
        scan.range_min, scan.range_max, scan.ranges = .05, 8., [2.]*180
        self.emit_quality()
        self.scan_pub.publish(scan)
        self.control_pub.publish(self.Bool(data=self.control_active))
        self.motion_pub.publish(self.String(data=json.dumps(dict(execute=self.execute))))

    def tick(self, feed=None):
        if time.monotonic() >= self.deadline:
            raise TimeoutError('Acceptance exceeded --timeout')
        for process in self.processes:
            if process.poll() is not None:
                raise RuntimeError('Real node exited with status ' + str(process.returncode))
        enabled = self.feed if feed is None else feed
        if enabled and time.monotonic() >= self.next_emit:
            self.emit()
            self.next_emit = time.monotonic()+.1
        self.rclpy.spin_once(self.node, timeout_sec=.02)

    def spin_for(self, duration, *, feed=None):
        until = time.monotonic()+duration
        while time.monotonic() < until:
            self.tick(feed)

    def wait(self, predicate, label, *, feed=None, timeout=12.):
        until = min(self.deadline, time.monotonic()+timeout)
        while time.monotonic() < until:
            self.tick(feed)
            if predicate():
                return
        raise AssertionError('Timed out: ' + label)

    def require(self, condition, message):
        if not condition:
            raise AssertionError(message)

    def phase(self, name, action):
        began = time.monotonic()
        action()
        self.report['checks'].append(dict(name=name, result='PASS', elapsed_s=time.monotonic()-began,
            navigation_session_id=self.latest.get('planner', {}).get('navigation_session_id'),
            localization_session_id=self.latest.get('health', {}).get('localization', {}).get('localization_session_id')))

    def local_ready(self):
        return self.latest.get('health', {}).get('localization', {}).get('ready') is True

    def acknowledged(self, session):
        planner = self.latest.get('planner', {})
        return (planner.get('session_acknowledged') is True
                and planner.get('localization_session_id') == session and self.local_ready())

    def request_reset(self):
        self.wait(self.reset_client.service_is_ready, 'reset service discovery')
        future = self.reset_client.call_async(self.Trigger.Request())
        self.wait(future.done, 'reset Trigger response')
        return future.result()

    def start(self):
        # No observations or fake control state are sent while checking isolation.
        self.spin_for(1.5, feed=False)
        others = [(name, namespace) for name, namespace in self.node.get_node_names_and_namespaces()
                  if name != self.name]
        self.require(not others, 'Selected test domain already has nodes: ' + repr(others))
        self.report['domain_preflight'] = 'empty'
        for index, command in enumerate(child_commands()):
            log_path = self.args.report.with_name(self.args.report.stem + '.node%d.log' % index)
            handle = log_path.open('w', encoding='utf-8')
            self.logs.append(handle)
            process = subprocess.Popen(command, env=self.environment, stdout=handle,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            self.processes.append(process)
            self.report['children'].append(dict(pid=process.pid, command=command, log=str(log_path)))
        self.wait(lambda: self.quality_pub.get_subscription_count() >= 2
                  and self.scan_pub.get_subscription_count() >= 2 and 'health' in self.latest,
                  'real planner/output subscriptions', feed=False)
        self.static_tf.sendTransform([self.transform('camera_init', 'odom', self.ros_now()),
                                      self.transform('body', 'base_link', self.ros_now())])
        self.spin_for(.15, feed=False)

    def startup(self):
        for _ in range(2):
            self.emit()
            self.spin_for(.12, feed=False)
        self.require(not self.local_ready(), 'Output accepted fewer than three corrected frames')
        self.require(self.latest.get('planner', {}).get('session_acknowledged') is not True,
                     'Planner acknowledged before three corrected frames')
        self.wait(lambda: self.acknowledged(self.session_a), 'initial three-frame session acknowledgement')
        self.nav_a = self.latest['planner']['navigation_session_id']

    def outage(self):
        self.bad_quality = True
        self.wait(lambda: self.latest.get('health', {}).get('localization', {}).get('reason')
                  == 'acceptance_transient_outage' and invalid_zero(self.latest.get('intent')),
                  'ordinary quality fault yields zero intent')
        self.bad_quality = False
        for _ in range(2):
            self.emit()
            self.spin_for(.12, feed=False)
        self.require(not self.local_ready(), 'Ordinary fault recovered before three new corrected frames')
        self.wait(lambda: self.acknowledged(self.session_a), 'same-session corrected recovery')
        self.require(self.latest['planner']['navigation_session_id'] == self.nav_a,
                     'Ordinary quality outage replaced navigation mission')

    def new_session(self):
        self.active_session = 'acceptance-b-' + uuid.uuid4().hex
        self.session_b = self.active_session
        self.sessions[self.session_b] = self.ros_now()-.01
        self.sequences[self.session_b] = 0
        self.wait(lambda: self.latest.get('health', {}).get('localization', {}).get('pending_session')
                  is not None and invalid_zero(self.latest.get('intent')), 'new session blocks without reset')
        self.spin_for(.35)
        self.require(not self.local_ready(), 'New session silently recovered without explicit reset')

    def blocked_reset(self, control, execute):
        self.control_active, self.execute = control, execute
        self.spin_for(.25)
        response = self.request_reset()
        self.require(response.success is False, 'Reset accepted while fake control/execute state active')
        self.require(self.latest['planner']['navigation_session_id'] == self.nav_a,
                     'Refused reset changed mission')

    def reset(self):
        self.control_active = self.execute = False
        self.spin_for(.25)
        response = self.request_reset()
        self.require(response.success is True, 'Explicit reset failed: ' + response.message)
        self.wait(lambda: self.acknowledged(self.session_b)
                  and self.latest.get('health', {}).get('scan', {}).get('ready') is True,
                  'new mission and B recovery after reset')
        self.nav_b = self.latest['planner']['navigation_session_id']
        self.require(self.nav_b != self.nav_a, 'Reset reused the previous navigation ID')
        self.require(self.latest['health']['localization']['good_frames'] >= 3,
                     'New estimator session recovered before three corrected frames')

    def retired_packet(self):
        self.emit_quality(self.session_a)
        self.spin_for(.08, feed=False)
        self.require(self.local_ready(), 'A retired packet revoked the healthy B lease')
        self.require(self.latest['planner']['navigation_session_id'] == self.nav_b,
                     'Retired A packet revived old mission')
        self.require(self.latest['health']['localization']['retired_packet_count'] >= 1,
                     'Retired quality packet was not observed')
        self.active_session = self.session_a
        self.spin_for(.75)
        self.require(invalid_zero(self.latest.get('intent')), 'Retired A packets renewed B lease')
        self.require(not self.local_ready(), 'Retired A packets revived localization readiness')
        self.active_session = self.session_b
        self.wait(lambda: self.acknowledged(self.session_b), 'B recovery after retired-only traffic')

    def stopped_inputs(self):
        self.feed = False
        self.spin_for(1.1)
        self.require(invalid_zero(self.latest.get('intent')), 'Stopped inputs did not yield invalid zero')
        self.require(not self.local_ready(), 'Stopped quality retained readiness')
        self.require(self.latest.get('health', {}).get('scan', {}).get('ready') is False,
                     'Stopped scans retained readiness')

    def run(self):
        self.phase('isolated_domain_and_real_nodes', self.start)
        self.phase('startup_three_corrected_frames', self.startup)
        self.phase('transient_fault_same_mission_recovery', self.outage)
        self.phase('new_localization_requires_explicit_reset', self.new_session)
        self.phase('control_active_refuses_reset', lambda: self.blocked_reset(True, False))
        self.phase('execute_heartbeat_refuses_reset', lambda: self.blocked_reset(False, True))
        self.phase('explicit_reset_new_navigation_and_B_ack', self.reset)
        self.phase('retired_packets_cannot_revoke_or_renew_B', self.retired_packet)
        self.phase('all_stopped_inputs_invalid_zero', self.stopped_inputs)

    def close(self):
        # Signal only process groups created by this harness. Never pkill ROS.
        for process in self.processes:
            for sig, wait_s in ((signal.SIGINT, 5.), (signal.SIGTERM, 2.), (signal.SIGKILL, 2.)):
                try:
                    os.killpg(process.pid, 0)
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    break
                until = time.monotonic()+wait_s
                while time.monotonic() < until:
                    process.poll()  # Reap the leader; descendants may still occupy the group.
                    try:
                        os.killpg(process.pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(.05)
            process.poll()
        for handle in self.logs:
            handle.close()
        self.report['latest'] = self.latest
        self.report['received_counts'] = self.counts
        self.node.destroy_node()
        if self.rclpy.ok():
            self.rclpy.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain', type=int, default=86)
    parser.add_argument('--timeout', type=float, default=120.)
    parser.add_argument('--report', type=Path, default=Path('ros_session_acceptance.json'))
    args = parser.parse_args(argv)
    isolated_environment(args.domain)
    if not math.isfinite(args.timeout) or args.timeout < 15:
        parser.error('--timeout must be at least 15 seconds')
    args.report = args.report.resolve()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = dict(schema='navi-ros-session-acceptance-v1', result='FAIL', ros_executed=False,
                  started_utc=datetime.now(timezone.utc).isoformat(), domain=args.domain,
                  localhost_only=True, checks=[], children=[],
                  scope='Synthetic ROS transport/session regression; no hardware localization or motion validation')
    harness = None
    began = time.monotonic()
    try:
        harness = RosAcceptance(args, report)
        harness.run()
        report['result'] = 'PASS'
    except (Exception, KeyboardInterrupt) as exc:
        report['error'] = str(exc)
        report['traceback'] = traceback.format_exc()
    finally:
        if harness is not None:
            try:
                harness.close()
            except Exception as exc:
                report['result'] = 'FAIL'
                report['cleanup_error'] = str(exc)
        report['elapsed_s'] = time.monotonic()-began
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(result=report['result'], ros_executed=report['ros_executed'], report=str(args.report))))
    return 0 if report['result'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
