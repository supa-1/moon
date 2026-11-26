"""Independent read-only ROS diagnostic recorder; never publishes commands."""
import hashlib
import math
from pathlib import Path
import platform
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Bool, String
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry

from .debug_log import DebugCollector, DebugWriter


def stamp_seconds(stamp):
    return float(stamp.sec)+float(stamp.nanosec)*1.e-9


def finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


class DebugRecorderNode(Node):
    def __init__(self):
        super().__init__('navi_debug_recorder')
        defaults = dict(debug_directory='~/.ros/navi_debug', debug_max_bytes=10485760,
                        debug_keep_files=10, debug_queue_size=1024,
                        debug_params_file='', debug_task_mode='course',
                        debug_intent_topic='/navi/intent', debug_status_topic='/navi/planner/status',
                        debug_scan_topic='/navi/scan', debug_odometry_topic='/Odometry',
                        debug_localization_status_topic='/fast_lio/localization_status',
                        debug_motion_status_topic='/navi/motion/status',
                        debug_control_topic='/navi/planner/control_active',
                        debug_return_topic='/navi/planner/return_home',
                        debug_stop_topic='/navi/planner/external_stop')
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        values = {key: self.get_parameter(key).value for key in defaults}
        self.writer = DebugWriter.new_session(values['debug_directory'],
            max_bytes=int(values['debug_max_bytes']), keep_files=int(values['debug_keep_files']),
            queue_size=int(values['debug_queue_size']))
        self.collector = DebugCollector(self.writer)
        self._last_warning = None
        metadata = dict(parameters=values, python=sys.version, platform=platform.platform(),
                        note='read-only observer; velocities are advice, not actuator feedback')
        path = Path(values['debug_params_file']).expanduser()
        if values['debug_params_file']:
            try:
                data = path.read_bytes()
                metadata['config_sha256'] = hashlib.sha256(data).hexdigest()
                metadata['config_text'] = data.decode('utf-8')
            except (OSError, UnicodeError) as exc:
                metadata['config_error'] = str(exc)
        self.collector.emit('session_start', metadata, self.ros_seconds())
        self.create_subscription(String, values['debug_intent_topic'], self.on_intent, 100)
        self.create_subscription(String, values['debug_status_topic'], self.on_status, 50)
        self.create_subscription(LaserScan, values['debug_scan_topic'], self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, values['debug_odometry_topic'], self.on_odometry, qos_profile_sensor_data)
        # Independent small JSON stream: estimator failures can stop corrected
        # odometry/clouds while this status continues to explain the failure.
        self.create_subscription(String, values['debug_localization_status_topic'],
                                 self.on_localization_status, qos_profile_sensor_data)
        self.create_subscription(String, values['debug_motion_status_topic'],
                                 self.on_motion_status, qos_profile_sensor_data)
        for channel, key, message_type in (('control_active', 'debug_control_topic', Bool),
                ('return_home', 'debug_return_topic', Bool), ('external_stop', 'debug_stop_topic', String)):
            self.create_subscription(message_type, values[key],
                lambda msg, name=channel: self.collector.command(name, msg.data, self.ros_seconds()), 10)
        self.create_timer(1., self.on_timer)
        self.get_logger().info('Debug logs: '+str(self.writer.directory))

    def ros_seconds(self):
        return self.get_clock().now().nanoseconds*1.e-9

    def on_intent(self, msg):
        self.collector.ingest_json('intent', msg.data, self.ros_seconds())

    def on_status(self, msg):
        self.collector.ingest_json('status', msg.data, self.ros_seconds())

    def on_localization_status(self, msg):
        self.collector.ingest_json('localization_status', msg.data, self.ros_seconds())

    def on_motion_status(self, msg):
        self.collector.ingest_json('motion_status', msg.data, self.ros_seconds())

    def on_scan(self, msg):
        ranges = [float(v) for v in msg.ranges]
        hits = [v for v in ranges if math.isfinite(v) and msg.range_min <= v <= msg.range_max]
        self.collector.observation('scan', dict(stamp_s=stamp_seconds(msg.header.stamp),
            frame_id=msg.header.frame_id, bins=len(ranges), finite_hits=len(hits),
            nan_bins=sum(math.isnan(v) for v in ranges),
            positive_inf_bins=sum(v == math.inf for v in ranges),
            negative_inf_bins=sum(v == -math.inf for v in ranges),
            out_of_range_finite_bins=sum(math.isfinite(v) and not msg.range_min <= v <= msg.range_max for v in ranges),
            nearest_hit_m=min(hits) if hits else None), self.ros_seconds())

    def on_odometry(self, msg):
        p, q, twist = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        self.collector.observation('odometry', dict(stamp_s=stamp_seconds(msg.header.stamp),
            frame_id=msg.header.frame_id, child_frame_id=msg.child_frame_id,
            xyz=[finite(p.x), finite(p.y), finite(p.z)],
            quaternion_xyzw=[finite(q.x), finite(q.y), finite(q.z), finite(q.w)],
            linear_xyz=[finite(twist.linear.x), finite(twist.linear.y), finite(twist.linear.z)],
            angular_xyz=[finite(twist.angular.x), finite(twist.angular.y), finite(twist.angular.z)],
            pose_covariance_diagonal=[finite(msg.pose.covariance[i]) for i in (0, 7, 14, 21, 28, 35)]),
            self.ros_seconds())

    def on_timer(self):
        health = self.collector.heartbeat(self.ros_seconds())
        writer = health['writer']
        warning = (writer['error'], writer['dropped'])
        if warning != self._last_warning and (warning[0] or warning[1]):
            self.get_logger().warning('Debug recorder IO: '+str(writer))
        self._last_warning = warning

    def destroy_node(self):
        self.collector.emit('session_end', dict(writer_before_flush=self.writer.status()), self.ros_seconds())
        if not self.writer.close():
            self.get_logger().warning('Debug log final flush incomplete: '+str(self.writer.status()))
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = DebugRecorderNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
