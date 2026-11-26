#!/usr/bin/env python3
"""Read /navi/intent and print it; never publishes robot commands."""

import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String


def finite_number(payload, key):
    value = payload[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(key + ' must be a number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(key + ' must be finite')
    return value


class IntentReader(Node):
    def __init__(self):
        super().__init__('navi_intent_reader')
        qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self.subscription = self.create_subscription(String, '/navi/intent', self.on_intent, qos)
        self.get_logger().info('Reading /navi/intent only; no command publisher is created.')

    def on_intent(self, message):
        try:
            data = json.loads(message.data)
            if not isinstance(data, dict) or data.get('schema') != 'navi-intent-v1':
                raise ValueError('unsupported intent schema')
            if data.get('frame_id') != 'base_link' or data.get('actuation_enabled') is not False:
                raise ValueError('unexpected frame or actuation flag')
            if type(data.get('valid')) is not bool:
                raise ValueError('valid must be a boolean')
            if not data['valid']:
                self.get_logger().info(
                    'valid=false paused=%s reason=%s' % (data.get('paused'), data.get('reason'))
                )
                return
            # Direction describes the target bearing, not the velocity vector.
            direction = finite_number(data, 'relative_direction_deg')
            distance = finite_number(data, 'target_distance_m')
            vx = finite_number(data, 'vx_mps')
            vy = finite_number(data, 'vy_mps')
            wz = finite_number(data, 'wz_rps')
            self.get_logger().info(
                'valid=true target_bearing=%+.1f deg distance=%.2f m '
                'vx=%.3f m/s vy=%.3f m/s wz=%+.3f rad/s'
                % (direction, distance, vx, vy, wz)
            )
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            self.get_logger().warning('Ignored malformed intent: ' + str(error))


def main(args=None):
    rclpy.init(args=args)
    node = IntentReader()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
