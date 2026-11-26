#!/usr/bin/env python3
"""Explicit new-mission reset. No SDK enable or motion command is emitted."""
import json
import time


def main():
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    rclpy.init(args=[])
    node = rclpy.create_node('navi_explicit_new_mission')
    statuses = []
    def receive(msg):
        try: statuses.append(json.loads(msg.data))
        except (ValueError, TypeError): pass
    sub = node.create_subscription(String, '/navi/motion/status', receive,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    try:
        end = time.monotonic()+2.
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.1)
        # An execute process can re-arm automatically after fresh intents. It
        # must be stopped even when it currently reports control_active=false.
        if node.count_publishers('/navi/motion/status') and (not statuses or
                any(not isinstance(s, dict) or s.get('execute') is not False for s in statuses)):
            print('REFUSED: stop the executing motion-controller terminal before resetting the navigation mission.')
            return 2
        client = node.create_client(Trigger, '/navi/planner/reset_session')
        if not client.wait_for_service(timeout_sec=5.):
            print('No reset service. Start this release of navigation first.')
            return 2
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=20.)
        if not future.done() or future.result() is None:
            print('Reset response timed out. Inspect /navi/health before retrying; outcome is not confirmed.')
            return 2
        result = future.result()
        print(json.dumps({'success': result.success, 'message': result.message}))
        return 0 if result.success else 2
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
