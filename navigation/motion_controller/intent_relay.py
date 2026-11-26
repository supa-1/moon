#!/usr/bin/env python3
"""System-Python ROS node forwarding /navi/intent JSON to localhost UDP."""
import socket
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from autonomy_config import INTENT_HOST, INTENT_PORT


class IntentRelay(Node):
    def __init__(self):
        super().__init__("navi_intent_udp_relay")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.target = (INTENT_HOST, INTENT_PORT)
        self.create_subscription(String, "/navi/intent", self.on_intent, 1)
        self.get_logger().info(f"Forwarding /navi/intent to udp://{INTENT_HOST}:{INTENT_PORT}")

    def on_intent(self, message):
        payload = message.data.encode("utf-8")
        if len(payload) <= 65507:
            self.sock.sendto(payload, self.target)

    def destroy_node(self):
        self.sock.close()
        return super().destroy_node()


def main():
    rclpy.init()
    node = IntentRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
