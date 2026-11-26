#!/usr/bin/env python3
"""Relay an existing navigation intent to one external motion controller.

This process uses system Python and ROS 2.  It never imports or calls the BPX
SDK, starts a sensor, or starts another navigation stack.  Protocol helpers are
deliberately ROS-independent so they can be tested without a robot.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import time
from typing import Any


RELAY_SCHEMA = "motion-relay-v1"
STATUS_SCHEMA = "motion-status-v1"
MAX_DATAGRAM_BYTES = 65507
MAX_STATUS_PACKETS_PER_TICK = 64
STATUS_TIMEOUT_S = 0.35


def _reject_constant(value: str) -> None:
    raise ValueError(f"nonfinite_json_constant:{value}")


def _check_finite(value: Any) -> None:
    """Reject both JSON NaN constants and overflow such as 1e999."""
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite_json_number")
    if isinstance(value, dict):
        for child in value.values():
            _check_finite(child)
    elif isinstance(value, list):
        for child in value:
            _check_finite(child)


def decode_object(payload: str | bytes) -> dict[str, Any]:
    if not isinstance(payload, (str, bytes)):
        raise ValueError("payload_is_not_text")
    data = json.loads(payload, parse_constant=_reject_constant)
    if not isinstance(data, dict):
        raise ValueError("json_is_not_an_object")
    _check_finite(data)
    return data


def encode_packet(data: dict[str, Any]) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


class RelayProtocol:
    """Session-isolated, latest-state protocol; no cached intent is replayed."""

    def __init__(self, session: str, status_timeout_s: float = STATUS_TIMEOUT_S):
        if not isinstance(session, str) or not session.strip():
            raise ValueError("session_must_be_nonempty")
        if len(session) > 256:
            raise ValueError("session_too_long")
        if not math.isfinite(status_timeout_s) or status_timeout_s <= 0.0:
            raise ValueError("invalid_status_timeout")
        self.session = session
        self.status_timeout_s = float(status_timeout_s)
        self.publisher_count = 0
        self._controller_status: dict[str, Any] | None = None
        self._last_status_receipt: float | None = None
        self._stopped = False

    def set_publisher_count(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("invalid_publisher_count")
        self.publisher_count = count

    def invalid_intent_envelope(self, reason: str) -> dict[str, Any]:
        return {
            "schema": RELAY_SCHEMA,
            "session": self.session,
            "publisher_count": self.publisher_count,
            "intent": None,
            "reason": reason,
        }

    def intent_envelope(self, payload: str | bytes,
                        publisher_count: int | None = None) -> dict[str, Any]:
        if publisher_count is not None:
            self.set_publisher_count(publisher_count)
        if self._stopped:
            return self.invalid_intent_envelope("relay_shutdown")
        if self.publisher_count != 1:
            return self.invalid_intent_envelope("intent_publisher_count_not_one")
        try:
            intent = decode_object(payload)
            # Never turn the strings "false" or "true" into authorization.
            if type(intent.get("valid")) is not bool:
                raise ValueError("intent_valid_is_not_bool")
            if "paused" in intent and type(intent["paused"]) is not bool:
                raise ValueError("intent_paused_is_not_bool")
        except (ValueError, TypeError, UnicodeError, RecursionError):
            return self.invalid_intent_envelope("invalid_intent_json")
        return {
            "schema": RELAY_SCHEMA,
            "session": self.session,
            "publisher_count": 1,
            "intent": intent,
        }

    def receive_status(self, payload: str | bytes, now: float) -> bool:
        """Invalid or foreign packets never refresh an earlier status lease."""
        if self._stopped or not math.isfinite(now):
            return False
        try:
            status = decode_object(payload)
        except (ValueError, TypeError, UnicodeError, RecursionError):
            return False
        if (status.get("schema") != STATUS_SCHEMA or
                status.get("session") != self.session or
                type(status.get("control_active")) is not bool):
            return False
        self._controller_status = status
        self._last_status_receipt = float(now)
        return True

    def status_snapshot(self, now: float) -> dict[str, Any]:
        status = dict(self._controller_status or {
            "schema": STATUS_SCHEMA,
            "session": self.session,
            "control_active": False,
            "reason": "waiting_for_controller_status",
        })
        age = (None if self._last_status_receipt is None else
               now - self._last_status_receipt)
        status["relay_controller_age_s"] = age if age is None or math.isfinite(age) else None
        status["relay_publisher_count"] = self.publisher_count
        if self._stopped:
            status.update(control_active=False, reason="relay_shutdown")
        elif (age is not None and
              (not math.isfinite(age) or age < 0.0 or age > self.status_timeout_s)):
            status.update(control_active=False, reason="controller_status_timeout")
        return status

    def stop(self) -> None:
        self._stopped = True


def drain_status_socket(sock: Any, protocol: RelayProtocol, now: float,
                        max_packets: int = MAX_STATUS_PACKETS_PER_TICK) -> int:
    """Bounded receive pass; only the local, matching session can update state."""
    accepted = 0
    for _ in range(max_packets):
        try:
            payload, peer = sock.recvfrom(MAX_DATAGRAM_BYTES)
        except (BlockingIOError, InterruptedError):
            break
        if not peer or peer[0] != "127.0.0.1":
            continue
        if protocol.receive_status(payload, now):
            accepted += 1
    return accepted


def make_relay_node(session: str, intent_port: int, status_port: int,
                    feedback_odometry: str = "sdk"):
    if feedback_odometry not in ("sdk", "fastlio"):
        raise ValueError("invalid_feedback_odometry")
    # Keep the module's protocol and test imports free of ROS dependencies.
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
    from std_msgs.msg import Bool, String

    class MotionRelay(Node):
        def __init__(self):
            super().__init__("navi_external_motion_relay")
            self.protocol = RelayProtocol(session)
            self._tx = None
            self._rx = None
            self._target = ("127.0.0.1", intent_port)
            self._pose_sampler = None
            self._tf_listener = None
            try:
                self._tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                self._rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                # No SO_REUSEADDR: two relay/controller sessions must not share it.
                self._rx.bind(("127.0.0.1", status_port))
                self._rx.setblocking(False)
                intent_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                       reliability=ReliabilityPolicy.BEST_EFFORT,
                                       durability=DurabilityPolicy.VOLATILE)
                state_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                      reliability=ReliabilityPolicy.RELIABLE,
                                      durability=DurabilityPolicy.TRANSIENT_LOCAL)
                self._state_pub = self.create_publisher(String, "/navi/motion/status", state_qos)
                self._active_pub = self.create_publisher(Bool, "/navi/planner/control_active", state_qos)
                self._intent_sub = self.create_subscription(String, "/navi/intent",
                                                            self.on_intent, intent_qos)
                if feedback_odometry == "fastlio":
                    # Optional only: SDK mode adds no TF dependency/subscription.
                    from rclpy.duration import Duration
                    from rclpy.time import Time
                    from tf2_ros import Buffer, TransformListener
                    from motion_pose import FastLioPoseSampler, QUALITY_TOPIC

                    self._pose_sampler = FastLioPoseSampler()
                    self._quality_topic = QUALITY_TOPIC
                    self._ros_time_type, self._ros_duration_type = Time, Duration
                    self._tf_buffer = Buffer(cache_time=Duration(seconds=2.0))
                    self._tf_listener = TransformListener(self._tf_buffer, self)
                    quality_qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1,
                                            reliability=ReliabilityPolicy.BEST_EFFORT,
                                            durability=DurabilityPolicy.VOLATILE)
                    self._quality_sub = self.create_subscription(
                        String, QUALITY_TOPIC, self.on_quality, quality_qos)
                self._timer = self.create_timer(0.1, self.on_timer)
                self.publish_status(time.monotonic())
                self.get_logger().info(
                    f"External intent relay: UDP {intent_port}, status {status_port}; "
                    "control_active=false until current controller status arrives")
            except Exception:
                for channel in (self._tx, self._rx):
                    if channel is not None:
                        channel.close()
                super().destroy_node()
                raise

        def send_envelope(self, envelope):
            packet = encode_packet(envelope)
            if len(packet) > MAX_DATAGRAM_BYTES:
                packet = encode_packet(self.protocol.invalid_intent_envelope(
                    "intent_udp_payload_too_large"))
            self._tx.sendto(packet, self._target)

        def on_intent(self, message):
            count = self.count_publishers("/navi/intent")
            envelope = self.protocol.intent_envelope(message.data, count)
            if self._pose_sampler is not None:
                envelope["feedback_pose"] = self._pose_sampler.sample(
                    self.lookup_source_pose, self.count_publishers(self._quality_topic),
                    self.get_clock().now().nanoseconds * 1e-9, time.monotonic())
            self.send_envelope(envelope)

        def on_quality(self, message):
            self._pose_sampler.receive_quality(
                message.data, self.count_publishers(self._quality_topic),
                self.get_clock().now().nanoseconds * 1e-9, time.monotonic())

        def lookup_source_pose(self, global_frame, body_frame, source_stamp_s):
            # Time zero means latest in TF. Validated source times are positive,
            # and the zero timeout prevents a TF wait from blocking intent relay.
            # Match FAST-LIO include/common_lib.h get_ros_time(double): floor
            # seconds, then truncate fractional nanoseconds. Multiplying the
            # full epoch first rounds by ~100 ns and may request beyond the
            # newest TF even though this exact source transform is available.
            seconds = math.floor(source_stamp_s)
            nanoseconds = int((source_stamp_s - seconds) * 1e9)
            requested_ns = seconds * 1_000_000_000 + nanoseconds
            if requested_ns <= 0:
                raise ValueError("source_time_would_request_latest_tf")
            requested = self._ros_time_type(nanoseconds=requested_ns)
            result = self._tf_buffer.lookup_transform(
                global_frame, body_frame, requested,
                timeout=self._ros_duration_type(seconds=0.0))
            translation, rotation = result.transform.translation, result.transform.rotation
            return dict(global_frame=result.header.frame_id, body_frame=result.child_frame_id,
                        stamp_s=result.header.stamp.sec + result.header.stamp.nanosec * 1e-9,
                        position=[translation.x, translation.y, translation.z],
                        orientation=[rotation.x, rotation.y, rotation.z, rotation.w])

        def publish_status(self, now):
            status = self.protocol.status_snapshot(now)
            message = String()
            message.data = encode_packet(status).decode("utf-8")
            active = Bool()
            active.data = status["control_active"] is True
            self._state_pub.publish(message)
            self._active_pub.publish(active)

        def on_timer(self):
            now = time.monotonic()
            drain_status_socket(self._rx, self.protocol, now)
            self.protocol.set_publisher_count(self.count_publishers("/navi/intent"))
            if self.protocol.publisher_count != 1:
                self.send_envelope(self.protocol.invalid_intent_envelope(
                    "intent_publisher_count_not_one"))
            self.publish_status(now)

        def destroy_node(self):
            self.protocol.stop()
            try:
                self.send_envelope(self.protocol.invalid_intent_envelope("relay_shutdown"))
                self.publish_status(time.monotonic())
            except Exception:
                # The ROS context may already have received SIGINT; always close UDP.
                pass
            for channel in (self._tx, self._rx):
                if channel is not None:
                    channel.close()
            return super().destroy_node()

    return MotionRelay()


def _port(value: str) -> int:
    number = int(value)
    if not 1 <= number <= 65535:
        raise argparse.ArgumentTypeError("port must be in 1..65535")
    return number


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intent-port", type=_port, default=28741)
    parser.add_argument("--status-port", type=_port, default=28742)
    parser.add_argument("--session", required=True)
    parser.add_argument("--feedback-odometry", choices=("sdk", "fastlio"), default="sdk")
    options = parser.parse_args(argv)
    RelayProtocol(options.session)  # Validate before creating a ROS context or socket.
    if options.intent_port == options.status_port:
        parser.error("intent-port and status-port must differ")
    import rclpy
    rclpy.init(args=[])
    node = None
    try:
        node = make_relay_node(options.session, options.intent_port, options.status_port,
                               options.feedback_odometry)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
