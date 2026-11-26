"""Pure protocol/fake-socket tests. No ROS runtime, UDP binding or SDK calls."""
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_relay import (RelayProtocol, decode_object, drain_status_socket,
                          encode_packet, MAX_STATUS_PACKETS_PER_TICK)
import motion_relay


def intent(**changes):
    data = dict(schema="navi-intent-v1", frame_id="base_link", valid=True,
                paused=False, stamp_s=100.0, vx_mps=0.05, vy_mps=0., wz_rps=-.1)
    data.update(changes)
    return json.dumps(data)


def status(**changes):
    data = dict(schema="motion-status-v1", session="one", control_active=True,
                reason="tracking", sdk_connected=True)
    data.update(changes)
    return json.dumps(data)


class RelayProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = RelayProtocol("one")

    def test_initially_rejects_intent_and_publishes_inactive(self):
        envelope = self.protocol.intent_envelope(intent())
        self.assertIsNone(envelope["intent"])
        self.assertEqual(envelope["publisher_count"], 0)
        self.assertFalse(self.protocol.status_snapshot(10.)["control_active"])

    def test_unique_publisher_preserves_same_message_and_signed_velocity(self):
        raw = intent(vx_mps=-.1, wz_rps=.1)
        envelope = self.protocol.intent_envelope(raw, 1)
        self.assertEqual(envelope, dict(schema="motion-relay-v1", session="one",
                                       publisher_count=1, intent=json.loads(raw)))
        self.assertEqual(decode_object(encode_packet(envelope)), envelope)

    def test_duplicate_publisher_revokes_forwarding_without_old_intent_replay(self):
        self.assertIsNotNone(self.protocol.intent_envelope(intent(), 1)["intent"])
        self.assertIsNone(self.protocol.intent_envelope(intent(), 2)["intent"])
        self.assertIsNone(self.protocol.intent_envelope(intent(), 0)["intent"])
        self.protocol.set_publisher_count(1)
        # Returning to one publisher does not synthesize a previously cached intent.
        self.assertFalse(hasattr(self.protocol, "_last_intent"))
        current = self.protocol.intent_envelope(intent(valid=False, reason="map_wait"))
        self.assertIs(current["intent"]["valid"], False)
        self.assertEqual(current["intent"]["reason"], "map_wait")

    def test_malformed_nonobject_nonfinite_and_nonbool_intents_are_invalid(self):
        for payload in ("oops", "[]", "null", intent(valid="true"), intent(paused=1),
                        intent(vx_mps=float("nan")), intent(stamp_s=float("inf")),
                        intent().replace('"stamp_s": 100.0', '"stamp_s": 1e999')):
            with self.subTest(payload=payload):
                envelope = self.protocol.intent_envelope(payload, 1)
                self.assertIsNone(envelope["intent"])
                self.assertEqual(envelope["reason"], "invalid_intent_json")

    def test_only_explicit_current_session_parent_true_activates(self):
        for payload in (status(session="other"), status(schema="other"),
                        status(control_active=1), status(control_active="true"),
                        status(control_active=None), status(extra=float("nan"))):
            with self.subTest(payload=payload):
                self.assertFalse(self.protocol.receive_status(payload, 10.))
                self.assertFalse(self.protocol.status_snapshot(10.)["control_active"])
        self.assertTrue(self.protocol.receive_status(status(), 10.))
        self.assertTrue(self.protocol.status_snapshot(10.1)["control_active"])
        self.assertTrue(self.protocol.receive_status(status(control_active=False), 10.2))
        self.assertFalse(self.protocol.status_snapshot(10.21)["control_active"])

    def test_rejected_packets_cannot_extend_parent_status_timeout(self):
        self.protocol.receive_status(status(), 10.)
        self.protocol.receive_status(status(session="other"), 10.3)
        self.protocol.receive_status(status(control_active="true"), 10.34)
        snapshot = self.protocol.status_snapshot(10.351)
        self.assertFalse(snapshot["control_active"])
        self.assertEqual(snapshot["reason"], "controller_status_timeout")
        self.assertAlmostEqual(snapshot["relay_controller_age_s"], .351)
        self.assertTrue(snapshot["sdk_connected"])

    def test_status_never_becomes_true_without_status_and_shutdown_is_permanent(self):
        self.protocol.set_publisher_count(1)
        self.assertFalse(self.protocol.status_snapshot(100.)["control_active"])
        self.protocol.receive_status(status(), 100.)
        self.protocol.stop()
        self.assertFalse(self.protocol.status_snapshot(100.1)["control_active"])
        self.assertEqual(self.protocol.status_snapshot(100.1)["reason"], "relay_shutdown")
        self.assertFalse(self.protocol.receive_status(status(), 100.2))
        self.assertIsNone(self.protocol.intent_envelope(intent())["intent"])

    def test_invalid_monotonic_clock_stops_active_status(self):
        self.protocol.receive_status(status(), 10.)
        for now in (9., float("nan"), float("inf")):
            with self.subTest(now=now):
                self.assertFalse(self.protocol.status_snapshot(now)["control_active"])
                encode_packet(self.protocol.status_snapshot(now))

    def test_validation_of_session_and_graph_count(self):
        for session in ("", " ", None, "x" * 257):
            with self.subTest(session=session), self.assertRaises(ValueError):
                RelayProtocol(session)
        for count in (-1, True, "1", 1.0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.protocol.set_publisher_count(count)

    def test_status_reader_is_bounded_and_rejects_nonlocal_packets(self):
        class FloodSocket:
            calls = 0

            def recvfrom(self, _size):
                self.calls += 1
                peer = "10.21.20.1" if self.calls % 2 else "127.0.0.1"
                return status().encode(), (peer, 12345)

        fake = FloodSocket()
        accepted = drain_status_socket(fake, self.protocol, 10.)
        self.assertEqual(fake.calls, MAX_STATUS_PACKETS_PER_TICK)
        self.assertEqual(accepted, MAX_STATUS_PACKETS_PER_TICK // 2)

    def test_status_reader_latest_local_valid_packet_wins(self):
        class FakeSocket:
            packets = [status(control_active=True), status(session="other"),
                       status(control_active=False, reason="stopping")]

            def recvfrom(self, _size):
                if not self.packets:
                    raise BlockingIOError()
                return self.packets.pop(0).encode(), ("127.0.0.1", 12345)

        self.assertEqual(drain_status_socket(FakeSocket(), self.protocol, 10.), 2)
        self.assertEqual(self.protocol.status_snapshot(10.)["reason"], "stopping")
        self.assertFalse(self.protocol.status_snapshot(10.)["control_active"])


class RelayNodeTests(unittest.TestCase):
    """Exercise the node wiring using fake ROS modules and unopened sockets."""

    def fake_runtime(self, *, fail_bind=False):
        class FakeSocket:
            def __init__(self):
                self.closed = False
                self.sent = []
                self.packets = []
                self.bound = None

            def bind(self, address):
                if fail_bind:
                    raise OSError("address already in use")
                self.bound = address

            def setblocking(self, value):
                self.blocking = value

            def sendto(self, payload, target):
                self.sent.append((decode_object(payload), target))

            def recvfrom(self, _size):
                if not self.packets:
                    raise BlockingIOError()
                return self.packets.pop(0), ("127.0.0.1", 12345)

            def close(self):
                self.closed = True

        class FakeNode:
            def __init__(self, name):
                self.name = name
                self.graph_count = 0
                self.publishers = {}
                self.subscriptions = {}
                self.destroyed = False

            def count_publishers(self, topic):
                assert topic == "/navi/intent"
                return self.graph_count

            def create_publisher(self, _message_type, topic, qos):
                messages = []
                publisher = SimpleNamespace(messages=messages, publish=messages.append, qos=qos)
                self.publishers[topic] = publisher
                return publisher

            def create_subscription(self, _message_type, topic, callback, qos):
                self.subscriptions[topic] = SimpleNamespace(callback=callback, qos=qos)
                return self.subscriptions[topic]

            def create_timer(self, period, callback):
                self.timer_period = period
                return callback

            def get_logger(self):
                return SimpleNamespace(info=lambda _message: None)

            def destroy_node(self):
                self.destroyed = True
                return True

        modules = {name: ModuleType(name) for name in
                   ("rclpy", "rclpy.node", "rclpy.qos", "std_msgs", "std_msgs.msg")}
        modules["rclpy.node"].Node = FakeNode
        qos = modules["rclpy.qos"]
        qos.QoSProfile = lambda **values: SimpleNamespace(**values)
        qos.HistoryPolicy = SimpleNamespace(KEEP_LAST="keep_last")
        qos.ReliabilityPolicy = SimpleNamespace(BEST_EFFORT="best_effort", RELIABLE="reliable")
        qos.DurabilityPolicy = SimpleNamespace(VOLATILE="volatile", TRANSIENT_LOCAL="transient")
        modules["std_msgs.msg"].Bool = SimpleNamespace
        modules["std_msgs.msg"].String = SimpleNamespace
        channels = [FakeSocket(), FakeSocket()]
        return modules, channels

    def test_ros_wiring_graph_rejection_status_timeout_and_exit(self):
        modules, channels = self.fake_runtime()
        clock = SimpleNamespace(now=10.)
        with patch.dict(sys.modules, modules), \
                patch.object(motion_relay.socket, "socket", side_effect=channels), \
                patch.object(motion_relay.time, "monotonic", side_effect=lambda: clock.now):
            node = motion_relay.make_relay_node("one", 28741, 28742)
            tx, rx = channels
            self.assertEqual(node.name, "navi_external_motion_relay")
            self.assertEqual(rx.bound, ("127.0.0.1", 28742))
            self.assertFalse(rx.blocking)
            # FakeSocket intentionally has no setsockopt; initialization cannot enable reuse.
            self.assertEqual(node.timer_period, .1)
            active = node.publishers["/navi/planner/control_active"]
            self.assertFalse(active.messages[-1].data)
            self.assertEqual(active.qos.reliability, "reliable")
            self.assertEqual(active.qos.durability, "transient")
            self.assertEqual(active.qos.depth, 1)
            self.assertEqual(node.subscriptions["/navi/intent"].qos.reliability, "best_effort")
            node.on_intent(SimpleNamespace(data=intent()))
            self.assertIsNone(tx.sent[-1][0]["intent"])
            node.graph_count = 1
            rx.packets.append(status().encode())
            node.on_timer()
            self.assertTrue(active.messages[-1].data)
            node.on_intent(SimpleNamespace(data=intent()))
            self.assertEqual(tx.sent[-1][0]["intent"]["vx_mps"], .05)
            self.assertEqual(tx.sent[-1][1], ("127.0.0.1", 28741))
            node.graph_count = 2
            node.on_timer()
            self.assertIsNone(tx.sent[-1][0]["intent"])
            self.assertEqual(tx.sent[-1][0]["publisher_count"], 2)
            clock.now = 10.36
            node.on_timer()
            self.assertFalse(active.messages[-1].data)
            published = json.loads(node.publishers["/navi/motion/status"].messages[-1].data)
            self.assertEqual(published["reason"], "controller_status_timeout")
            node.destroy_node()
            self.assertFalse(active.messages[-1].data)
            self.assertEqual(tx.sent[-1][0]["reason"], "relay_shutdown")
            self.assertTrue(tx.closed and rx.closed and node.destroyed)

    def test_busy_status_port_fails_instead_of_sharing_receiver(self):
        modules, channels = self.fake_runtime(fail_bind=True)
        with patch.dict(sys.modules, modules), \
                patch.object(motion_relay.socket, "socket", side_effect=channels):
            with self.assertRaisesRegex(OSError, "address already in use"):
                motion_relay.make_relay_node("one", 28741, 28742)
        self.assertTrue(all(channel.closed for channel in channels))


if __name__ == "__main__":
    unittest.main()
