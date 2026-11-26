"""Execute the actual ROS adapter callbacks with transport-only doubles."""
import ast
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import IntentEngine, pose_from_transform, public_intent_record
from navi_intent_ros.scan_validity import ScanValidityGate
from navi_intent_ros.lio_quality import LioQualityGate
from navi_intent_ros.health import build_health

HEALTH_PUBLISH_PERIOD_S = 0.5


def planner_session_fields(decision_id=1):
    return dict(navigation_session_id='nav-test', localization_session_id='lio-test',
                localization_session_started_s=0., session_acknowledged=True,
                decision_id=decision_id)


def quality_json(stamp, sequence, **changes):
    payload = dict(schema='fastlio-quality-v1', sequence=sequence, stamp_s=stamp,
                   localization_session_id='lio-test', session_started_s=0.,
                   source_stamp_s=stamp, valid=True, corrected=True, reason='lidar_corrected',
                   global_frame='camera_init', body_frame='body', effective_points=100,
                   downsampled_points=200, match_ratio=.5, mean_residual_m=.01,
                   pose_information_ratio=.01)
    payload.update(changes)
    return json.dumps(payload)


class TfMissing(Exception):
    pass


def twist():
    return NS(header=NS(stamp=None, frame_id=''),
              twist=NS(linear=NS(x=0., y=0., z=0.), angular=NS(x=0., y=0., z=0.)))


class CallbackTests(unittest.TestCase):
    def setUp(self):
        source = ROOT / 'src/navi_intent_ros/navi_intent_ros/intent_node.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'IntentNode')
        methods = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name != '__init__']
        scope = dict(json=json, math=math, time=time, build_health=build_health,
                     HEALTH_PUBLISH_PERIOD_S=HEALTH_PUBLISH_PERIOD_S,
                     Time=lambda: None, TransformException=TfMissing,
                     pose_from_transform=pose_from_transform, public_intent_record=public_intent_record,
                     TwistStamped=twist, String=NS)
        exec(compile(ast.Module(body=methods, type_ignores=[]), '<actual output callbacks>', 'exec'), scope)
        cls = type('ActualCallbacks', (), {method.name: scope[method.name] for method in methods})
        self.node = cls()
        self.node.engine = IntentEngine()
        self.node.scan_gate = ScanValidityGate()
        self.node.lio_quality_gate = LioQualityGate()
        self.node.last_reason = None
        self.ns = 100_100_000_000
        self.messages, self.twists, self.health = [], [], []
        self.node.publisher = NS(publish=self.messages.append)
        self.node.twist_publisher = NS(publish=self.twists.append)
        self.node.health_publisher = NS(publish=self.health.append)
        self.node.get_logger = lambda: NS(info=lambda message: None)
        self.node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=self.ns,
            to_msg=lambda: NS(sec=self.ns//1_000_000_000, nanosec=self.ns%1_000_000_000)))
        self.node.tf_buffer = NS(lookup_transform=lambda *args: NS(
            header=NS(stamp=NS(sec=100, nanosec=0)),
            transform=NS(translation=NS(x=0., y=0.), rotation=NS(x=0., y=0., z=0., w=1.))))
        for stamp in (99_900_000_000, 100_000_000_000, 100_100_000_000):
            self.node.on_scan(NS(header=NS(frame_id='base_link', stamp=NS(
                sec=stamp//1_000_000_000, nanosec=stamp%1_000_000_000)),
                range_min=.05, range_max=8., angle_min=-1., angle_increment=.01,
                ranges=[1.] * 16))
        for sequence, stamp in enumerate((99.9, 100., 100.1), 1):
            self.node.on_lio_quality(NS(data=quality_json(stamp, sequence)))

    def receive_plan(self):
        self.node.on_status(NS(data=json.dumps(dict(state='track', should_stop=False,
            reason='test', scan_stamp_s=100., global_frame='odom', base_frame='base_link',
            waypoint_xy=[1., 1.], **planner_session_fields()))))

    def test_atomic_json_and_twist_share_timestamp_and_velocity(self):
        self.receive_plan()
        self.node.publish_intent()
        out, velocity = json.loads(self.messages[-1].data), self.twists[-1]
        self.assertTrue(out['valid'])
        self.assertAlmostEqual(out['relative_direction_deg'], 45.)
        self.assertAlmostEqual(out['stamp_s'], velocity.header.stamp.sec+velocity.header.stamp.nanosec*1e-9)
        self.assertEqual(out['frame_id'], velocity.header.frame_id)
        self.assertEqual(out['vx_mps'], velocity.twist.linear.x)
        self.assertEqual(out['wz_rps'], velocity.twist.angular.z)

    def test_pause_service_publishes_zero_immediately_and_resume_recomputes(self):
        self.receive_plan()
        response = self.node.on_pause(NS(data=True), NS(success=False, message=''))
        self.assertTrue(response.success)
        out = json.loads(self.messages[-1].data)
        self.assertFalse(out['valid'])
        self.assertTrue(out['paused'])
        self.assertEqual(self.twists[-1].twist.angular.z, 0.)
        self.node.on_pause(NS(data=False), NS(success=False, message=''))
        self.assertTrue(json.loads(self.messages[-1].data)['valid'])

    def test_tf_loss_and_malformed_status_do_not_publish_previous_velocity(self):
        self.receive_plan()
        self.node.publish_intent()
        def no_tf(*args):
            raise TfMissing()
        self.node.tf_buffer.lookup_transform = no_tf
        self.node.publish_intent()
        self.assertEqual(json.loads(self.messages[-1].data)['reason'], 'waiting_for_valid_tf')
        self.assertEqual(self.twists[-1].twist.linear.x, 0.)
        self.node.on_status(NS(data='broken json'))
        self.node.publish_intent()
        self.assertEqual(json.loads(self.messages[-1].data)['reason'], 'malformed_planner_json')

    def test_large_health_record_is_throttled_but_state_change_is_immediate(self):
        self.receive_plan()
        start = time.monotonic()+1.
        with patch.object(time, 'monotonic', return_value=start):
            self.node.publish_intent()
        self.assertEqual(len(self.health), 1)
        with patch.object(time, 'monotonic', return_value=start+.05):
            self.node.publish_intent()
        self.assertEqual(len(self.health), 1)
        self.node.engine.paused = True
        with patch.object(time, 'monotonic', return_value=start+.10):
            self.node.publish_intent()
        self.assertEqual(len(self.health), 2)
        with patch.object(time, 'monotonic',
                          return_value=start+.10+HEALTH_PUBLISH_PERIOD_S):
            self.node.publish_intent()
        self.assertEqual(len(self.health), 3)


if __name__ == '__main__':
    unittest.main()
