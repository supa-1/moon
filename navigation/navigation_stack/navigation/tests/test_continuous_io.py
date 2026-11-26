"""Continuous-advice contracts using actual output and takeover callbacks."""
import ast
from collections import OrderedDict
from dataclasses import fields, replace
import json
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace as NS
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose, public_intent_record
from test_output_callbacks import CallbackTests as _Callbacks, quality_json, planner_session_fields

callback_setup = _Callbacks.setUp
del _Callbacks


def decision(goal, **extra):
    result = dict(state='track', reason='test', should_stop=False, scan_stamp_s=100.,
                  global_frame='odom', base_frame='base_link', waypoint_xy=list(goal))
    result.update(extra)
    return result


class ReverseAdviceTests(unittest.TestCase):
    def sample(self, goal, yaw=0.):
        engine = IntentEngine(IntentConfig(goal_tolerance_m=.05, slowdown_distance_m=.25))
        engine.ingest(decision(goal, motion_mode='back_up'), 10.)
        return engine.sample(100., 10., Pose(0., 0., yaw, 100.))

    def test_rear_left_right_curvature_couples_negative_velocity(self):
        for side in (-1., 1.):
            with self.subTest(side=side):
                out = self.sample((-.4, side*.2))
                self.assertTrue(out['valid'])
                self.assertLess(out['vx_mps'], 0.)
                self.assertLess(out['wz_rps']*side, 0.)
                curvature = 2.*out['target_body_y_m']/out['target_distance_m']**2
                self.assertAlmostEqual(out['wz_rps'], curvature*out['vx_mps'])
                self.assertAlmostEqual(out['speed_mps'], abs(out['vx_mps']))

    def test_lateral_or_forward_retreat_target_reorients_without_backing_away(self):
        for goal in ((.4, 0.), (.2, .3), (0., .4), (0., -.4)):
            with self.subTest(goal=goal):
                out = self.sample(goal)
                self.assertTrue(out['valid'])
                self.assertEqual(out['reason'], 'recover_aligning_for_reverse')
                self.assertEqual(out['vx_mps'], 0.)
                self.assertNotEqual(out['wz_rps'], 0.)

    def test_reverse_advice_recomputes_after_external_heading_change(self):
        target = (-.4, 0.)
        self.assertLess(self.sample(target)['vx_mps'], 0.)
        interrupted = self.sample(target, math.pi)
        self.assertEqual(interrupted['vx_mps'], 0.)
        self.assertNotEqual(interrupted['wz_rps'], 0.)

    def test_rear_curved_target_converges_under_kinematic_integration(self):
        engine = IntentEngine(IntentConfig(goal_tolerance_m=.05, slowdown_distance_m=.25))
        target, x, y, yaw = (-.5, .2), 0., 0., 0.
        for step in range(500):
            stamp = 100.+step*.05
            engine.ingest(decision(target, motion_mode='back_up', scan_stamp_s=stamp), stamp)
            out = engine.sample(stamp, stamp, Pose(x, y, yaw, stamp))
            x += out['vx_mps'] * math.cos(yaw) * .05
            y += out['vx_mps'] * math.sin(yaw) * .05
            yaw += out['wz_rps'] * .05
        self.assertLess(math.hypot(target[0]-x, target[1]-y), .06)


class ContinuousOutputTests(unittest.TestCase):
    setUp = callback_setup

    def test_twenty_hz_turn_publication_uses_each_current_pose(self):
        plan = decision((0., 0.), motion_mode='turn_in_place',
                        target_yaw_rad=.15, target_yaw_tolerance_rad=.01, turn_direction=1)
        plan.update(planner_session_fields())
        self.node.on_status(NS(data=json.dumps(plan)))
        for step in range(20):
            yaw = step*.01
            self.ns = 100_100_000_000 + step*50_000_000
            stamp = self.ns
            if step % 2 == 0:
                # A valid turn still requires the independent 10 Hz LiDAR
                # input while the output recomputes from TF at 20 Hz.
                self.node.on_scan(NS(header=NS(frame_id='base_link', stamp=NS(
                    sec=stamp//1_000_000_000, nanosec=stamp%1_000_000_000)),
                    range_min=.05, range_max=8., angle_min=-1., angle_increment=.01,
                    ranges=[1.] * 16))
                if step > 0:
                    self.node.on_lio_quality(NS(data=quality_json(stamp*1e-9, 3+step//2)))
            self.node.tf_buffer.lookup_transform = lambda *args, yaw=yaw, stamp=stamp: NS(
                header=NS(stamp=NS(sec=stamp//1_000_000_000, nanosec=stamp%1_000_000_000)),
                transform=NS(translation=NS(x=0., y=0.), rotation=NS(
                    x=0., y=0., z=math.sin(yaw/2), w=math.cos(yaw/2))))
            self.node.publish_intent()
        records = [json.loads(message.data) for message in self.messages]
        contract = json.loads((ROOT/'tests/fixtures/original_interface_20261004.json').read_text())
        self.assertEqual(len(records), 20)
        self.assertTrue(all(row['valid'] for row in records))
        self.assertTrue(all(list(row) == contract['public_fields'] for row in records))
        self.assertGreater(records[0]['wz_rps'], 0.)
        self.assertLess(records[-1]['wz_rps'], 0.)
        self.assertAlmostEqual(records[-1]['stamp_s']-records[0]['stamp_s'], .95)
        self.assertEqual([r['sequence'] for r in records], list(range(1, 21)))

    def test_original_envelope_for_reversing_and_takeover_reorientation(self):
        for target in ((-.5, .2), (.5, .2)):
            self.node.on_status(NS(data=json.dumps(decision(target, motion_mode='back_up',
                **planner_session_fields(self.node.engine.sequence + 1)))))
            self.node.publish_intent()
            out = json.loads(self.messages[-1].data)
            self.assertEqual(len(out), 26)
            self.assertFalse(out['actuation_enabled'])
            self.assertEqual(out['vx_mps'], self.twists[-1].twist.linear.x)
            self.assertEqual(out['wz_rps'], self.twists[-1].twist.angular.z)
            self.assertAlmostEqual(out['speed_mps'], abs(out['vx_mps']))


class ContinuousWiringTests(unittest.TestCase):
    def test_real_adapter_constructor_selects_each_core_with_original_topics(self):
        # Execute all three real adapter classes; replace only ROS transport.
        # This catches virtual _declare/_load/_reset ordering and mode wiring.
        from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer
        from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
        from navi_intent_core.exploration.progress_archive import ProgressArchive
        from navi_intent_ros.planner_worker import LatestPlannerWorker
        from navi_intent_ros.presentation import LatestPresentationWorker
        from navi_intent_ros.lio_quality import LioQualityConfig, LioQualityGate
        from navi_intent_ros.epoch_tf import EpochTransformBuffer
        import uuid
        for mode in ('course', 'explore'):
            with self.subTest(mode=mode):
                subscriptions = []
                class FakeNode:
                    def __init__(self, name):
                        self.params = dict(continuous_task_mode=mode,
                                           continuous_record_enabled=False,
                                           reset_on_time_jump=False)
                    def declare_parameter(self, key, value):
                        self.params.setdefault(key, value)
                    def get_parameter(self, key):
                        return NS(value=self.params[key])
                    def create_publisher(self, *args):
                        return NS(publish=lambda message: None)
                    def create_subscription(self, kind, topic, callback, *args, **kwargs):
                        subscriptions.append(topic)
                        return NS()
                    def create_timer(self, *args, **kwargs):
                        return NS()
                    def create_service(self, *args, **kwargs):
                        return NS()
                    def get_logger(self):
                        return NS(info=lambda message: None, warning=lambda message: None)
                scope = dict(Node=FakeNode, math=math, time=time, np=np, replace=replace, fields=fields,
                    threading=threading, OrderedDict=OrderedDict, Path=Path, uuid=uuid,
                    LatestPlannerWorker=lambda *args, **kw: LatestPlannerWorker(*args, start=False, **kw),
                    LatestPresentationWorker=lambda *args, **kw: LatestPresentationWorker(*args, start=False, **kw),
                    LioQualityConfig=LioQualityConfig, LioQualityGate=LioQualityGate,
                    EpochTransformBuffer=EpochTransformBuffer,
                    QoSProfile=NS, Duration=NS, Buffer=NS, TransformListener=lambda *args: NS(),
                    DurabilityPolicy=NS(TRANSIENT_LOCAL=1),
                    ReliabilityPolicy=NS(RELIABLE=1, BEST_EFFORT=2),
                    MutuallyExclusiveCallbackGroup=NS, CourseConfig=CourseConfig,
                    CourseExplorer=CourseExplorer, ContinuousConfig=ContinuousConfig,
                    ContinuousExplorer=ContinuousExplorer, ProgressArchive=ProgressArchive)
                for symbol in ('OccupancyGrid', 'PoseStamped', 'String', 'Bool', 'PointStamped', 'LaserScan', 'Trigger'):
                    scope[symbol] = NS
                for filename in ('exploration_node.py', 'course_exploration_node.py',
                                 'continuous_exploration_node.py'):
                    tree = ast.parse((ROOT/'src/navi_intent_ros/navi_intent_ros'/filename).read_text())
                    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef))
                    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
                    module = ast.fix_missing_locations(ast.Module(body=[future, owner], type_ignores=[]))
                    exec(compile(module, filename, 'exec'), scope)
                node = scope['ContinuousExplorationNode']()
                self.assertIsInstance(node._explorer, ContinuousExplorer)
                for field in fields(ContinuousConfig):
                    key = 'continuous_' + field.name
                    self.assertIn(key, node.params)
                    self.assertEqual(getattr(node._explorer.continuous_config, field.name),
                                     node.params[key])
                self.assertEqual(isinstance(node._explorer.base, CourseExplorer), mode == 'course')
                self.assertIn('/navi/planner/control_active', subscriptions)
                self.assertIn('/navi/planner/return_home', subscriptions)
                node._control_active_callback(NS(data=True))
                self.assertFalse(node._explorer.control_active)
                node._worker.run_one()
                self.assertTrue(node._explorer.control_active)
                node._control_active_callback(NS(data=False))
                node._worker.run_one()
                self.assertFalse(node._explorer.control_active)
                node._worker.close()
                node._presentation_worker.close()

    def callbacks(self):
        methods = []
        for file in ('exploration_node.py', 'continuous_exploration_node.py'):
            tree = ast.parse((ROOT/'src/navi_intent_ros/navi_intent_ros'/file).read_text())
            owner = next(n for n in tree.body if isinstance(n, ast.ClassDef))
            methods.extend(n for n in owner.body if isinstance(n, ast.FunctionDef)
                           and n.name in ('_control_active_callback', '_return_home_callback'))
        scope = {}
        exec(compile(ast.Module(body=methods, type_ignores=[]), '<actual continuous callbacks>', 'exec'), scope)
        calls = []
        node = NS(_state_lock=threading.RLock(), _control_active=True,
                  _worker=NS(submit_control=lambda kind, payload: calls.append((kind, payload))))
        return node, calls, scope

    def test_takeover_switch_and_return_request_queue_state_without_touching_core(self):
        node, calls, scope = self.callbacks()
        scope['_control_active_callback'](node, NS(data=False))
        self.assertFalse(node._control_active)
        scope['_return_home_callback'](node, NS(data=False))
        scope['_control_active_callback'](node, NS(data=True))
        scope['_return_home_callback'](node, NS(data=True))
        self.assertEqual(calls, [('control_active', False), ('control_active', True), ('return_home', True)])

    def test_opt_in_profiles_preserve_output_and_real_body_dimensions(self):
        for mode in ('course', 'explore'):
            profile = (ROOT/f'src/navi_intent_ros/config/continuous_{mode}.yaml').read_text()
            self.assertIn('continuous_task_mode: '+mode, profile)
            for setting in ('robot_radius_m: 0.20', 'safety_margin_m: 0.01',
                            'continuous_oriented_footprint_enabled: true',
                            'continuous_footprint_length_m: 0.40',
                            'continuous_footprint_width_m: 0.30',
                            'publish_hz: 20.0', 'intent_topic: /navi/intent',
                            'reset_on_time_jump: false', 'continuous_record_enabled: true'):
                self.assertIn(setting, profile)
            self.assertNotIn('course_adaptive_radius_enabled: true', profile)
            self.assertNotIn('course_recover_enabled: true', profile)
        launch = (ROOT/'src/navi_intent_ros/launch/continuous_navigation.launch.py').read_text()
        self.assertIn("executable='continuous_exploration_node'", launch)
        self.assertIn("executable='intent_node'", launch)
        self.assertNotIn('guarded_intent_node', launch)
        old_launch = (ROOT/'src/navi_intent_ros/launch/course_navigation.launch.py').read_text()
        self.assertNotIn('continuous_exploration_node', old_launch)


if __name__ == '__main__':
    unittest.main()
