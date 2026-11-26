"""Course node wiring and real inherited public publisher with map guard."""
import ast
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import numpy as np

from test_output_callbacks import CallbackTests as _Callbacks, planner_session_fields
from test_motion_guard import message
from navi_intent_ros.guarded_intent_core import GuardedIntentEngine
from navi_intent_ros.intent_core import IntentConfig, Pose
from navi_intent_ros.motion_guard import MotionGuard
from navi_intent_core.exploration import ExplorerConfig
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer

setup_callbacks = _Callbacks.setUp
del _Callbacks
ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / 'tests/fixtures/original_interface_20261004.json').read_text(encoding='utf-8'))


class CourseOutputTests(unittest.TestCase):
    def setUp(self):
        setup_callbacks(self)
        self.guard = MotionGuard()
        self.node.engine = GuardedIntentEngine(self.node.engine.config, self.guard)

    def plan(self, **changes):
        data = dict(state='track', should_stop=False, reason='course_progress',
            scan_stamp_s=100., global_frame='odom', base_frame='base_link', waypoint_xy=[1., 0.],
            course_anchor_xy_yaw=[0., 0., 0.], course_width_m=.9, course_terminal_standoff_m=.5)
        data.update(changes)
        data.update(planner_session_fields(self.node.engine.sequence + 1))
        self.node.on_status(NS(data=json.dumps(data)))

    def output(self):
        self.node.publish_intent()
        record = json.loads(self.messages[-1].data)
        self.assertEqual(list(record), CONTRACT['public_fields'])
        self.assertEqual((record['vx_mps'], record['vy_mps'], record['wz_rps']),
            (self.twists[-1].twist.linear.x, self.twists[-1].twist.linear.y, self.twists[-1].twist.angular.z))
        return record

    def test_original_publisher_uses_guard_and_exact_old_wire_contract(self):
        self.plan()
        record = self.output()
        self.assertFalse(record['valid'])
        self.assertEqual(record['reason'], 'motion_waiting_for_map')
        self.guard.ingest(message())
        self.assertTrue(self.output()['valid'])
        self.node.on_pause(NS(data=True), NS(success=False, message=''))
        self.assertFalse(json.loads(self.messages[-1].data)['valid'])
        self.assertEqual(self.twists[-1].twist.linear.x, 0.)

    def test_missing_boundary_and_expired_map_invalidate_current_velocity(self):
        self.guard.ingest(message())
        self.plan(course_anchor_xy_yaw=None)
        self.assertEqual(self.output()['reason'], 'waiting_for_valid_course_boundary')
        old = message()
        old.header.stamp.sec = 98
        self.guard.ingest(old)
        self.plan()
        self.assertFalse(self.output()['valid'])
        self.assertEqual(self.twists[-1].twist.linear.x, 0.)

    def test_mirrored_status_keeps_exact_public_fields_and_twist(self):
        self.guard.ingest(message())
        self.plan(course_mirror_lateral=True)
        self.assertTrue(self.output()['valid'])
        for malformed in ('true', 'false', 1, None):
            with self.subTest(mirror=malformed):
                self.plan(course_mirror_lateral=malformed)
                record = self.output()
                self.assertFalse(record['valid'])
                self.assertEqual(record['reason'], 'waiting_for_valid_course_boundary')
                self.assertEqual((record['vx_mps'], record['wz_rps']), (0., 0.))

    def test_unsafe_arc_can_align_only_if_stationary_footprint_is_safe(self):
        cells = np.zeros((80, 80), dtype=np.int8)
        yy = -2. + (np.arange(80)+.5)*.05
        cells[np.abs(yy) >= .45, :] = 100
        self.guard.ingest(message(cells))
        engine = self.node.engine
        self.plan(waypoint_xy=[.45, 0.])
        pose = Pose(0., .15, math.radians(40.), 100.)
        out = engine.sample(100.1, engine.received_at, pose)
        self.assertTrue(out['valid'])
        self.assertEqual(out['reason'], 'aligning_for_clearance')
        self.assertEqual((out['vx_mps'], out['vy_mps'], out['speed_mps']), (0., 0., 0.))
        self.assertLess(out['wz_rps'], 0.)
        cells[43, 40] = 100
        self.guard.ingest(message(cells))
        out = engine.sample(100.1, engine.received_at, pose)
        self.assertFalse(out['valid'])
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))


class CourseNodeWiringTests(unittest.TestCase):
    def test_course_adapter_loads_actual_parameters_into_actual_mission(self):
        source = ROOT / 'src/navi_intent_ros/navi_intent_ros/course_exploration_node.py'
        cls = next(n for n in ast.parse(source.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef))
        class Base:
            def _declare_parameters(self): self.params = {}
            def declare_parameter(self, key, value): self.params[key] = value
            def get_parameter(self, key): return NS(value=self.params[key])
            def _reset_core(self): self._explorer = NS(config=ExplorerConfig(return_home_enabled=True))
            def _load_parameters(self): self._reset_on_time_jump = self.params.get('reset_on_time_jump', True)
        scope = dict(ExplorationNode=Base, CourseConfig=CourseConfig, CourseExplorer=CourseExplorer)
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), scope)
        node = scope['CourseExplorationNode']()
        node._declare_parameters()
        with self.assertRaises(ValueError):
            node._load_parameters()
        node.params['reset_on_time_jump'] = False
        node._load_parameters()
        self.assertFalse(node._reset_on_time_jump)
        self.assertIs(node.params['course_mirror_lateral'], False)
        self.assertIs(node.params['course_require_observed_turn_space'], True)
        node.params.update(course_width_m=.95, course_terminal_standoff_m=.6,
                           course_goal_tolerance_m=.08, course_mirror_lateral=True,
                           course_require_observed_turn_space=False)
        node._reset_core()
        self.assertIsInstance(node._explorer, CourseExplorer)
        self.assertEqual(node._explorer.course_config, CourseConfig(.95, .6, .08, True, False))


if __name__ == '__main__':
    unittest.main()
