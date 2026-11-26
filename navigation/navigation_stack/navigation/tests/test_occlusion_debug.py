"""Requested debug wiring, real half-view fusion, and retained stop behavior."""
import ast
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from occlusion_start_probe import run, live_course, payload, map_message
from test_course_mission import course
from test_turn_return import Pose2D, scan, UNKNOWN, OCCUPIED
from navi_intent_core.exploration.course_mission import CourseConfig
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose, public_intent_record


class OcclusionDebugTests(unittest.TestCase):
    def test_real_half_view_map_starts_without_filling_unknown_cells(self):
        report = run()
        self.assertGreater(report['near_body_unknown_cells'], 0)
        self.assertEqual(report['near_body_occupied_cells'], 0)
        before, after = report['outputs']['previous_guarded'], report['outputs']['occlusion_debug']
        self.assertFalse(before['valid'])
        self.assertEqual(before['reason'], 'motion_footprint_not_known_free')
        self.assertTrue(after['valid'], after['planner_reason'])
        self.assertGreater(after['vx_mps'], 0.)
        self.assertLessEqual(after['vx_mps'], .2)
        contract = json.loads((ROOT/'tests/fixtures/original_interface_20261004.json').read_text(encoding='utf-8'))
        self.assertEqual(list(after), contract['public_fields'])
        self.assertFalse(after['actuation_enabled'])

    def test_unknown_forward_route_still_waits_without_inventing_free_space(self):
        ex, decision, stamp = live_course(rear_blind=False)
        engine = IntentEngine()
        engine.ingest(payload(ex, decision, stamp), stamp)
        output = engine.sample(stamp, stamp, Pose(0., 0., 0., stamp))
        self.assertTrue(decision.should_stop)
        self.assertEqual((output['vx_mps'], output['wz_rps']), (0., 0.))
        snapshot = ex.grid.snapshot()
        self.assertEqual(snapshot.classification[snapshot.world_to_cell((.5, 0.))], UNKNOWN)

    def test_detected_close_obstacle_still_blocks_start(self):
        ex, decision, stamp = live_course(front_wall=.2)
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason, 'course_pose_not_in_inflated_known_free_space')
        self.assertTrue(np.any(ex.grid.snapshot().classification == OCCUPIED))

    def test_fixed_turn_no_longer_waits_for_unknown_cells_around_body(self):
        ex = course(mirror_lateral=True)
        ex.course_config = replace(ex.course_config, require_observed_turn_space=False)
        ex.update(Pose2D(1.6, 1.3, math.pi/2), scan(101.))
        ex.update(Pose2D(3.5, 2.5, 0.), scan(102.))
        snapshot = ex.grid.snapshot()
        unknown = snapshot.world_to_cell((3.5, 2.25))
        snapshot.classification[unknown] = UNKNOWN
        decision = ex.update(Pose2D(3.5, 2.5, 0.), scan(103.))
        self.assertFalse(decision.should_stop, decision.reason)
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        engine = IntentEngine()
        engine.ingest(payload(ex, decision, 103.), 103.)
        output = engine.sample(103., 103., Pose(3.5, 2.5, 0., 103.))
        self.assertTrue(output['valid'])
        self.assertEqual(output['vx_mps'], 0.)
        self.assertLess(output['wz_rps'], 0.)
        self.assertEqual(snapshot.classification[unknown], UNKNOWN)
        # Occupied evidence at that same spot no longer freezes the fixed
        # 180° turn (2026-10-09): without observed-turn-space requirements
        # the turn continues while the pose cell is blocked.
        snapshot.classification[unknown] = OCCUPIED
        blocked = ex.update(Pose2D(3.5, 2.5, 0.), scan(104.))
        self.assertFalse(blocked.should_stop)
        self.assertEqual(blocked.motion_mode, 'turn_in_place')

    def test_pause_stale_pose_and_stale_plan_still_zero(self):
        ex, decision, stamp = live_course()
        engine = IntentEngine(IntentConfig(goal_tolerance_m=.05, max_plan_age_s=.5, max_pose_age_s=.3))
        engine.ingest(payload(ex, decision, stamp), stamp)
        pose = Pose(0., 0., 0., stamp)
        self.assertGreater(engine.sample(stamp, stamp, pose)['vx_mps'], 0.)
        engine.paused = True
        self.assertEqual(engine.sample(stamp, stamp, pose)['vx_mps'], 0.)
        engine.paused = False
        for current, monotonic, candidate in (
            (stamp+.4, stamp+.4, pose),
            (stamp+.6, stamp+.6, Pose(0., 0., 0., stamp+.6))):
            output = engine.sample(current, monotonic, candidate)
            self.assertFalse(output['valid'])
            self.assertEqual((output['vx_mps'], output['wz_rps']), (0., 0.))

    def test_launch_selects_original_output_and_debug_profile(self):
        path = ROOT/'src/navi_intent_ros/launch/course_navigation.launch.py'
        tree = ast.parse(path.read_text(encoding='utf-8'))
        nodes = []
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == 'Node':
                nodes.append({kw.arg: kw.value.value for kw in call.keywords if isinstance(kw.value, ast.Constant)})
        output = next(n for n in nodes if n.get('name') == 'navi_intent_output')
        self.assertEqual(output['executable'], 'intent_node')
        self.assertFalse(any(n.get('executable') == 'guarded_intent_node' for n in nodes))
        profile = (ROOT/'src/navi_intent_ros/config/course_layout.yaml').read_text(encoding='utf-8')
        self.assertIn('    course_require_observed_turn_space: false\n', profile)
        self.assertIn('    unobserved_bins_are_unknown: true\n', profile)
        self.assertNotIn('    guard_radius_m:', profile)

    def test_turn_observation_option_requires_boolean(self):
        for bad in ('false', 0, None):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                CourseConfig(require_observed_turn_space=bad)


if __name__ == '__main__':
    unittest.main()
