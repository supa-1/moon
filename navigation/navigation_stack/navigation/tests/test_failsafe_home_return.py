"""Mission deadline and executed-trail return contracts."""
import math
from pathlib import Path
import re
import unittest

import numpy as np

from test_continuous_mission import Base, Clock, Pose2D, frame, snapshot
from test_continuous_forward_escape import ingest
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer,
    FAILSAFE_TRAIL_ALIGN_REASON, FAILSAFE_TRAIL_RETURN_REASON)
from navi_intent_ros.intent_core import IntentConfig, IntentEngine


def segment(first, second, step=.10):
    distance = math.dist(first, second)
    count = max(1, int(math.ceil(distance/step)))
    return [tuple(first[index]+(second[index]-first[index])*fraction/count
                  for index in range(2))
            for fraction in range(1, count+1)]


class FailsafeHomeReturnTests(unittest.TestCase):
    def make(self, **overrides):
        settings = dict(startup_gate_enabled=False,
                        known_unvisited_routes_enabled=False,
                        failsafe_return_enabled=True,
                        mission_timeout_s=100., return_reserve_s=20.)
        settings.update(overrides)
        clock = Clock()
        explorer = ContinuousExplorer(Base(), ContinuousConfig(**settings), clock)
        explorer._entry_gate.released = True
        explorer._startup_complete = True
        explorer._home = (0., 0.)
        explorer._actual_trail = [(0., 0.), (.5, 0.), (1., 0.)]
        explorer.last_pose_xy_yaw = (1., 0., math.pi)
        explorer.set_control_active(False)
        return explorer

    def activate(self, explorer, at=5.):
        explorer._time = at
        explorer.set_control_active(True)
        self.assertEqual(explorer._mission_started_s, at)

    def test_preview_time_does_not_consume_budget_and_reserve_latches_return(self):
        explorer = self.make()
        explorer._time = 500.
        explorer._maybe_latch_failsafe_return(Pose2D(1., 0., math.pi))
        self.assertFalse(explorer._failsafe_return_latched)

        self.activate(explorer, 500.)
        explorer._time = 579.9
        explorer._maybe_latch_failsafe_return(Pose2D(1., 0., math.pi))
        self.assertFalse(explorer._failsafe_return_latched)
        explorer._time = 580.
        explorer._maybe_latch_failsafe_return(Pose2D(1., 0., math.pi))
        self.assertTrue(explorer._failsafe_return_latched)
        self.assertTrue(explorer._explicit_return)
        self.assertEqual(explorer._failsafe_return_trigger['reason'],
                         'mission_return_reserve_reached')

    def test_planner_pause_never_latches_before_return_window(self):
        explorer = self.make()
        self.activate(explorer)
        explorer._time = 79.9
        explorer._maybe_latch_failsafe_return(Pose2D(1., 0., math.pi))
        self.assertFalse(explorer._failsafe_return_latched)

    def test_deadline_at_home_latches_and_completes_instead_of_departing_again(self):
        explorer = self.make()
        self.activate(explorer, 0.)
        explorer.base.mission_phase = 'stopped'
        pose = Pose2D(0., 0., 0.)
        explorer._clock.t = 0.
        explorer.update(pose, frame(100.))
        explorer._ledger = [dict(id='still_unvisited', status='pending')]
        explorer._clock.t = 80.
        decision = explorer.update(pose, frame(180.))
        self.assertTrue(explorer._failsafe_return_latched)
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason, 'continuous_failsafe_home_reached')
        self.assertEqual(explorer._ledger[0]['status'], 'pending')
        self.assertIsNone(explorer._selected_id)

    def test_deadline_owns_update_even_when_ordinary_planner_is_stopped(self):
        explorer = self.make(oriented_footprint_enabled=True)
        self.activate(explorer, 0.)
        explorer.base.mission_phase = 'stopped'
        pose = Pose2D(1., 0., math.pi)
        explorer._clock.t = 0.
        initial = explorer.update(pose, frame(100.))
        self.assertTrue(initial.should_stop)
        explorer._clock.t = 79.9
        before = explorer.update(pose, frame(179.9))
        self.assertFalse(explorer._failsafe_return_latched)
        self.assertTrue(before.should_stop)
        self.assertEqual(before.reason, 'frontiers_have_no_known_free_path')

        explorer._clock.t = 80.
        deadline = explorer.update(pose, frame(180.))
        self.assertTrue(explorer._failsafe_return_latched)
        self.assertFalse(deadline.should_stop)
        self.assertIn(deadline.reason,
                      (FAILSAFE_TRAIL_ALIGN_REASON, FAILSAFE_TRAIL_RETURN_REASON))
        engine = IntentEngine(IntentConfig(
            max_speed_mps=.05, max_yaw_rate_rps=.1,
            max_plan_age_s=.8, max_pose_age_s=.5))
        intent = ingest(engine, explorer, deadline, pose, 180., 80.)
        self.assertTrue(intent['valid'], intent)
        self.assertTrue(intent['vx_mps'] > 0. or abs(intent['wz_rps']) > 0., intent)

    def test_trail_graph_erases_completed_right_branch_loop(self):
        explorer = self.make(failsafe_trail_merge_radius_m=.12)
        origin, junction = (0., 0.), (1., 0.)
        right, left = (2., 1.), (2., -1.)
        trail = [origin]
        trail += segment(origin, junction)
        trail += segment(junction, right)
        trail += segment(right, (1.03, .02))
        trail += segment((1.03, .02), left)
        explorer._actual_trail = trail
        state = explorer._freeze_failsafe_home_path(Pose2D(*left, math.pi))
        self.assertIsNotNone(state)
        route = state['path_xy']
        self.assertGreater(state['graph_merge_edge_count'], 0)
        self.assertLess(max(point[1] for point in route), .25, route)
        self.assertAlmostEqual(route[-1][0], 0., delta=.11)
        self.assertAlmostEqual(route[-1][1], 0., delta=.11)

    def test_latched_route_is_exclusive_and_completes_at_origin(self):
        explorer = self.make(oriented_footprint_enabled=True)
        self.activate(explorer)
        explorer._time = 85.
        pose = Pose2D(1., 0., math.pi)
        explorer._maybe_latch_failsafe_return(pose)
        explorer._ledger = [dict(id='unvisited_left', status='pending')]
        value = snapshot()
        blocked_proposal = np.zeros(value.shape, dtype=bool)
        decision = explorer._failsafe_home_decision(pose, value, blocked_proposal)
        self.assertIn(decision.reason,
                      (FAILSAFE_TRAIL_ALIGN_REASON, FAILSAFE_TRAIL_RETURN_REASON))
        explorer._footprint_context = (pose, value, blocked_proposal)
        finished = explorer._finish(decision)
        self.assertFalse(finished.should_stop)
        self.assertTrue(explorer._explicit_return)
        self.assertEqual(explorer._ledger[0]['status'], 'pending')

        complete = explorer._failsafe_home_decision(
            Pose2D(0., 0., 0.), value, blocked_proposal)
        self.assertTrue(complete.should_stop)
        self.assertEqual(complete.reason, 'continuous_failsafe_home_reached')
        self.assertEqual(explorer._mission_result, 'failsafe_return_home_reached')

    def test_invalid_reserve_and_excessive_merge_are_rejected(self):
        with self.assertRaisesRegex(ValueError, 'reserve'):
            ContinuousConfig(mission_timeout_s=100., return_reserve_s=100.)
        with self.assertRaisesRegex(ValueError, 'merge radius'):
            ContinuousConfig(failsafe_trail_merge_radius_m=.31)

    def test_only_explore_profiles_enable_failsafe_with_field_budget(self):
        root = Path(__file__).resolve().parents[1]
        profiles = (
            root / 'src/navi_intent_ros/config/continuous_explore.yaml',
            root.parent / 'profiles/continuous_explore.yaml',
        )
        for profile in profiles:
            text = profile.read_text(encoding='utf-8')
            expected = {
                'continuous_failsafe_return_enabled': 'true',
                'continuous_mission_timeout_s': '600.0',
                'continuous_return_reserve_s': '180.0',
                'continuous_single_branch_return_enabled': 'false',
            }
            for name, value in expected.items():
                self.assertEqual(re.findall(
                    rf'^\s*{re.escape(name)}:\s*([^\s#]+)', text,
                    flags=re.MULTILINE), [value], f'{profile}: {name}')


if __name__ == '__main__':
    unittest.main()
