"""Entrance startup must await scan evidence without issuing recovery turns."""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_adaptive_recovery import course, observed_course
from test_continuous_mission import Base, Clock, frame, snapshot
from test_turn_return import Pose2D, OCCUPIED, UNKNOWN
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.types import ExplorationState


class ContinuousStartupTests(unittest.TestCase):
    def make(self, value=None):
        base = course(value, mirror_lateral=True, fallback_motion=True,
                      require_observed_turn_space=False)
        clock = Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(), clock)
        return explorer, base, clock

    def assert_wait_without_turn(self, explorer, decision):
        self.assertTrue(decision.should_stop, decision.reason)
        self.assertEqual(decision.state, ExplorationState.BOOTSTRAP)
        self.assertIsNone(decision.waypoint_xy)
        self.assertIsNone(decision.target_yaw_rad)
        self.assertNotIn(decision.motion_mode, ('turn_in_place', 'back_up'))
        self.assertIsNone(explorer._phase)
        self.assertFalse(explorer.mission_metadata()['startup_complete'])

    def test_before_first_scan_no_recovery_is_started(self):
        explorer, base, _ = self.make()
        self.assertEqual(base.grid.scan_count, 0)
        self.assertFalse(explorer.mission_metadata()['startup_complete'])
        self.assertIsNone(explorer._phase)
        self.assertIsNone(explorer._decision)

    def test_missing_or_sparse_rays_never_trigger_left_right_sweep(self):
        for count in (0, 7):
            with self.subTest(finite_beams=count):
                explorer, base, clock = self.make()
                for index in range(8):
                    clock.t = index*20.
                    current = frame(100.+index)
                    ranges = np.full(len(current.ranges_m), np.nan)
                    ranges[:count] = 1.
                    decision = explorer.update(Pose2D(0., 0., 0.),
                                               replace(current, ranges_m=ranges))
                    self.assert_wait_without_turn(explorer, decision)
                self.assertEqual(base.grid.scan_count, 8)
                self.assertEqual(explorer.mission_metadata()['startup_valid_scans'], 0)

    def test_third_consecutive_valid_scan_and_free_route_enters_automatically(self):
        explorer, base, clock = self.make()
        for index in range(3):
            clock.t = index*.1
            decision = explorer.update(Pose2D(0., 0., 0.), frame(100.+clock.t))
            if index < 2:
                self.assert_wait_without_turn(explorer, decision)
        self.assertFalse(decision.should_stop, decision.reason)
        self.assertEqual(decision.motion_mode, 'track')
        self.assertGreater(decision.waypoint_xy[0], .1)
        self.assertTrue(explorer.mission_metadata()['startup_complete'])
        self.assertEqual(base.grid.scan_count, 3)
        self.assertIsNone(explorer._phase)

    def test_missing_scan_evidence_resets_consecutive_valid_counter(self):
        explorer, _, clock = self.make()
        for index, valid in enumerate((True, True, False, True, True, True)):
            clock.t = index*.1
            current = frame(100.+clock.t)
            if not valid:
                current = replace(current, ranges_m=np.full(len(current.ranges_m), np.nan))
            decision = explorer.update(Pose2D(0., 0., 0.), current)
            if index < 5:
                self.assert_wait_without_turn(explorer, decision)
        self.assertFalse(decision.should_stop)
        self.assertEqual(explorer.mission_metadata()['startup_valid_scans'], 3)

    def test_real_occupied_wall_at_entry_never_becomes_blind_turn(self):
        snapshot = observed_course()
        for y in np.arange(-.6, .601, .025):
            cell = snapshot.world_to_cell((.2, y))
            snapshot.classification[cell] = OCCUPIED
            snapshot.observed[cell] = True
            snapshot.probability[cell] = .99
        explorer, _, clock = self.make(snapshot)
        original = snapshot.classification.copy()
        for index in range(8):
            clock.t = index*20.
            decision = explorer.update(Pose2D(0., 0., 0.), frame(100.+index))
            self.assert_wait_without_turn(explorer, decision)
        self.assertEqual(decision.reason, 'continuous_startup_pose_not_connected')
        self.assertTrue(explorer.mission_metadata()['input_diagnostics']['start_in_obstacle_inflation'])
        np.testing.assert_array_equal(snapshot.classification, original)

    def test_unknown_forward_space_waits_instead_of_using_drawing_fallback(self):
        explorer, base, clock = self.make(observed_course(known_to=0.))
        for index in range(8):
            clock.t = index*20.
            decision = explorer.update(Pose2D(0., 0., 0.), frame(100.+index))
            self.assert_wait_without_turn(explorer, decision)
        self.assertTrue(base.course_config.fallback_motion)
        self.assertEqual(decision.reason, 'continuous_startup_no_forward_route')

    def test_disabled_startup_gate_and_isolated_unknown_start_cannot_complete(self):
        cells = np.full((70, 90), UNKNOWN, dtype=np.int8)
        base, clock = Base(snapshot(cells)), Clock()
        explorer = ContinuousExplorer(base,
            ContinuousConfig(startup_gate_enabled=False), clock)
        for index in range(12):
            clock.t = index*20.
            decision = explorer.update(Pose2D(0., 0., 0.), frame(100.+index))
            self.assertNotEqual(decision.state, ExplorationState.COMPLETE)
            self.assertNotEqual(explorer.mission_metadata()['mission_result'],
                                'all_known_branches_visited')
        self.assertFalse(explorer._auto_return)
        self.assertFalse(explorer._ever_departed)
        self.assertEqual(len(explorer._actual_trail), 1)
        np.testing.assert_array_equal(base.grid.snapshot().classification, cells)

    def test_explicit_return_before_entry_is_not_reported_as_exploration_complete(self):
        cells = np.full((70, 90), UNKNOWN, dtype=np.int8)
        base, clock = Base(snapshot(cells)), Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(), clock)
        explorer.update(Pose2D(0., 0., 0.), frame(100.))
        self.assertFalse(explorer.mission_metadata()['startup_complete'])
        explorer.request_return_home()
        clock.t = .1
        decision = explorer.update(Pose2D(0., 0., 0.), frame(100.1))
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.state, ExplorationState.COMPLETE)
        self.assertEqual(decision.reason, 'continuous_requested_home_reached')
        self.assertEqual(explorer.mission_metadata()['mission_result'],
                         'returned_without_exploration')

    def test_completion_confirmation_counts_continuous_time_at_home_only(self):
        base, clock = Base(), Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False, completion_confirm_s=2.), clock)

        def update(elapsed, x):
            clock.t = elapsed
            return explorer.update(Pose2D(x, 0., 0.), frame(100.+elapsed))

        update(0., 0.)
        update(1., 1.2)
        # The task ledger has been empty for nine seconds, but this is the
        # first return inside the home tolerance: it must still confirm here.
        decision = update(10., .05)
        self.assertEqual(decision.reason, 'continuous_confirming_all_branches_home')
        self.assertNotEqual(decision.state, ExplorationState.COMPLETE)
        update(11., .05)
        update(11.2, .50)  # Brief departure invalidates the continuous home wait.
        decision = update(12., .05)
        self.assertEqual(decision.reason, 'continuous_confirming_all_branches_home')
        self.assertNotEqual(update(13.9, .05).state, ExplorationState.COMPLETE)
        decision = update(14.1, .05)
        self.assertEqual(decision.state, ExplorationState.COMPLETE)
        self.assertEqual(explorer.mission_metadata()['mission_result'],
                         'all_known_branches_visited')


if __name__ == '__main__':
    unittest.main()
