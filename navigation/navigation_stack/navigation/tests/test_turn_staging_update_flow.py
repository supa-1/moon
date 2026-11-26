"""Real update-flow contracts for the fixed-turn staging transaction."""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_continuous_mission import Base, Clock, frame
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer, TURN_STAGING_REASON)
from navi_intent_core.exploration.types import (
    FREE, OCCUPIED, GridMapSnapshot, TraversabilityConfig)


def observed_scene(resolution=.01, origin=(-1.005, -1.005), size=201):
    cells = np.full((size, size), FREE, dtype=np.int8)
    return GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool),
                           cells, resolution, origin)


class TurnStagingUpdateFlowTests(unittest.TestCase):
    def make(self, obstacle=True):
        value = observed_scene()
        if obstacle:
            value.classification[value.world_to_cell((0., .345))] = OCCUPIED
        base = Base(value)
        base.config = replace(base.config,
            traversability=TraversabilityConfig(.10, .01))
        clock = Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            oriented_footprint_enabled=True,
            reverse_retrace_enabled=False,
            turn_center_drift_reserve_m=.12,
            turn_staging_backtrack_m=.30), clock)
        pose = Pose2D(0., 0., 0.)
        base.output = explorer._motion(
            pose, 'turnaround_fixed_180', mode='turn_in_place', yaw=math.pi)
        explorer._actual_trail = [(-.30, 0.), (-.20, 0.), (-.10, 0.)]
        return explorer, base, clock, value, pose

    def test_direct_base_turn_uses_backtrack_then_keeps_target_until_complete(self):
        explorer, base, clock, _value, pose = self.make()
        first = explorer.update(pose, frame(100.))
        self.assertEqual(first.motion_mode, 'back_up')
        self.assertEqual(first.reason, TURN_STAGING_REASON)
        self.assertLess(first.waypoint_xy[0], -.15)

        staged_pose = Pose2D(first.waypoint_xy[0], first.waypoint_xy[1], 0.)
        # Simulate a planner frame which no longer contains the original turn;
        # the transaction must still own its admitted target.
        # Once the 180 is complete this replacement lies forward in the new
        # heading, so it cannot legitimately start another turn transaction.
        base.output = explorer._motion(
            staged_pose, 'unrelated_new_plan', waypoint=(-.50, 0.))
        clock.t = .1
        second = explorer.update(staged_pose, frame(100.1))
        self.assertEqual(second.motion_mode, 'turn_in_place')
        self.assertEqual(second.reason, 'turnaround_fixed_180')
        self.assertAlmostEqual(second.target_yaw_rad, math.pi, places=12)

        clock.t = .2
        finished_pose = replace(staged_pose, yaw=math.pi)
        third = explorer.update(finished_pose, frame(100.2))
        self.assertIsNone(explorer._turn_staging)
        self.assertNotEqual(third.motion_mode, 'turn_in_place')
        self.assertNotEqual(third.reason, 'turnaround_fixed_180')

    def test_explicit_return_cancels_an_unfinished_turn_transaction(self):
        explorer, _base, _clock, _value, pose = self.make()
        first = explorer.update(pose, frame(100.))
        self.assertEqual(first.motion_mode, 'back_up')
        self.assertIsNotNone(explorer._turn_staging)

        explorer.request_return_home()
        self.assertIsNone(explorer._turn_staging)

    def test_forced_stop_clears_an_unfinished_turn_transaction(self):
        explorer, _base, _clock, _value, pose = self.make()
        explorer.update(pose, frame(100.))
        self.assertIsNotNone(explorer._turn_staging)

        explorer.request_stop('operator_stop')
        self.assertIsNone(explorer._turn_staging)

    def test_turn_drift_exceedance_aborts_old_transaction(self):
        explorer, _base, clock, _value, pose = self.make(obstacle=False)
        first = explorer.update(pose, frame(100.))
        self.assertEqual(first.motion_mode, 'turn_in_place')
        self.assertIsNotNone(explorer._turn_staging)

        clock.t = .1
        displaced = Pose2D(.13, 0., .20)
        stopped = explorer.update(displaced, frame(100.1))
        self.assertTrue(stopped.should_stop)
        self.assertEqual(stopped.reason, 'continuous_turn_center_drift_exceeded')
        self.assertIsNone(explorer._turn_staging)

    def test_new_obstacle_inside_reserved_turn_envelope_stops_turn(self):
        explorer, _base, clock, value, pose = self.make(obstacle=False)
        first = explorer.update(pose, frame(100.))
        self.assertEqual(first.motion_mode, 'turn_in_place')
        self.assertIsNotNone(explorer._turn_staging)

        # This obstacle remains outside the ordinary 40x30 rectangle sweep but
        # lies inside the extra gait-centre uncertainty envelope.
        value.classification[value.world_to_cell((0., .345))] = OCCUPIED
        clock.t = .1
        stopped = explorer.update(Pose2D(0., 0., .20), frame(100.1))
        self.assertTrue(stopped.should_stop)
        self.assertEqual(stopped.reason, 'continuous_turn_staging_route_blocked')


if __name__ == '__main__':
    unittest.main()
