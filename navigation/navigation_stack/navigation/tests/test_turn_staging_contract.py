"""Contracts for route-prefix fallback and fixed-180 turn staging.

These tests intentionally describe the next production behavior.  They use
only synthetic observed maps: no field log is treated as ground truth for an
unrecorded future gait.
"""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_continuous_mission import Base, Clock
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer)
from navi_intent_core.exploration.traversability import traversable_mask
from navi_intent_core.exploration.types import (
    FREE, OCCUPIED, GridMapSnapshot, TraversabilityConfig)


def observed_scene(resolution=.01, origin=(-1.005, -1.005), size=201):
    cells = np.full((size, size), FREE, dtype=np.int8)
    return GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool),
                           cells, resolution, origin)


def place_obstacle(snapshot, point):
    snapshot.classification[snapshot.world_to_cell(point)] = OCCUPIED


class RoutePrefixFallbackTests(unittest.TestCase):
    def test_blocked_45_degree_sweep_advances_safe_heading_prefix_and_keeps_branch(self):
        """A side-route owner is not discarded merely because its turn sweep fails.

        The full branch waypoint asks for a 45 degree alignment.  A short ray
        along the current heading is independently observed and clear.  The
        bounded prefix advances the robot into better geometry while the same
        branch remains the route owner.
        """
        value = observed_scene(.02, (-1.01, -1.01), 101)
        base = Base(value)
        base.config = replace(base.config,
            traversability=TraversabilityConfig(.10, .01))
        ex = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False, oriented_footprint_enabled=True), Clock())
        ex._last_sensor_stamp = 100.
        ex._selected_id = 'left_pending_branch'
        ex._route_cache = dict(goal=(.50, .50), reason='continuous_revisit_pending_branch',
                               source_stamp=100.)
        pose = Pose2D(0., 0., 0.)
        raw = ex._motion(pose, 'continuous_revisit_pending_branch',
                         waypoint=(.50, .50))
        mask = traversable_mask(value, ex.config.traversability)

        # Isolate the policy boundary: the complete alignment sweep is denied,
        # while the real map still proves a current-heading prefix is safe.
        ex._turn_clear = lambda *_args, **_kwargs: False
        result = ex._guard_tracking_route(
            pose, raw, value, mask, force_alignment=True,
            alignment_reason='continuous_junction_route_align')

        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'track')
        self.assertEqual(result.reason, 'continuous_route_local_prefix')
        self.assertGreater(result.waypoint_xy[0], pose.x)
        self.assertAlmostEqual(result.waypoint_xy[1], pose.y, places=9)
        self.assertLessEqual(math.dist((pose.x, pose.y), result.waypoint_xy), .20+1.e-9)
        self.assertEqual(ex.mission_metadata(False)['selected_branch_id'],
                         'left_pending_branch')
        self.assertEqual(ex._route_cache['goal'], (.50, .50))


class FixedTurnStagingTests(unittest.TestCase):
    def make(self):
        value = observed_scene()
        # Clear for a 40 x 30 cm centered rectangle, but inside the additional
        # fixed-turn center-drift reserve at the current point.  Backtracking
        # along the measured incoming trail increases that clearance.
        place_obstacle(value, (0., .345))
        base = Base(value)
        base.config = replace(base.config,
            traversability=TraversabilityConfig(.10, .01))
        config = ContinuousConfig(
            startup_gate_enabled=False,
            oriented_footprint_enabled=True,
            reverse_retrace_enabled=False,
            turn_center_drift_reserve_m=.12,
            turn_staging_backtrack_m=.30)
        ex = ContinuousExplorer(base, config, Clock())
        ex._last_sensor_stamp = 100.
        ex._selected_id = 'dead_end_branch'
        ex._route_cache = dict(goal=(-.50, 0.), reason='continuous_revisit_pending_branch',
                               source_stamp=100.)
        ex._actual_trail = [(-.30, 0.), (-.20, 0.), (-.10, 0.), (0., 0.)]
        mask = traversable_mask(value, ex.config.traversability)
        pose = Pose2D(0., 0., 0.)
        raw = ex._motion(pose, 'turnaround_fixed_180', waypoint=(-.50, 0.))
        return ex, value, mask, pose, raw

    def test_turn_drift_reserve_does_not_expand_ordinary_straight_tracking(self):
        ex, value, mask, pose, _raw = self.make()
        straight = ex._motion(pose, 'ordinary_straight', waypoint=(.10, 0.))
        result = ex._guard_tracking_route(pose, straight, value, mask)
        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'track')
        self.assertEqual(result.waypoint_xy, (.10, 0.))

    def test_unsafe_turn_center_selects_clear_historical_backtrack_staging(self):
        ex, value, mask, pose, raw = self.make()
        result = ex._guard_tracking_route(pose, raw, value, mask)
        self.assertFalse(result.should_stop)
        self.assertEqual(result.reason, 'continuous_turn_staging_backtrack')
        self.assertEqual(result.motion_mode, 'back_up')
        self.assertLess(result.waypoint_xy[0], -.15)
        self.assertGreaterEqual(result.waypoint_xy[0], -.30-1.e-9)
        self.assertAlmostEqual(result.waypoint_xy[1], 0., places=9)
        self.assertEqual(ex.mission_metadata(False)['selected_branch_id'],
                         'dead_end_branch')

    def test_arrival_at_staging_locks_one_180_target_until_turn_finishes(self):
        ex, value, mask, pose, raw = self.make()
        staging = ex._guard_tracking_route(pose, raw, value, mask)
        staged_pose = Pose2D(staging.waypoint_xy[0], staging.waypoint_xy[1], 0.)
        ex._last_sensor_stamp = 100.1
        first = ex._guard_tracking_route(staged_pose, raw, value, mask)
        self.assertEqual(first.motion_mode, 'turn_in_place')
        self.assertEqual(first.reason, 'turnaround_fixed_180')
        self.assertAlmostEqual(abs(math.atan2(math.sin(first.target_yaw_rad),
                                              math.cos(first.target_yaw_rad))),
                               math.pi, places=9)
        locked = first.target_yaw_rad

        # A fresh route waypoint during the admitted turn cannot pick a new
        # target or direction.  This is one bounded turn transaction.
        ex._last_sensor_stamp = 100.2
        changed = ex._motion(staged_pose, 'continuous_revisit_pending_branch',
                             waypoint=(-.45, .08))
        second_pose = replace(staged_pose, yaw=.20)
        second = ex._guard_tracking_route(second_pose, changed, value, mask)
        self.assertEqual(second.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(second.target_yaw_rad, locked, places=12)
        self.assertEqual(second.turn_direction, first.turn_direction)
        self.assertEqual(ex.mission_metadata(False)['selected_branch_id'],
                         'dead_end_branch')


if __name__ == '__main__':
    unittest.main()
