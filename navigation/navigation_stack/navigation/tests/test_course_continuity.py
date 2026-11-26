"""Counterexamples for interrupted turns, occluded ends and clock restarts.

Sensor observations are injected; no robot transport or motion is used.
"""
import math
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from test_adaptive_recovery import course, observed_course
from test_turn_return import Pose2D, scan, InputMap, GridMapSnapshot, FREE, OCCUPIED
from navi_intent_core.exploration.occupancy import OccupancyGridMap


class CourseContinuityTests(unittest.TestCase):
    def reach_right_endpoint(self, ex):
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        ex.update(Pose2D(1.6, -1.3, 0.), scan(101.))
        return ex.update(Pose2D(3.5, -2.5, 0.), scan(102.))

    def test_unknown_endpoint_arrival_precedes_blocked_start_and_recovery(self):
        ex = course(observed_course(known_to=0.), fallback_motion=True,
                    require_observed_turn_space=False, recover_enabled=True,
                    recover_stuck_s=1.)
        reached = self.reach_right_endpoint(ex)
        self.assertEqual(reached.reason, 'course_stage_reached_right_outbound')
        self.assertEqual(ex._course_completed, ['right'])
        self.assertEqual(ex._course_index, 2)
        self.assertIsNone(ex._recover_phase)
        turning = ex.update(Pose2D(3.5, -2.5, 0.), scan(103.))
        self.assertEqual(turning.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(abs(turning.target_yaw_rad), math.pi)
        returned = ex.update(Pose2D(3.5, -2.5, math.pi), scan(104.))
        self.assertFalse(ex._course_turn_pending)
        self.assertTrue(returned.reason.startswith('course_fallback_'))
        self.assertEqual(ex.mission_phase, 'course_right_return')

    def test_turn_target_is_fixed_while_actual_yaw_changes(self):
        ex = course(fallback_motion=True, require_observed_turn_space=False)
        self.reach_right_endpoint(ex)
        target = ex._turn_yaw
        for i, yaw in enumerate((.3, .7, 1.5, 2.3)):
            decision = ex.update(Pose2D(3.5, -2.5, yaw), scan(103.+i))
            self.assertEqual(decision.motion_mode, 'turn_in_place')
            self.assertEqual(decision.target_yaw_rad, target)
        decision = ex.update(Pose2D(3.5, -2.5, math.pi-.01), scan(108.))
        self.assertFalse(ex._course_turn_pending)
        self.assertNotEqual(decision.motion_mode, 'turn_in_place')
        self.assertEqual(ex._course_index, 2)

    def test_external_displacement_cancels_old_turn_and_keeps_branch_progress(self):
        ex = course(fallback_motion=True, require_observed_turn_space=False)
        self.reach_right_endpoint(ex)
        # Collection moves along the return arm without finishing our yaw.
        resumed = ex.update(Pose2D(3.1, -2.5, .1), scan(103.))
        self.assertFalse(ex._course_turn_pending)
        self.assertIsNone(ex._turn_yaw)
        self.assertEqual(ex._course_completed, ['right'])
        self.assertEqual(ex._course_index, 2)
        self.assertNotEqual(resumed.motion_mode, 'turn_in_place')
        ex.update(Pose2D(1.6, -1.3, math.pi), scan(104.))
        self.assertEqual(ex._course_index, 3)
        self.assertEqual(ex._course_completed, ['right'])

    def test_reduced_radius_hold_expires_and_retries_normal(self):
        ex = course(observed_course(occupied_cells=((85, 22),)),
                    fallback_motion=True, adaptive_radius_enabled=True)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertEqual(ex._adaptive_hold_until, 105.)
        ex.grid.value = observed_course()  # obstruction disappears
        ex.update(Pose2D(0., 0., 0.), scan(104.9))
        self.assertEqual(ex._adaptive_hold_until, 105.)
        with patch.object(ex, '_course_layers', wraps=ex._course_layers) as layers:
            ex.update(Pose2D(0., 0., 0.), scan(105.1))
        self.assertIs(layers.call_args_list[0].args[0], ex.config.traversability)
        self.assertEqual(ex._adaptive_hold_until, -math.inf)

    def test_slow_fallback_progress_does_not_trigger_reverse(self):
        ex = course(observed_course(known_to=0.), fallback_motion=True,
                    recover_enabled=True, recover_stuck_s=1.)
        for i in range(6):
            decision = ex.update(Pose2D(i*.05, 0., 0.), scan(100.+i))
            self.assertTrue(decision.reason.startswith('course_fallback_'))
            self.assertIsNone(ex._recover_phase)
        stopped = ex.update(Pose2D(.25, 0., 0.), scan(107.))
        self.assertEqual(stopped.motion_mode, 'back_up')

    def test_clock_restart_discards_old_recovery_and_planning_deadlines(self):
        ex = course(observed_course(known_to=0.), fallback_motion=True,
                    recover_enabled=True, recover_stuck_s=1.,
                    recover_back_timeout_s=8.)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertEqual(ex.update(Pose2D(0., 0., 0.), scan(101.1)).motion_mode,
                         'back_up')
        ex._adaptive_hold_until = 106.
        ex._return_plan_stamp = 101.
        for i in range(6):
            resumed = ex.update(Pose2D(0., 0., 0.), scan(50.+i*.01))
        self.assertTrue(resumed.reason.startswith('course_fallback_'))
        self.assertIsNone(ex._recover_back_since)
        self.assertIsNone(ex._return_plan_stamp)
        self.assertEqual(ex._adaptive_hold_until, -math.inf)
        self.assertEqual(ex.update(Pose2D(0., 0., 0.), scan(51.2)).motion_mode,
                         'back_up')
        swept = ex.update(Pose2D(0., 0., 0.), scan(59.3))
        self.assertEqual(swept.reason, 'course_recover_scan_sweep')

    def test_duplicate_scan_stamp_is_not_misidentified_as_clock_restart(self):
        ex = course(fallback_motion=True)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        count = ex.grid.scan_count
        for _ in range(10):
            decision = ex.update(Pose2D(0., 0., 0.), scan(100.))
            self.assertEqual(decision.reason, 'mission_scan_time_not_advancing')
        self.assertEqual(ex.grid.scan_count, count)


class CenteredChordTests(unittest.TestCase):
    @staticmethod
    def asymmetric_mask(snapshot, pose, max_y):
        mask = np.ones(snapshot.shape, dtype=bool)
        for y in np.arange(-.45, .451, .05):
            if y > max_y:
                mask[snapshot.world_to_cell((pose.x+.45, pose.y+float(y)))] = False
        return mask

    def test_free_shifted_target_cannot_create_chord_through_obstacle(self):
        ex = course(center_waypoints=True)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        snapshot = observed_course()
        pose = Pose2D(0., 0., 0.)
        mask = self.asymmetric_mask(snapshot, pose, .10)
        # Original waypoint and ray are free. The lateral midpoint is free,
        # but its new diagonal crosses a previously observed obstruction.
        for x in (.20, .25, .30):
            for y in (-.15, -.10, -.05):
                mask[snapshot.world_to_cell((x, y))] = False
        original = (.45, 0.)
        self.assertEqual(ex._centered_waypoint(snapshot, mask, pose, original), original)

    def test_shift_cannot_cross_open_endpoint_stop_plane(self):
        ex = course(center_waypoints=True)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        snapshot = observed_course()
        pose = Pose2D(3.25, -2.5, 0.)
        mask = self.asymmetric_mask(snapshot, pose, .10)
        original = (3.45, -2.5)
        self.assertTrue(ex.point_allowed(*original))
        # The old transect at x=pose.x+0.45 would put the target past x=3.5.
        self.assertEqual(ex._centered_waypoint(snapshot, mask, pose, original), original)


class CourseGeometryCacheTests(unittest.TestCase):
    def test_map_expansion_and_origin_shift_keep_same_world_geometry(self):
        ex = course()
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        old = ex.grid.value
        before, before_mask = ex._course_layers()
        point = (.45, 0.)
        self.assertTrue(before_mask[before.world_to_cell(point)])
        cells = np.pad(old.classification, ((10, 15), (12, 8)), constant_values=FREE)
        expanded = GridMapSnapshot(probability=np.full(cells.shape, .1),
            observed=np.ones(cells.shape, dtype=bool), classification=cells,
            resolution_m=old.resolution_m,
            origin_xy=(old.origin_xy[0]-12*old.resolution_m,
                       old.origin_xy[1]-10*old.resolution_m))
        ex.grid.value = expanded
        after, after_mask = ex._course_layers()
        self.assertEqual(after_mask.shape, cells.shape)
        self.assertTrue(after_mask[after.world_to_cell(point)])
        self.assertFalse(after_mask[after.world_to_cell((.45, .8))])
        # Same shape, different origin must also invalidate geometry.
        ex.grid.value = replace(expanded, origin_xy=(expanded.origin_xy[0]+.2,
                                                   expanded.origin_xy[1]-.15))
        shifted, shifted_mask = ex._course_layers()
        self.assertTrue(shifted_mask[shifted.world_to_cell(point)])
        self.assertFalse(shifted_mask[shifted.world_to_cell((.45, .8))])

    def test_anchor_reset_and_course_option_change_relocate_cached_boundaries(self):
        ex = course()
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        old, old_mask = ex._course_layers()
        self.assertTrue(old_mask[old.world_to_cell((.45, 0.))])
        ex.grid = OccupancyGridMap(ex.config.map)
        ex.reset(Pose2D(0., 1., 0.))
        ex.grid = InputMap(observed_course())
        moved, moved_mask = ex._course_layers()
        self.assertTrue(moved_mask[moved.world_to_cell((.45, 1.))])
        self.assertFalse(moved_mask[moved.world_to_cell((.45, 0.))])
        # Mirror and standoff changes are represented in the cache key, too.
        ex.grid = OccupancyGridMap(ex.config.map)
        ex.reset(Pose2D(0., 0., 0.))
        ex.grid = InputMap(observed_course())
        normal, normal_mask = ex._course_layers()
        self.assertTrue(normal_mask[normal.world_to_cell((3.4, -2.5))])
        ex.course_config = replace(ex.course_config, mirror_lateral=True)
        mirrored, mirrored_mask = ex._course_layers()
        self.assertFalse(mirrored_mask[mirrored.world_to_cell((3.4, -2.5))])
        self.assertTrue(mirrored_mask[mirrored.world_to_cell((3.4, 2.5))])
        ex.course_config = replace(ex.course_config, terminal_standoff_m=.8)
        shorter, shorter_mask = ex._course_layers()
        self.assertFalse(shorter_mask[shorter.world_to_cell((3.4, 2.5))])

    def test_new_obstacle_and_its_inflation_override_cached_geometry_immediately(self):
        ex = course()
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        source = ex.grid.value
        before, before_mask = ex._course_layers()
        point, nearby = (.45, 0.), (.25, 0.)
        self.assertTrue(before_mask[before.world_to_cell(nearby)])
        cells = source.classification.copy()
        cells[source.world_to_cell(point)] = OCCUPIED
        ex.grid.value = replace(source, classification=cells,
                                probability=np.where(cells == OCCUPIED, .9, .1))
        blocked, blocked_mask = ex._course_layers()
        self.assertFalse(blocked_mask[blocked.world_to_cell(point)])
        self.assertFalse(blocked_mask[blocked.world_to_cell(nearby)])
        ex.grid.value = source
        restored, restored_mask = ex._course_layers()
        self.assertTrue(restored_mask[restored.world_to_cell(nearby)])


if __name__ == '__main__':
    unittest.main()
