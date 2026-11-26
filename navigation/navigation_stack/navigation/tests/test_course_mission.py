"""The dimensioned open-end course, using live-map inputs and old intent fields."""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_turn_return import (InputMap, scan, payload, Pose2D, Pose, IntentEngine,
    FREE, OCCUPIED, UNKNOWN, GridMapSnapshot, ExplorerConfig, OccupancyMapConfig,
    PlannerConfig, TraversabilityConfig)
from navi_intent_core.exploration.course_mission import (
    CourseConfig, CourseExplorer, course_point_allowed, course_allowed_points)
from navi_intent_core.exploration.turn_return import angle_error
from navi_intent_core.exploration.traversability import traversable_mask
from navi_intent_ros.intent_core import IntentConfig


def observed_course(known_to=None):
    # All FREE is an externally supplied ideal measured map, never generated
    # or installed by CourseExplorer. The mission must still visit both arms.
    cells = np.full((150, 140), FREE, dtype=np.int8)
    if known_to is not None:
        rows, columns = np.indices(cells.shape)
        cells[-1.+(columns+.5)*.05 > known_to] = UNKNOWN
    return GridMapSnapshot(probability=np.where(cells == FREE, .1, .5),
        observed=cells != UNKNOWN, classification=cells, resolution_m=.05,
        origin_xy=(-1., -4.))


def course(snapshot=None, mirror_lateral=False):
    cfg = ExplorerConfig(map=OccupancyMapConfig(resolution_m=.05),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5,
            path_clearance_weight=.75),
        bootstrap_scans=1, return_home_enabled=True, turnaround_fixed_180=True,
        turnaround_tolerance_deg=3., resume_unexplored_branches=True)
    ex = CourseExplorer(cfg, CourseConfig(mirror_lateral=mirror_lateral))
    ex.grid = InputMap(snapshot if snapshot is not None else observed_course())
    ex.update(Pose2D(0., 0., 0.), scan(100.))
    return ex


class CourseGeometryTests(unittest.TestCase):
    def test_expected_centreline_anchors_and_stop_planes(self):
        ex = course()
        np.testing.assert_allclose(ex._course_routes[0][-1], (1.6, -1.3))
        np.testing.assert_allclose(ex._course_routes[1][-1], (3.5, -2.5))
        np.testing.assert_allclose(ex._course_routes[3][-1], (3.4, 1.))
        self.assertTrue(ex.point_allowed(3.5, -2.5))
        self.assertFalse(ex.point_allowed(3.51, -2.5))
        self.assertTrue(ex.point_allowed(3.4, 1.))
        self.assertFalse(ex.point_allowed(3.4, 1.01))
        # The right exit's plane cannot slice through the left upper arm.
        self.assertTrue(ex.point_allowed(3.7, .5))
        self.assertFalse(ex.point_allowed(.5, 1.))

    def test_anchor_translation_rotation_and_public_guard_are_consistent(self):
        ex = CourseExplorer(course().config)
        ex.reset(Pose2D(10., 20., math.pi/2))
        # Mock map reset is not needed for this pure anchored-geometry test.
        np.testing.assert_allclose(ex._course_routes[1][-1], (12.5, 23.5))
        for local in ((3.5, -2.5), (3.51, -2.5), (1.6, -1.3), (3.4, 1.01)):
            world = (10.-local[1], 20.+local[0])
            expected = course_point_allowed(*local, (0., 0., 0.))
            self.assertEqual(expected, ex.point_allowed(*world))
        self.assertEqual(ex.mission_metadata()['course_anchor_xy_yaw'], (10., 20., math.pi/2))

    def test_margin_is_a_physical_footprint_without_double_stop_standoff(self):
        self.assertTrue(course_point_allowed(.4, 0., (0., 0., 0.), margin_m=.28))
        self.assertFalse(course_point_allowed(.4, .2, (0., 0., 0.), margin_m=.28))
        self.assertTrue(course_point_allowed(3.5, -2.5, (0., 0., 0.), margin_m=.28))

    def test_planning_copy_never_turns_unknown_into_free_or_changes_raw_map(self):
        ex = course(observed_course(.6))
        original = ex.grid.snapshot().classification.copy()
        planning = ex._planning_snapshot()
        np.testing.assert_array_equal(ex.grid.snapshot().classification, original)
        self.assertFalse(np.any((original == UNKNOWN) & (planning.classification == FREE)))
        self.assertTrue(np.any((original == FREE) & (planning.classification == OCCUPIED)))


class CourseMissionTests(unittest.TestCase):
    def test_fully_observed_map_visits_both_open_endpoints_then_home(self):
        ex = course()
        # Zero unknown frontier is not equivalent to physically traversing.
        self.assertFalse(np.any(ex.grid.snapshot().classification == UNKNOWN))
        ex.update(Pose2D(1.6, -1.3, -math.pi/2), scan(101.))
        self.assertEqual(ex._course_index, 1)
        ex.update(Pose2D(3.5, -2.5, 0.), scan(102.))
        self.assertEqual(ex._course_completed, ['right'])
        decision = ex.update(Pose2D(3.5, -2.5, 0.), scan(102.1))
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(abs(angle_error(decision.target_yaw_rad, 0.)), math.pi)
        ex.update(Pose2D(3.5, -2.5, math.pi), scan(103.))
        ex.update(Pose2D(1.6, -1.3, math.pi/2), scan(104.))
        self.assertEqual(ex._course_index, 3)
        ex.update(Pose2D(3.4, 1., math.pi/2), scan(105.))
        self.assertEqual(ex._course_completed, ['right', 'left'])
        ex.update(Pose2D(3.4, 1., -math.pi/2), scan(106.))
        ex.update(Pose2D(1.6, -1.3, -math.pi/2), scan(107.))
        self.assertEqual(ex._course_index, 5)
        decision = ex.update(Pose2D(0., 0., math.pi), scan(108.))
        self.assertTrue(decision.should_stop)
        self.assertEqual(ex.mission_phase, 'home_reached')
        before = ex.grid.scan_count
        ex.update(Pose2D(0., 0., math.pi), scan(109.))
        self.assertEqual(ex.grid.scan_count, before+1)
        self.assertEqual(ex._course_completed, ['right', 'left'])

    def test_unknown_stage_target_only_approaches_known_prefix(self):
        ex = course(observed_course(.65))
        decision = ex.update(Pose2D(.1, 0., 0.), scan(101.))
        self.assertFalse(decision.should_stop, decision.reason)
        self.assertLessEqual(decision.waypoint_xy[0], .65)
        self.assertLessEqual(ex._course_progress_goal[0], .65)
        self.assertEqual(ex._course_index, 0)
        for point in decision.path_xy:
            cell = ex.grid.snapshot().world_to_cell(point)
            self.assertEqual(ex.grid.snapshot().classification[cell], FREE)

    def test_new_scans_extend_progress_without_changing_anchor_or_resetting_map(self):
        ex = course(observed_course(.65))
        anchor = ex.course_anchor_xy_yaw
        old_map = ex.grid
        old_goal = ex._course_progress_goal
        ex.grid.value = observed_course()
        decision = ex.update(Pose2D(.2, 0., 0.), scan(101.))
        self.assertFalse(decision.should_stop, decision.reason)
        self.assertGreater(ex._course_progress_goal[0], old_goal[0])
        self.assertEqual(ex.course_anchor_xy_yaw, anchor)
        self.assertIs(ex.grid, old_map)

    def test_known_goal_island_cannot_bridge_an_unknown_gap(self):
        snapshot = observed_course(.65)
        goal = snapshot.world_to_cell((1.6, -1.3))
        snapshot.classification[goal[0]-8:goal[0]+9, goal[1]-8:goal[1]+9] = FREE
        ex = course(snapshot)
        decision = ex.update(Pose2D(.1, 0., 0.), scan(101.))
        self.assertFalse(decision.should_stop, decision.reason)
        self.assertLessEqual(ex._course_progress_goal[0], .65)
        for point in decision.path_xy:
            self.assertEqual(snapshot.classification[snapshot.world_to_cell(point)], FREE)

    def test_real_scan_fusion_records_free_cells_without_any_supplied_course_map(self):
        ex = CourseExplorer(course().config)
        before = np.count_nonzero(ex.grid.snapshot().classification == FREE)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        ex.update(Pose2D(0., 0., 0.), scan(100.1))
        after = np.count_nonzero(ex.grid.snapshot().classification == FREE)
        self.assertGreater(after, before)
        raw = ex.grid.snapshot()
        self.assertEqual(raw.classification[raw.world_to_cell((3.5, -2.5))], UNKNOWN)
        self.assertEqual(ex.home_xy, (0., 0.))

    def test_outside_or_beyond_either_stop_plane_is_zero_advice_and_keeps_mapping(self):
        for x, y in ((.4, 1.), (3.51, -2.5), (3.4, 1.01)):
            ex = course()
            before = ex.grid.scan_count
            decision = ex.update(Pose2D(x, y, 0.), scan(101.))
            self.assertTrue(decision.should_stop)
            self.assertIn('outside_allowed', decision.reason)
            self.assertEqual(ex.grid.scan_count, before+1)
            engine = IntentEngine()
            engine.ingest(payload(ex, decision, 101.), 101.)
            advice = engine.sample(101., 101., Pose(x, y, 0., 101.))
            self.assertEqual((advice['vx_mps'], advice['wz_rps']), (0., 0.))

    def test_short_exact_goal_chord_is_not_blocked_by_25cm_minimum_waypoint(self):
        ex = course()
        ex.update(Pose2D(1.6, -1.3, -math.pi/2), scan(101.))
        decision = ex.update(Pose2D(3.30, -2.5, 0.), scan(102.))
        self.assertFalse(decision.should_stop, decision.reason)
        np.testing.assert_allclose(decision.waypoint_xy, (3.5, -2.5))
        self.assertEqual(ex._course_completed, [])

    def test_fixed_half_turn_survives_collection_motion_and_changed_yaw(self):
        ex = course()
        ex.update(Pose2D(1.6, -1.3, -math.pi/2), scan(101.))
        ex.update(Pose2D(3.5, -2.5, .2), scan(102.))
        a = ex.update(Pose2D(3.5, -2.5, .2), scan(103.))
        b = ex.update(Pose2D(3.45, -2.5, .5), scan(104.))
        self.assertEqual(a.target_yaw_rad, b.target_yaw_rad)
        self.assertEqual(ex._course_completed, ['right'])
        self.assertEqual(b.motion_mode, 'turn_in_place')

    def test_old_velocity_fields_reach_terminal_and_start_locked_turn_closed_loop(self):
        ex = course()
        ex.update(Pose2D(1.6, -1.3, -math.pi/2), scan(101.))
        engine = IntentEngine(IntentConfig(goal_tolerance_m=.05))
        x, y, yaw, stamp = 3.25, -2.5, 0., 102.
        for _ in range(300):
            decision = ex.update(Pose2D(x, y, yaw), scan(stamp))
            engine.ingest(payload(ex, decision, stamp), stamp)
            advice = engine.sample(stamp, stamp, Pose(x, y, yaw, stamp))
            self.assertTrue(ex.point_allowed(x, y))
            if advice['wz_rps'] > 0 and ex.mission_phase == 'turnaround':
                self.assertEqual(advice['vx_mps'], 0.)
                self.assertEqual(ex._course_completed, ['right'])
                self.assertLessEqual(abs(x-3.5), .1+1.e-6)
                self.assertGreaterEqual(4.-x, .5)
                break
            dt = .1
            x += advice['vx_mps']*dt*math.cos(yaw)
            y += advice['vx_mps']*dt*math.sin(yaw)
            yaw += advice['wz_rps']*dt
            stamp += dt
        else:
            self.fail('terminal approach stalled before the fixed half-turn')

    def test_rotation_requires_known_free_footprint_and_does_not_retarget(self):
        ex = course()
        ex.update(Pose2D(1.6, -1.3, -math.pi/2), scan(101.))
        ex.update(Pose2D(3.5, -2.5, 0.), scan(102.))
        locked = ex._turn_yaw
        raw = ex.grid.snapshot()
        raw.classification[raw.world_to_cell((3.5, -2.25))] = UNKNOWN
        decision = ex.update(Pose2D(3.5, -2.5, .5), scan(103.))
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason, 'turnaround_space_not_known_free')
        self.assertEqual(ex._turn_yaw, locked)

    def test_terminal_external_stop_stays_stopped_with_live_map(self):
        ex = course()
        ex.request_stop('operator')
        before = ex.grid.scan_count
        decision = ex.update(Pose2D(.1, 0., 0.), scan(101.))
        self.assertTrue(decision.should_stop)
        self.assertEqual(ex.mission_phase, 'stopped')
        self.assertEqual(ex.grid.scan_count, before+1)


if __name__ == '__main__':
    unittest.main()
