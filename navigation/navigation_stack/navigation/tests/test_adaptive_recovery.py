"""Adaptive protection radius and blocked-recovery behaviours."""
import math
import unittest

import numpy as np

from test_turn_return import (InputMap, scan, Pose2D, FREE, OCCUPIED, UNKNOWN,
    GridMapSnapshot, ExplorerConfig, OccupancyMapConfig, PlannerConfig,
    TraversabilityConfig)
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


def observed_course(known_to=None, occupied_cells=()):
    cells = np.full((150, 140), FREE, dtype=np.int8)
    probability = np.full(cells.shape, .1, dtype=np.float32)
    observed = np.ones(cells.shape, dtype=bool)
    if known_to is not None:
        rows, columns = np.indices(cells.shape)
        unknown = -1.+(columns+.5)*.05 > known_to
        cells[unknown] = UNKNOWN
        observed[unknown] = False
        probability[unknown] = .5
    for row, column in occupied_cells:
        cells[row, column] = OCCUPIED
        probability[row, column] = .9
    return GridMapSnapshot(probability=probability, observed=observed,
        classification=cells, resolution_m=.05, origin_xy=(-1., -4.))


def course(snapshot=None, **course_kwargs):
    cfg = ExplorerConfig(map=OccupancyMapConfig(resolution_m=.05),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5,
            path_clearance_weight=.75),
        bootstrap_scans=1, return_home_enabled=True, turnaround_fixed_180=True,
        turnaround_tolerance_deg=3., resume_unexplored_branches=True)
    ex = CourseExplorer(cfg, CourseConfig(**course_kwargs))
    ex.grid = InputMap(snapshot if snapshot is not None else observed_course())
    return ex


class AdaptiveRadiusTests(unittest.TestCase):
    def test_reduced_radius_rescues_pose_blocked_by_normal_inflation(self):
        # Cell centre (0.125, 0.275) sits 0.269 m from the pose cell centre:
        # inside the 0.315 m normal inflation, outside the 0.225 m reduced one.
        snapshot = observed_course(occupied_cells=((85, 22),))
        ex = course(snapshot, fallback_motion=True, adaptive_radius_enabled=True)
        decision = ex.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertFalse(decision.should_stop)
        self.assertEqual(decision.reason, 'course_tracking_to_junction')
        self.assertEqual(ex._adaptive_hold_until, 105.)

    def test_without_adaptive_radius_the_same_map_falls_back(self):
        snapshot = observed_course(occupied_cells=((85, 22),))
        ex = course(snapshot, fallback_motion=True)
        decision = ex.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertEqual(decision.reason, 'course_fallback_pose_not_in_known_free_space')


class RecoveryTests(unittest.TestCase):
    def test_persistent_fallback_backs_up_then_sweeps_then_resumes(self):
        ex = course(observed_course(known_to=0.0), fallback_motion=True,
            recover_enabled=True, recover_stuck_s=2., recover_back_m=.35,
            recover_sweep_deg=30.)
        self.assertEqual(ex.update(Pose2D(0., 0., 0.), scan(100.)).reason,
            'course_fallback_pose_not_in_known_free_space')
        self.assertEqual(ex.update(Pose2D(0., 0., 0.), scan(101.)).reason,
            'course_fallback_pose_not_in_known_free_space')
        backing = ex.update(Pose2D(0., 0., 0.), scan(102.1))
        self.assertEqual(backing.motion_mode, 'back_up')
        self.assertEqual(backing.reason, 'course_recover_back_up')
        self.assertFalse(backing.should_stop)
        sweep_right = ex.update(Pose2D(-.3, 0., 0.), scan(103.))
        self.assertEqual(sweep_right.motion_mode, 'turn_in_place')
        self.assertEqual(sweep_right.reason, 'course_recover_scan_sweep')
        self.assertAlmostEqual(sweep_right.target_yaw_rad, math.radians(30.), places=3)
        sweep_left = ex.update(Pose2D(-.3, 0., math.radians(30.)), scan(104.))
        self.assertAlmostEqual(sweep_left.target_yaw_rad, math.radians(-30.), places=3)
        sweep_home = ex.update(Pose2D(-.3, 0., math.radians(-30.)), scan(105.))
        self.assertAlmostEqual(sweep_home.target_yaw_rad, 0., places=6)
        resumed = ex.update(Pose2D(-.3, 0., 0.), scan(106.))
        self.assertIsNone(ex._recover_phase)
        self.assertTrue(resumed.reason.startswith('course_fallback_')
                        or resumed.reason.startswith('course_tracking_'))

    def test_zero_back_distance_sweeps_in_place_directly(self):
        ex = course(observed_course(known_to=0.0), fallback_motion=True,
            recover_enabled=True, recover_stuck_s=2., recover_back_m=0.,
            recover_sweep_deg=30.)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        ex.update(Pose2D(0., 0., 0.), scan(102.1))
        decision = ex.update(Pose2D(0., 0., 0.), scan(102.2))
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertEqual(decision.reason, 'course_recover_scan_sweep')

    def test_progress_during_fallback_defers_recovery(self):
        # Moving >= 0.20 m on fallback advice restarts the stuck window; only a
        # genuine halt inside the window may trigger back-up.
        ex = course(observed_course(known_to=0.0), fallback_motion=True,
            recover_enabled=True, recover_stuck_s=1., recover_back_m=.35,
            recover_sweep_deg=30.)
        self.assertTrue(ex.update(Pose2D(0., 0., 0.), scan(100.))
            .reason.startswith('course_fallback_'))
        self.assertTrue(ex.update(Pose2D(.25, 0., 0.), scan(101.))
            .reason.startswith('course_fallback_'))
        self.assertTrue(ex.update(Pose2D(.5, 0., 0.), scan(102.05))
            .reason.startswith('course_fallback_'))
        halted = ex.update(Pose2D(.5, 0., 0.), scan(103.2))
        self.assertEqual(halted.motion_mode, 'back_up')

    def test_scan_clock_reset_is_adopted_after_brief_rejection(self):
        # A driver restart that resets the clock leaves every later scan older
        # than the recorded maximum; after five rejections the new epoch is
        # adopted and the mission resumes instead of stopping forever.
        ex = course(observed_course(known_to=0.0), fallback_motion=True)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        for index in range(5):
            stalled = ex.update(Pose2D(0., 0., 0.), scan(50.+index*.01))
            self.assertEqual(stalled.reason, 'mission_scan_time_not_advancing')
        resumed = ex.update(Pose2D(0., 0., 0.), scan(50.06))
        self.assertNotEqual(resumed.reason, 'mission_scan_time_not_advancing')
        self.assertTrue(resumed.reason.startswith('course_fallback_'))

    def test_turnaround_continues_when_pose_cell_blocked(self):
        # Arriving at an endpoint turns on the fixed-180 pending turn; a pose
        # cell blocked by inflation (arm returns, unknown) must not freeze it.
        ex = course(fallback_motion=True, require_observed_turn_space=False)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        ex.update(Pose2D(1.6, -1.3, 0.), scan(101.))
        reached = ex.update(Pose2D(3.5, -2.5, 0.), scan(102.))
        self.assertEqual(reached.reason, 'course_stage_reached_right_outbound')
        ex.grid.value = observed_course(known_to=0.0)
        decision = ex.update(Pose2D(3.5, -2.5, 0.), scan(103.))
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertEqual(decision.reason, 'turnaround_fixed_180')

    def test_back_phase_times_out_when_dog_cannot_reverse(self):
        # Motion side clamps negative vx: the dog never reaches the retreat
        # point, so the back phase must give up and start the sweep.
        ex = course(observed_course(known_to=0.0), fallback_motion=True,
            recover_enabled=True, recover_stuck_s=1., recover_back_m=.35,
            recover_back_timeout_s=8., recover_sweep_deg=30.)
        ex.update(Pose2D(0., 0., 0.), scan(100.))
        backing = ex.update(Pose2D(0., 0., 0.), scan(101.5))
        self.assertEqual(backing.reason, 'course_recover_back_up')
        still_backing = ex.update(Pose2D(0., 0., 0.), scan(105.))
        self.assertEqual(still_backing.reason, 'course_recover_back_up')
        swept = ex.update(Pose2D(0., 0., 0.), scan(109.6))
        self.assertEqual(swept.motion_mode, 'turn_in_place')
        self.assertEqual(swept.reason, 'course_recover_scan_sweep')


class IntentRecoveryTests(unittest.TestCase):
    def payload(self, goal, motion_mode='track'):
        return dict(state='track', reason='tracking', scan_stamp_s=100.,
                    global_frame='odom', base_frame='base_link', should_stop=False,
                    waypoint_xy=list(goal), motion_mode=motion_mode)

    def sample(self, engine, goal, pose=None, motion_mode='track'):
        engine.ingest(self.payload(goal, motion_mode), 10.)
        return engine.sample(100.1, 10.1, pose if pose is not None else Pose(0., 0., 0., 100.))

    def test_back_up_mode_outputs_negative_vx_with_positive_speed(self):
        engine = IntentEngine()
        out = self.sample(engine, (-.5, 0.), motion_mode='back_up')
        self.assertTrue(out['valid'])
        self.assertEqual(out['reason'], 'recover_backing_up')
        self.assertAlmostEqual(out['vx_mps'], -.10)
        self.assertAlmostEqual(out['speed_mps'], .10)
        self.assertEqual(out['wz_rps'], 0.)

    def test_back_up_mode_reports_done_near_target(self):
        engine = IntentEngine()
        out = self.sample(engine, (-.03, 0.), motion_mode='back_up')
        self.assertTrue(out['valid'])
        self.assertEqual(out['reason'], 'recover_back_up_done')
        self.assertEqual(out['vx_mps'], 0.)

    def test_near_bearing_ninety_rotates_instead_of_stalling(self):
        engine = IntentEngine(IntentConfig(turn_in_place_enter_deg=100.))
        out = self.sample(engine, (0., 1.))
        self.assertTrue(out['valid'])
        self.assertEqual(out['reason'], 'turning_to_waypoint')
        self.assertLess(out['vx_mps'], 1e-6)
        self.assertGreater(out['wz_rps'], .09)


if __name__ == '__main__':
    unittest.main()
