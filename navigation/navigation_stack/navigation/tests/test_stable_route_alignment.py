"""Continuous corner execution: fresh geometry, no settle/short-step state machine.

Synthetic observed maps isolate regressions; these are not physical field replays.
"""
from dataclasses import replace
import math
import unittest
import numpy as np

import test_junction_geometry_integration as integration
from test_route_alignment import scene, obstacle
from test_continuous_forward_escape import ingest
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.types import FREE, UNKNOWN
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_ros.intent_core import IntentEngine, IntentConfig, Pose


class StableRouteAlignmentTests(unittest.TestCase):
    def setup_scene(self, yaw=0., degrees=75.):
        value = scene(.02, (-1.01, -1.01), 101)
        pose = Pose2D(0., 0., yaw)
        angle = math.radians(degrees)
        waypoint = (.45*math.cos(angle), .45*math.sin(angle))
        ex, mask = integration.JunctionGeometryIntegrationTests().make(value, waypoint)
        ex._route_cache['source_stamp'] = 100.
        ex._selected_id = 'frontier_3'
        raw = ex._motion(pose, 'continuous_revisit_pending_branch', waypoint=waypoint)
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1,
                                          max_plan_age_s=.8, max_pose_age_s=.5))
        return ex, value, mask, pose, raw, engine

    def sample(self, ex, value, mask, pose, raw, engine, stamp):
        ex._last_sensor_stamp = stamp
        result = ex._finish(ex._guard_tracking_route(pose, raw, value, mask))
        return result, ingest(engine, ex, result, pose, stamp, stamp-100.)

    def test_same_branch_replans_cannot_reverse_committed_corner(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        held = raw.waypoint_xy
        pose = replace(pose, yaw=math.radians(15.))
        for i, degrees in enumerate((-35., 45., -20., 80., -60.)):
            angle = math.radians(degrees)
            candidate = replace(raw, waypoint_xy=(.45*math.cos(angle), .45*math.sin(angle)))
            ex._route_cache['goal'] = (2.+.05*i, .9)
            result, intent = self.sample(ex, value, mask, pose, candidate, engine, 100.1+i*.1)
            self.assertTrue(intent['valid'])
            self.assertEqual(intent['vx_mps'], 0.)
            self.assertGreater(intent['wz_rps'], 0.)
            self.assertEqual(ex._tracking_action['waypoint'], held)

    def test_open_bend_tracks_continuously_like_precenter_controller(self):
        ex, value, mask, pose, raw, engine = self.setup_scene(degrees=35.)
        result, intent = self.sample(ex, value, mask, pose, raw, engine, 100.)
        self.assertTrue(intent['valid'])
        self.assertGreater(intent['vx_mps'], 0.)
        self.assertGreater(intent['wz_rps'], 0.)
        self.assertEqual(result.motion_mode, 'track')
        self.assertIsNone(ex._tracking_action)

    def test_clear_turn_releases_immediately_without_zero_settle(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        pose = replace(pose, yaw=math.radians(50.))
        result, intent = self.sample(ex, value, mask, pose, raw, engine, 100.1)
        self.assertTrue(intent['valid'])
        self.assertGreater(intent['vx_mps'], 0.)
        self.assertEqual(result.motion_mode, 'track')
        self.assertEqual(ex._tracking_action['phase'], 'advance')

    def test_fresh_observations_at_point_four_seconds_do_not_reset_progress(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        pose = replace(pose, yaw=math.radians(65.))
        for stamp in (100.4, 100.8, 101.2, 101.6):
            result, intent = self.sample(ex, value, mask, pose, raw, engine, stamp)
            self.assertTrue(intent['valid'])
            self.assertGreater(intent['vx_mps'], 0.)
            self.assertEqual(result.motion_mode, 'track')

    def test_stale_plan_still_cannot_be_kept_alive_by_command_timer(self):
        ex, value, mask, pose, raw, engine = self.setup_scene(degrees=0.)
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        out = engine.sample(101.1, 1.1, Pose(pose.x, pose.y, pose.yaw, 101.1))
        self.assertFalse(out['valid'])
        self.assertEqual(out['vx_mps'], 0.)

    def test_owner_change_releases_old_waypoint_immediately(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        ex._selected_id = 'frontier_4'
        raw = replace(raw, waypoint_xy=(.1, -.4))
        result, intent = self.sample(ex, value, mask, pose, raw, engine, 100.1)
        self.assertTrue(intent['valid'])
        self.assertLess(intent['wz_rps'], 0.)
        self.assertEqual(ex._tracking_action['waypoint'], raw.waypoint_xy)

    def test_new_obstacle_cancels_held_target(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        obstacle(value, raw.waypoint_xy)
        mask = (value.classification == FREE) & ~inflate_occupied(value, ex.config.traversability)
        before = value.classification.copy()
        result, intent = self.sample(ex, value, mask, pose, replace(raw, waypoint_xy=(.35, -.35)), engine, 100.1)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_committed_route_blocked')
        self.assertFalse(intent['valid'])
        self.assertIsNone(ex._tracking_action)
        np.testing.assert_array_equal(value.classification, before)

    def test_unknown_future_segment_blocks_translation_but_not_clear_turn(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        obstacle(value, tuple(.7*x for x in raw.waypoint_xy), UNKNOWN)
        result, intent = self.sample(ex, value, mask, pose, raw, engine, 100.1)
        self.assertEqual(result.motion_mode, 'turn_in_place')
        self.assertTrue(intent['valid'])
        self.assertEqual(intent['vx_mps'], 0.)
        pose = replace(pose, yaw=math.atan2(raw.waypoint_xy[1], raw.waypoint_xy[0]))
        result, intent = self.sample(ex, value, mask, pose, raw, engine, 100.2)
        self.assertTrue(result.should_stop)
        self.assertFalse(intent['valid'])

    def test_progress_releases_pin_instead_of_issuing_short_straight_pulses(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        pose = replace(pose, yaw=math.radians(75.))
        self.sample(ex, value, mask, pose, raw, engine, 100.1)
        self.assertEqual(ex._tracking_action['advance_origin'], (0., 0.))
        pose = replace(pose, x=.10*math.cos(pose.yaw), y=.10*math.sin(pose.yaw))
        candidate = replace(raw, waypoint_xy=(.45, -.2))
        result, intent = self.sample(ex, value, mask, pose, candidate, engine, 100.2)
        self.assertEqual(result.waypoint_xy, raw.waypoint_xy)
        self.assertGreater(intent['vx_mps'], 0.)
        pose = replace(pose, x=.16*math.cos(pose.yaw), y=.16*math.sin(pose.yaw))
        self.sample(ex, value, mask, pose, candidate, engine, 100.3)
        self.assertEqual(ex._tracking_action['waypoint'], candidate.waypoint_xy)

    def test_clear_straight_route_has_no_extra_action(self):
        ex, value, mask, pose, raw, engine = self.setup_scene(degrees=0.)
        result, intent = self.sample(ex, value, mask, pose, raw, engine, 100.)
        self.assertGreater(intent['vx_mps'], 0.)
        self.assertIsNone(ex._tracking_action)
        self.assertEqual(result, raw)

    def test_recovery_cancel_clears_local_action(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        self.assertIsNotNone(ex._tracking_action)
        ex._cancel_recovery()
        self.assertIsNone(ex._tracking_action)

    def test_failed_recovery_does_not_reuse_pin_for_new_target(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        ex._phase = 'forward'
        ex._recovery_target = (.8, .8)
        self.sample(ex, value, mask, pose, raw, engine, 100.)
        self.assertEqual(ex._tracking_action['owner'], ('recovery', 'frontier_3', (.8, .8)))
        ex._fail_forward_recovery(pose, 'test_no_progress')
        self.assertIsNone(ex._tracking_action)

    def test_recovery_handoff_uses_same_waypoint_without_settle(self):
        ex, value, mask, pose, raw, engine = self.setup_scene()
        ex._phase = 'forward'
        ex._recovery_target = (.8, .8)
        ex._last_sensor_stamp = 100.
        result = ex._align_junction_route(pose, raw, value, mask, recovery_route=True)
        yaw = result.target_yaw_rad
        candidate = replace(raw, waypoint_xy=(.4, -.3))
        result = ex._align_junction_route(pose, candidate, value, mask, recovery_route=True)
        self.assertAlmostEqual(result.target_yaw_rad, yaw)
        pose = replace(pose, yaw=yaw)
        ex._last_sensor_stamp = 100.1
        result = ex._finish(ex._align_junction_route(pose, candidate, value, mask, recovery_route=True))
        intent = ingest(engine, ex, result, pose, 100.1, .1)
        self.assertTrue(intent['valid'])
        self.assertGreater(intent['vx_mps'], 0.)
        self.assertEqual(result.waypoint_xy, raw.waypoint_xy)


if __name__ == '__main__':
    unittest.main()
