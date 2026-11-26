"""A geometrically checked straight escape must not become a tracking arc."""
import math
import unittest

from test_intent_core import decision
from navi_intent_ros.intent_core import (
    INTENT_V1_FIELDS, IntentConfig, IntentEngine, Pose, public_intent_record,
)


class ForwardEscapeIntentTests(unittest.TestCase):
    def sample(self, goal=(.2, 0.), pose=None, mode='forward_straight', stamp=100.,
               origin=(0., 0., 0.)):
        engine = IntentEngine(IntentConfig(max_speed_mps=.05,
            goal_tolerance_m=.05, slowdown_distance_m=.25))
        engine.ingest(decision(goal, motion_mode=mode, scan_stamp_s=stamp,
                               decision_pose_xy_yaw=origin), 10.)
        return engine.sample(100.1, 10.1, pose or Pose(0., 0., 0., 100.))

    def test_forward_escape_is_forward_and_has_exactly_zero_yaw(self):
        out = self.sample()
        self.assertTrue(out['valid'])
        self.assertGreater(out['vx_mps'], 0.)
        self.assertLessEqual(out['vx_mps'], .05)
        self.assertEqual(out['wz_rps'], 0.)

    def test_small_new_tf_yaw_never_adds_curvature(self):
        for yaw in (-math.radians(.3), math.radians(.3)):
            with self.subTest(yaw=yaw):
                out = self.sample(pose=Pose(.01, 0., yaw, 100.05))
                self.assertTrue(out['valid'])
                self.assertGreater(out['vx_mps'], 0.)
                self.assertEqual(out['wz_rps'], 0.)

    def test_later_tf_heading_or_lateral_change_requires_a_new_checked_ray(self):
        for pose in (Pose(0., 0., math.radians(1.), 100.05),
                     Pose(0., .005, 0., 100.05), Pose(.3, 0., 0., 100.05)):
            with self.subTest(pose=pose):
                out = self.sample(pose=pose)
                self.assertFalse(out['valid'])
                self.assertEqual(out['reason'], 'forward_escape_needs_revalidation')
                self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_diagonal_escape_cannot_be_executed_as_a_forward_arc(self):
        out = self.sample(goal=(.1767766953, .1767766953))
        self.assertFalse(out['valid'])
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_lateral_tf_pointing_at_goal_is_still_a_different_ray(self):
        pose = Pose(0., .005, math.atan2(-.005, .2), 100.05)
        out = self.sample(pose=pose)
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], 'forward_escape_needs_revalidation')
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_missing_or_invalid_original_ray_never_moves(self):
        for origin in (None, [], (0., 0., float('nan')), (True, 0., 0.)):
            with self.subTest(origin=origin):
                out = self.sample(origin=origin)
                self.assertFalse(out['valid'])
                self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_small_new_tf_displacement_stays_in_reserved_ray_tube(self):
        out = self.sample(pose=Pose(.02, .001, -.002, 100.05))
        self.assertTrue(out['valid'])
        self.assertGreater(out['vx_mps'], 0.)
        self.assertEqual(out['wz_rps'], 0.)

    def test_rotated_source_ray_is_supported(self):
        out = self.sample(goal=(1., 2.2), origin=(1., 2., math.pi/2),
                          pose=Pose(1., 2.01, math.pi/2, 100.05))
        self.assertTrue(out['valid'])
        self.assertGreater(out['vx_mps'], 0.)
        self.assertEqual(out['wz_rps'], 0.)

    def test_original_ray_cannot_change_under_same_decision_id(self):
        engine = IntentEngine()
        payload = decision((.2, 0.), motion_mode='forward_straight',
            decision_pose_xy_yaw=[0., 0., 0.], decision_id=1)
        engine.ingest(payload, 10.)
        engine.ingest(dict(payload, decision_pose_xy_yaw=[0., .005, -.025]), 10.1)
        out = engine.sample(100.1, 10.1, Pose(0., 0., 0., 100.))
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], 'planner_decision_changed_without_new_id')

    def test_ordinary_curved_track_is_preserved(self):
        out = self.sample(goal=(.4, .15), mode='track')
        self.assertTrue(out['valid'])
        self.assertGreater(out['vx_mps'], 0.)
        self.assertGreater(out['wz_rps'], 0.)

    def test_escape_retains_timestamp_and_stop_checks(self):
        out = self.sample(stamp=90.)
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], 'plan_data_stale')
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_public_v1_schema_stays_unchanged(self):
        out = public_intent_record(self.sample())
        self.assertEqual(tuple(out), INTENT_V1_FIELDS)
        self.assertNotIn('motion_mode', out)
        self.assertEqual(out['schema'], 'navi-intent-v1')


if __name__ == '__main__':
    unittest.main()
