import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose, pose_from_transform


def decision(goal=(1., 0.), **extra):
    return dict(dict(state='track', reason='tracking_reachable_frontier',
                     scan_stamp_s=100., global_frame='odom', base_frame='base_link',
                     should_stop=False, waypoint_xy=list(goal)), **extra)


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.engine = IntentEngine()
        self.pose = Pose(0., 0., 0., 100.)

    def sample(self, payload=None, pose=None, now=100.1, wall=10.1):
        self.engine.ingest(payload if payload is not None else decision(), 10.)
        return self.engine.sample(now, wall, self.pose if pose is None else pose)

    def test_forward_output_without_any_robot_state(self):
        out = self.sample()
        self.assertTrue(out['valid'])
        self.assertEqual(out['relative_direction_deg'], 0.)
        self.assertEqual(out['vx_mps'], .2)
        self.assertEqual(out['speed_mps'], out['vx_mps'])
        self.assertEqual(out['wz_rps'], 0.)
        self.assertFalse(out['actuation_enabled'])

    def test_left_and_right_signs_and_curved_motion(self):
        left = self.sample(decision((1., 1.)))
        right = self.sample(decision((1., -1.)))
        self.assertAlmostEqual(left['relative_direction_deg'], 45.)
        self.assertAlmostEqual(right['relative_direction_deg'], -45.)
        self.assertGreater(left['wz_rps'], 0.)
        self.assertLess(right['wz_rps'], 0.)
        # Radius is 1m for (1, 1); keep v/w = 1 even at the yaw limit.
        self.assertAlmostEqual(left['vx_mps'], .1)
        self.assertGreater(left['vx_mps'], 0.)

    def test_latest_pose_recomputes_body_direction_for_fixed_world_goal(self):
        out = self.sample(decision((0., 1.)), Pose(0., 0., math.pi/2, 100.))
        self.assertAlmostEqual(out['relative_direction_rad'], 0.)
        self.assertAlmostEqual(out['vx_mps'], .2)
        self.assertEqual(out['source_stamp_s'], 100.)
        self.assertEqual(out['global_frame'], 'odom')

    def test_goal_behind_requests_rotation_not_reverse(self):
        out = self.sample(decision((-1., -.1)))
        self.assertEqual(out['vx_mps'], 0.)
        self.assertEqual(out['vy_mps'], 0.)
        self.assertEqual(out['wz_rps'], -.1)
        self.assertEqual(out['reason'], 'turning_to_waypoint')

    def test_waypoint_reached_has_valid_zero_suggestion(self):
        out = self.sample(decision((.05, 0.)))
        self.assertTrue(out['valid'])
        self.assertEqual(out['reason'], 'waypoint_reached')
        self.assertEqual(out['vx_mps'], 0.)
        self.assertEqual(out['wz_rps'], 0.)

    def test_approach_speed_decreases(self):
        near = self.sample(decision((.25, 0.)))
        far = self.sample(decision((1., 0.)))
        self.assertAlmostEqual(near['vx_mps'], .1)
        self.assertLess(near['vx_mps'], far['vx_mps'])

    def test_missing_plan_emits_explicit_invalid_zero(self):
        out = self.engine.sample(100., 10., self.pose)
        self.assertFalse(out['valid'])
        self.assertEqual(out['vx_mps'], 0.)
        self.assertIsNone(out['relative_direction_deg'])

    def test_stale_source_not_refreshed_by_status_heartbeat(self):
        self.sample()
        self.engine.ingest(decision(), 20.)
        out = self.engine.sample(110., 20.1, Pose(0., 0., 0., 110.))
        self.assertEqual(out['reason'], 'plan_data_stale')
        self.assertFalse(out['valid'])
        self.assertEqual(out['source_stamp_s'], 100.)
        self.assertEqual(out['stamp_s'], 110.)

    def test_stale_pose_and_future_pose_are_invalid(self):
        self.assertEqual(self.sample(pose=Pose(0., 0., 0., 97.))['reason'], 'pose_data_stale')
        self.assertEqual(self.sample(pose=Pose(0., 0., 0., 110.))['reason'], 'pose_stamp_in_future')

    def test_future_plan_is_invalid(self):
        self.assertEqual(self.sample(decision(scan_stamp_s=101.))['reason'], 'plan_stamp_in_future')

    def test_monotonic_reception_expiry_when_ros_time_not_advancing(self):
        self.sample()
        out = self.engine.sample(100.1, 15., self.pose)
        self.assertEqual(out['reason'], 'planner_not_updating')

    def test_missing_tf_recovers_automatically_without_reset(self):
        self.engine.ingest(decision(), 10.)
        out = self.engine.sample(100.1, 10.1)
        self.assertFalse(out['valid'])
        self.assertTrue(self.engine.sample(100.2, 10.2, self.pose)['valid'])

    def test_stop_and_failed_states_never_reuse_previous_goal(self):
        self.sample()
        for data in (decision(should_stop=True), decision(state='failed'),
                     decision(state='complete'), {'state': 'scan_rejected'}):
            out = self.sample(data)
            self.assertFalse(out['valid'])
            self.assertEqual(out['vx_mps'], 0.)
            self.assertEqual(out['wz_rps'], 0.)

    def test_bad_json_shape_and_nan_goal_emit_json_serializable_invalid(self):
        for data in ([], None, {'bad': 'object'}, decision((float('nan'), 0.)),
                     decision((True, 0.)), decision(scan_stamp_s=float('inf'))):
            self.engine.ingest(data, 10.)
            out = self.engine.sample(100.1, 10.1, self.pose)
            self.assertFalse(out['valid'])
            json.dumps(out, allow_nan=False)

    def test_frame_mismatch_does_not_compute_in_wrong_axes(self):
        out = self.sample(decision(base_frame='lidar'))
        self.assertEqual(out['reason'], 'planner_frame_mismatch')

    def test_pause_lasts_until_explicit_resume_and_does_not_rearm_anything(self):
        self.sample()
        self.engine.paused = True
        for step in (.1, .2, .3):
            self.engine.ingest(decision(), 10.+step)
            out = self.engine.sample(100.+step, 10.+step, self.pose)
            self.assertEqual(out['reason'], 'paused_by_request')
            self.assertEqual(out['vx_mps'], 0.)
        self.engine.paused = False
        out = self.engine.sample(100.4, 10.4, self.pose)
        self.assertTrue(out['valid'])
        self.assertFalse(out['actuation_enabled'])

    def test_clock_reset_discards_old_goal(self):
        self.sample()
        out = self.engine.sample(50., 10.3, Pose(0., 0., 0., 50.))
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], 'clock_changed_waiting_for_plan')
        self.engine.ingest(decision(scan_stamp_s=50.), 10.4)
        self.assertTrue(self.engine.sample(50.1, 10.4, Pose(0., 0., 0., 50.))['valid'])

    def test_quaternion_normalization_and_invalid_quaternion(self):
        t = NS(header=NS(stamp=NS(sec=100, nanosec=0)),
               transform=NS(translation=NS(x=1., y=2.), rotation=NS(x=0., y=0., z=2., w=2.)))
        pose = pose_from_transform(t)
        self.assertAlmostEqual(pose.yaw, math.pi/2)
        t.transform.rotation.z = t.transform.rotation.w = 0.
        with self.assertRaises(ValueError):
            pose_from_transform(t)

    def test_config_rejects_nonfinite_values(self):
        for kwargs in ({'max_speed_mps': float('nan')}, {'goal_tolerance_m': .5},
                       {'max_plan_age_s': 0.}, {'max_yaw_rate_rps': True}):
            with self.assertRaises(ValueError):
                IntentConfig(**kwargs)

    def test_huge_integer_stamp_does_not_crash_or_emit_nan(self):
        out = self.sample(decision(scan_stamp_s=10**400))
        self.assertFalse(out['valid'])
        json.dumps(out, allow_nan=False)

    def test_geometry_overflow_is_invalid_zero(self):
        out = self.sample(decision((1e308, 0.)), Pose(-1e308, 0., 0., 100.))
        self.assertFalse(out['valid'])
        self.assertEqual(out['vx_mps'], 0.)
        self.assertEqual(out['reason'], 'waypoint_geometry_overflow')
        json.dumps(out, allow_nan=False)

    def test_very_large_finite_quaternion_uses_stable_normalization(self):
        t = NS(header=NS(stamp=NS(sec=100, nanosec=0)),
               transform=NS(translation=NS(x=1., y=2.), rotation=NS(x=0., y=0., z=1e308, w=1e308)))
        self.assertAlmostEqual(pose_from_transform(t).yaw, math.pi/2)


if __name__ == '__main__':
    unittest.main()
