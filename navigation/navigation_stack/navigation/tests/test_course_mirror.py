"""Physical left/right reflection, with unchanged real-world ROS coordinates."""
import math
from pathlib import Path
import unittest

import numpy as np

from test_course_mission import course, observed_course
from test_turn_return import scan, payload, Pose2D, Pose, FREE, UNKNOWN
from test_motion_guard import message
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer
from navi_intent_core.exploration.turn_return import angle_error
from navi_intent_ros.guarded_intent_core import GuardedIntentEngine
from navi_intent_ros.intent_core import IntentConfig
from navi_intent_ros.motion_guard import MotionGuard


class MirrorCourseTests(unittest.TestCase):
    def test_physical_waypoints_and_open_end_stop_planes_are_reflected(self):
        ex = course(mirror_lateral=True)
        np.testing.assert_allclose(ex._course_routes[0][-1], (1.6, 1.3))
        np.testing.assert_allclose(ex._course_routes[1][-1], (3.5, 2.5))
        np.testing.assert_allclose(ex._course_routes[3][-1], (3.4, -1.))
        for x, y in ((3.5, 2.5), (3.4, -1.), (1.6, 1.3)):
            self.assertTrue(ex.point_allowed(x, y))
        for x, y in ((3.51, 2.5), (3.4, -1.01), (1.6, -1.3)):
            self.assertFalse(ex.point_allowed(x, y))
        np.testing.assert_allclose(ex._clip_route_to_stop_planes(
            np.array(((3.52, 2.5), (3.4, -1.02)))), ((3.5, 2.5), (3.4, -1.)))

    def test_reflection_uses_starting_heading_at_arbitrary_world_pose(self):
        ex = CourseExplorer(course().config, CourseConfig(mirror_lateral=True))
        ex.reset(Pose2D(10., 20., math.pi/2))
        np.testing.assert_allclose(ex._course_routes[1][-1], (7.5, 23.5))
        np.testing.assert_allclose(ex._course_routes[3][-1], (11., 23.4))
        self.assertTrue(ex.point_allowed(7.5, 23.5))
        self.assertFalse(ex.point_allowed(7.5, 23.51))
        self.assertEqual(ex.mission_metadata()['course_anchor_xy_yaw'], (10., 20., math.pi/2))
        self.assertIs(ex.mission_metadata()['course_mirror_lateral'], True)

    def test_mirrored_planning_keeps_real_map_and_unknown_space_unchanged(self):
        ex = course(observed_course(.6), mirror_lateral=True)
        before = ex.grid.snapshot()
        original = before.classification.copy()
        planning = ex._planning_snapshot()
        np.testing.assert_array_equal(before.classification, original)
        self.assertFalse(np.any((original == UNKNOWN) & (planning.classification == FREE)))
        self.assertEqual(before.origin_xy, planning.origin_xy)
        # Independent known map, fully observed: the allowed arm really moves
        # to +Y; this is not a reflection of published sensor/map data.
        ex = course(mirror_lateral=True)
        snapshot, mask = ex._course_layers()
        self.assertTrue(mask[snapshot.world_to_cell((1.6, 1.3))])
        self.assertFalse(mask[snapshot.world_to_cell((1.6, -1.3))])

    def test_guard_uses_same_mirror_and_retains_physical_positive_left_sign(self):
        ex = course(mirror_lateral=True)
        guard = MotionGuard()
        guard.ingest(message(np.zeros((160, 160), dtype=np.int8)))
        engine = GuardedIntentEngine(IntentConfig(), guard)
        data = dict(state='track', should_stop=False, reason='course_progress',
            scan_stamp_s=100., global_frame='odom', base_frame='base_link',
            waypoint_xy=[1.6, 1.8], **ex.mission_metadata())
        engine.ingest(data, 100.)
        pose = Pose(1.6, 1.3, math.pi/2-.1, 100.)
        record = engine.sample(100., 100., pose)
        self.assertTrue(record['valid'], record['reason'])
        self.assertGreater(record['vx_mps'], 0.)
        self.assertGreater(record['wz_rps'], 0.)
        # A stale unmirrored boundary cannot approve this physical branch.
        engine.ingest(dict(data, course_mirror_lateral=False), 100.)
        record = engine.sample(100., 100., pose)
        self.assertFalse(record['valid'])
        self.assertEqual(record['reason'], 'motion_outside_allowed_region')
        self.assertEqual((record['vx_mps'], record['wz_rps']), (0., 0.))

    def test_mirrored_both_endpoints_turn_180_then_return_home(self):
        ex = course(mirror_lateral=True)
        ex.update(Pose2D(1.6, 1.3, math.pi/2), scan(101.))
        ex.update(Pose2D(3.5, 2.5, 0.), scan(102.))
        turn = ex.update(Pose2D(3.5, 2.5, 0.), scan(102.1))
        self.assertEqual(turn.motion_mode, 'turn_in_place')
        self.assertEqual(turn.turn_direction, -1)
        self.assertAlmostEqual(abs(angle_error(turn.target_yaw_rad, 0.)), math.pi)
        guard = MotionGuard()
        msg = message(np.zeros((160, 160), dtype=np.int8))
        msg.header.stamp.sec = 102
        guard.ingest(msg)
        engine = GuardedIntentEngine(IntentConfig(), guard)
        engine.ingest(payload(ex, turn, 102.1), 102.1)
        record = engine.sample(102.1, 102.1, Pose(3.5, 2.5, 0., 102.1))
        self.assertTrue(record['valid'], record['reason'])
        self.assertEqual(record['vx_mps'], 0.)
        self.assertLess(record['wz_rps'], 0.)
        # Target stays locked while the actual dog rotates.
        partial = ex.update(Pose2D(3.5, 2.5, -.4), scan(102.2))
        self.assertEqual(partial.target_yaw_rad, turn.target_yaw_rad)
        ex.update(Pose2D(3.5, 2.5, -math.pi), scan(103.))
        ex.update(Pose2D(1.6, 1.3, -math.pi/2), scan(104.))
        ex.update(Pose2D(3.4, -1., -math.pi/2), scan(105.))
        self.assertEqual(ex._course_completed, ['right', 'left'])
        ex.update(Pose2D(3.4, -1., math.pi/2), scan(106.))
        ex.update(Pose2D(1.6, 1.3, math.pi), scan(107.))
        final = ex.update(Pose2D(0., 0., math.pi), scan(108.))
        self.assertEqual(ex.mission_phase, 'home_reached')
        self.assertTrue(final.should_stop)

    def test_mirror_parameter_rejects_truthy_strings_and_numbers(self):
        for bad in ('false', 'true', 0, 1, None):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                CourseConfig(mirror_lateral=bad)

    def test_original_course_entry_now_selects_mirror_without_extra_arguments(self):
        root = Path(__file__).resolve().parents[1]
        script = (root/'run_course.sh').read_text(encoding='utf-8')
        self.assertIn('src/navi_intent_ros/config/course_layout.yaml', script)
        profile = (root/'src/navi_intent_ros/config/course_layout.yaml').read_text(encoding='utf-8')
        self.assertIn('    course_mirror_lateral: true\n', profile)
        self.assertIn('    course_width_m: 0.90\n', profile)


if __name__ == '__main__':
    unittest.main()
