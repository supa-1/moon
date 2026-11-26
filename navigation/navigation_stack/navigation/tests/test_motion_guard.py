"""Finite-footprint, freshness and curved-motion regressions without ROS."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.motion_guard import MotionGuard
from navi_intent_ros.intent_core import IntentEngine, Pose


def message(cells=None, origin=(-2., -2.), resolution=.05):
    cells = np.zeros((80, 80), dtype=np.int8) if cells is None else cells
    return NS(header=NS(frame_id='odom', stamp=NS(sec=100, nanosec=0)),
              info=NS(resolution=resolution, width=cells.shape[1], height=cells.shape[0],
                      origin=NS(position=NS(x=origin[0], y=origin[1], z=0.),
                                orientation=NS(x=0., y=0., z=0., w=1.))),
              data=cells.ravel().tolist())


def record(vx=.1, vy=0., wz=0.):
    return dict(valid=True, global_frame='odom', vx_mps=vx, vy_mps=vy, wz_rps=wz)


class MotionGuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = MotionGuard()
        self.assertIsNone(self.guard.ingest(message()))
        self.pose = Pose(0., 0., 0., 100.)

    def test_free_space_accepts_straight_curved_and_rotating_suggestions(self):
        for command in (record(), record(.06, 0., .1), record(0., 0., .1), record(0., .1, 0.)):
            with self.subTest(command=command):
                self.assertIsNone(self.guard.check(command, self.pose, 100.))

    def test_actual_intent_arc_hits_wall_despite_safe_waypoint_chord(self):
        cells = np.zeros((80, 80), dtype=np.int8)
        yy = -2. + (np.arange(80) + .5) * .05
        cells[np.abs(yy) >= .45, :] = 100
        self.assertIsNone(self.guard.ingest(message(cells)))
        pose = Pose(0., .15, math.radians(40), 100.)
        engine = IntentEngine()
        engine.ingest(dict(global_frame='odom', base_frame='base_link', scan_stamp_s=100.,
                           should_stop=False, state='track', waypoint_xy=[.45, 0.]), 100.)
        suggestion = engine.sample(100., 100., pose)
        self.assertTrue(suggestion['valid'])
        self.assertGreater(suggestion['vx_mps'], 0.)
        self.assertLessEqual(.15 + .28, .45)  # entire straight chord fits
        self.assertEqual(self.guard.check(suggestion, pose, 100.), 'motion_arc_not_known_free')

    def test_turn_in_place_checks_whole_footprint_not_only_center(self):
        cells = np.zeros((80, 80), dtype=np.int8)
        cells[40, 44] = 100
        self.guard.ingest(message(cells))
        self.assertEqual(self.guard.check(record(0., 0., .1), self.pose, 100.),
                         'motion_footprint_not_known_free')

    def test_unknown_uncertain_and_occupied_all_block(self):
        for occupancy in (-1, 35, 50, 100):
            with self.subTest(occupancy=occupancy):
                cells = np.zeros((80, 80), dtype=np.int8)
                cells[40, 44] = occupancy
                self.guard.ingest(message(cells))
                self.assertEqual(self.guard.check(record(), self.pose, 100.),
                                 'motion_footprint_not_known_free')
        self.guard.ingest(message(np.full((80, 80), 34, dtype=np.int8)))
        self.assertIsNone(self.guard.check(record(), self.pose, 100.))

    def test_touched_cell_and_map_boundary_are_conservative(self):
        self.assertEqual(self.guard.check(record(0., 0., 0.), Pose(1.8, 0., 0., 100.), 100.),
                         'motion_footprint_outside_map')
        self.assertEqual(self.guard.check(record(), Pose(2.1, 0., 0., 100.), 100.),
                         'motion_footprint_outside_map')
        self.assertEqual(self.guard.check(record(.2), Pose(1.5, 0., 0., 100.), 100.),
                         'motion_arc_outside_map')

    def test_frame_and_freshness_are_checked(self):
        bad = record(); bad['global_frame'] = 'map'
        self.assertEqual(self.guard.check(bad, self.pose, 100.), 'motion_map_frame_mismatch')
        self.assertEqual(self.guard.check(record(), Pose(0., 0., 0., 102.), 102.), 'motion_map_stale')
        self.assertEqual(self.guard.check(record(), self.pose, 99.9), 'motion_map_in_future')
        self.assertEqual(self.guard.check(record(), Pose(0., 0., 0., 97.), 100.), 'motion_pose_stale')
        self.assertEqual(self.guard.check(record(), Pose(0., 0., 0., 101.), 100.), 'motion_pose_in_future')
        self.assertEqual(self.guard.check(record(), self.pose, math.nan), 'motion_time_invalid')

    def test_malformed_replacement_cannot_leave_old_map_active(self):
        bad_maps = []
        bad = message(); bad.info.width = 0; bad_maps.append(bad)
        bad = message(); bad.info.resolution = math.nan; bad_maps.append(bad)
        bad = message(); bad.data.pop(); bad_maps.append(bad)
        bad = message(); bad.data[0] = .1; bad_maps.append(bad)
        bad = message(); bad.header.stamp.nanosec = 1_000_000_000; bad_maps.append(bad)
        bad = message(); bad.info.origin.orientation.z = math.sin(.1); bad_maps.append(bad)
        bad = message(); bad.info.origin.orientation.w = 0.; bad_maps.append(bad)
        bad = message(); bad.info.origin.position.x = math.inf; bad_maps.append(bad)
        for bad in bad_maps:
            with self.subTest(bad=bad.info):
                self.assertIsNone(self.guard.ingest(message()))
                reason = self.guard.ingest(bad)
                self.assertTrue(reason.startswith('motion_map_invalid_'))
                self.assertEqual(self.guard.check(record(), self.pose, 100.), reason)

    def test_invalid_pose_velocity_and_extreme_rollout_are_stopped(self):
        self.assertEqual(self.guard.check(record(), Pose(math.nan, 0., 0., 100.), 100.), 'motion_pose_invalid')
        self.assertEqual(self.guard.check(record(math.inf), self.pose, 100.), 'motion_velocity_invalid')
        self.assertEqual(self.guard.check(record(1.e300), self.pose, 100.), 'motion_prediction_too_long')

    def test_missing_map_invalid_record_and_optional_region(self):
        empty = MotionGuard()
        self.assertEqual(empty.check(record(), self.pose, 100.), 'motion_waiting_for_map')
        self.assertIsNone(empty.check({'valid': False}, self.pose, 100.))
        self.assertEqual(self.guard.check(record(), self.pose, 100., extra_allowed=lambda x, y: x < .1),
                         'motion_outside_allowed_region')

    def test_configuration_rejects_invalid_limits(self):
        for kwargs in ({'radius_m': 0}, {'horizon_s': math.inf}, {'max_map_age_s': -1},
                       {'max_step_m': 0}, {'free_threshold': 50}, {'future_tolerance_s': -.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MotionGuard(**kwargs)


if __name__ == '__main__':
    unittest.main()
