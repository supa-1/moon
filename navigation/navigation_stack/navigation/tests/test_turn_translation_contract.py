"""Regression: future translation must not preempt a clear zero-vx turn.

Synthetic paired scene from the actual pre-centering/current comparison. This
is an interface/geometry regression, not a replay of unrecorded field walls.
"""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_continuous_mission import Base, Clock
from test_continuous_forward_escape import ingest
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.route_alignment import nominal_tracking_arc_clear
from navi_intent_core.exploration.traversability import traversable_mask
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot, TraversabilityConfig
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


class TurnTranslationContractTests(unittest.TestCase):
    def scene(self, sign=1.):
        cells = np.full((40, 40), FREE, dtype=np.int8)
        value = GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool),
                                cells, .05, (-1., -1.))
        cell = value.world_to_cell((.325, sign*.175))
        value.classification[cell] = OCCUPIED
        base = Base(value)
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .01))
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), Clock())
        ex._last_sensor_stamp = 100.
        pose, waypoint = Pose2D(.049, 0., -sign*math.pi/2), (.025, sign*.525)
        mask = traversable_mask(value, ex.config.traversability)
        raw = ex._motion(pose, 'synthetic_return_route', waypoint=waypoint)
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.10,
                                          goal_tolerance_m=.05))
        return ex, value, mask, pose, waypoint, raw, engine

    def sample(self, parts, pose=None, stamp=100.):
        ex, value, mask, initial, waypoint, raw, engine = parts
        pose = initial if pose is None else pose
        ex._last_sensor_stamp = stamp
        result = ex._finish(ex._guard_tracking_route(pose, raw, value, mask))
        out = ingest(engine, ex, result, pose, stamp, stamp-100.)
        return result, out

    def test_left_and_right_turns_do_not_require_future_chord_clearance(self):
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                parts = self.scene(sign)
                ex, value, mask, pose, waypoint, raw, engine = parts
                ray = replace(pose, yaw=math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x))
                self.assertTrue(nominal_tracking_arc_clear(value, mask, pose,
                    (pose.x, pose.y), physical_radius_m=.26))
                self.assertFalse(nominal_tracking_arc_clear(value, mask, ray,
                    waypoint, physical_radius_m=.26))
                self.assertTrue(ex._usable(raw, pose, value, mask))
                result, out = self.sample(parts)
                self.assertTrue(out['valid'], out)
                self.assertEqual(result.motion_mode, 'turn_in_place')
                self.assertEqual(out['vx_mps'], 0.)
                self.assertEqual(out['vy_mps'], 0.)
                self.assertAlmostEqual(out['wz_rps'], -sign*.1)
                self.assertEqual(ex._tracking_diagnostics['turn_validation_policy'],
                                 'current-footprint-v1')

    def test_blocked_future_segment_does_not_cancel_mid_turn(self):
        parts = self.scene()
        ex, value, mask, pose, waypoint, raw, engine = parts
        self.sample(parts)
        for i, degrees in enumerate((-120., -155., -195.)):
            current = replace(pose, yaw=math.radians(degrees))
            result, out = self.sample(parts, current, 100.1+i*.1)
            self.assertTrue(out['valid'], out)
            self.assertEqual(out['vx_mps'], 0.)
            self.assertLess(out['wz_rps'], 0.)
            self.assertEqual(ex._tracking_action['waypoint'], waypoint)

    def test_exactly_aligned_blocked_translation_is_not_enabled(self):
        parts = self.scene()
        ex, value, mask, pose, waypoint, raw, engine = parts
        self.sample(parts)
        aligned = replace(pose, yaw=math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x))
        result, out = self.sample(parts, aligned, 100.1)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_tracking_arc_unavailable')
        self.assertFalse(out['valid'])
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_current_disk_overlap_stops_even_with_free_center_cell(self):
        parts = self.scene()
        ex, value, mask, pose, waypoint, raw, engine = parts
        self.sample(parts)
        moved = replace(pose, y=.09, yaw=-2.)
        self.assertTrue(mask[value.world_to_cell((moved.x, moved.y))])
        self.assertFalse(nominal_tracking_arc_clear(value, mask, moved,
            (moved.x, moved.y), physical_radius_m=.26))
        first, first_out = self.sample(parts, moved, 100.1)
        second, second_out = self.sample(parts, moved, 100.2)
        result, out = self.sample(parts, moved, 100.3)
        self.assertEqual(first.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual(second.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual((first_out['vx_mps'], first_out['wz_rps']), (0., 0.))
        self.assertEqual((second_out['vx_mps'], second_out['wz_rps']), (0., 0.))
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_turn_footprint_blocked')
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))
        self.assertIsNone(ex._tracking_action)

    def test_new_wall_inside_current_disk_stops_held_turn(self):
        parts = self.scene()
        ex, value, mask, pose, waypoint, raw, engine = parts
        self.sample(parts)
        value.classification[value.world_to_cell((.325, .025))] = OCCUPIED
        mask[:] = traversable_mask(value, ex.config.traversability)
        self.assertTrue(mask[value.world_to_cell((pose.x, pose.y))])
        first, first_out = self.sample(parts, stamp=100.1)
        second, second_out = self.sample(parts, stamp=100.2)
        result, out = self.sample(parts, stamp=100.3)
        self.assertEqual(first.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual(second.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual((first_out['vx_mps'], first_out['wz_rps']), (0., 0.))
        self.assertEqual((second_out['vx_mps'], second_out['wz_rps']), (0., 0.))
        self.assertEqual(result.reason, 'continuous_turn_footprint_blocked')
        self.assertFalse(out['valid'])

    def test_unobserved_current_center_cannot_authorize_rotation(self):
        parts = self.scene()
        ex, value, mask, pose, waypoint, raw, engine = parts
        value.observed[value.world_to_cell((pose.x, pose.y))] = False
        result, out = self.sample(parts)
        self.assertTrue(result.should_stop)
        self.assertFalse(out['valid'])

    def test_clear_turn_releases_only_to_fresh_clear_nominal_arc(self):
        parts = self.scene()
        ex, value, mask, pose, waypoint, raw, engine = parts
        self.sample(parts)
        value.classification[:] = FREE
        mask[:] = traversable_mask(value, ex.config.traversability)
        yaw = math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x)
        current = replace(pose, yaw=yaw-math.radians(20.))
        result, out = self.sample(parts, current, 100.1)
        self.assertTrue(nominal_tracking_arc_clear(value, mask, current,
            waypoint, physical_radius_m=.26))
        self.assertEqual(result.motion_mode, 'track')
        self.assertTrue(out['valid'])
        self.assertGreater(out['vx_mps'], 0.)
        self.assertEqual(ex._tracking_action['phase'], 'advance')

    def test_turn_permission_does_not_refresh_stale_sensor_data(self):
        parts = self.scene()
        self.sample(parts)
        ex, value, mask, pose, waypoint, raw, engine = parts
        out = engine.sample(105., 5., Pose(pose.x, pose.y, pose.yaw, 105.))
        self.assertFalse(out['valid'])
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))


if __name__ == '__main__':
    unittest.main()
