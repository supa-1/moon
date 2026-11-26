"""The route guard and real intent contract on fixed, observed corner maps."""
import math
import unittest
from dataclasses import replace

import numpy as np

from test_continuous_mission import Base, Clock
from test_continuous_forward_escape import ingest
from test_route_alignment import scene, obstacle
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.planning import traversable_line_of_sight
from navi_intent_core.exploration.route_alignment import nominal_tracking_arc_clear
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, TraversabilityConfig
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


class JunctionGeometryIntegrationTests(unittest.TestCase):
    def make(self, value, target, stamp=100.):
        base = Base(value)
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .01),
            map=replace(base.config.map, resolution_m=value.resolution_m))
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False), Clock())
        ex._entry_gate.released = True
        ex._last_sensor_stamp = stamp
        ex._global_plan_stamp_s = 1.  # Deliberately old cached route generation.
        ex._route_cache = dict(goal=target, reason='continuous_revisit_pending_branch',
                              source_stamp=1.)
        mask = (value.classification == FREE) & ~inflate_occupied(value, base.config.traversability)
        return ex, mask

    def test_real_inside_corner_turns_before_ordinary_translation(self):
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                value = scene()
                obstacle(value, (.22, -sign*.22))
                pose, target = Pose2D(0., 0., 0.), (.4, sign*.3)
                ex, mask = self.make(value, target)
                raw = ex._motion(pose, 'continuous_revisit_pending_branch', waypoint=target)
                self.assertTrue(traversable_line_of_sight(mask,
                    value.world_to_cell((pose.x, pose.y)), value.world_to_cell(target)))
                self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, target))
                result = ex._finish(ex._guard_tracking_route(pose, raw, value, mask))
                output = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
                advice = ingest(output, ex, result, pose, 100., 0.)
                self.assertTrue(advice['valid'])
                self.assertEqual(advice['vx_mps'], 0.)
                self.assertEqual(math.copysign(1., advice['wz_rps']), sign)
                self.assertEqual(ex.mission_metadata(False)['global_plan_stamp_s'], 100.)
                self.assertEqual(ex.config.traversability.robot_radius_m, .25)

    def test_tiny_unsafe_full_arc_uses_fresh_safe_prefix_without_stop_pulses(self):
        value = scene(.05, (-1., -1.), 41)
        obstacle(value, (.475, -.275))
        pose, target = Pose2D(0., -.0008, 0.), (.45, .0003)
        ex, mask = self.make(value, target)
        raw = ex._motion(pose, 'continuous_revisit_pending_branch', waypoint=target)
        self.assertTrue(traversable_line_of_sight(mask,
            value.world_to_cell((pose.x, pose.y)), value.world_to_cell(target)))
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, target))
        output = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1,
                                          max_plan_age_s=.8, max_pose_age_s=.5))
        pinned = None
        for t in (0., .1, .2):
            ex._last_sensor_stamp = 100.+t
            result = ex._finish(ex._guard_tracking_route(pose, raw, value, mask))
            self.assertEqual(result.motion_mode, 'track')
            self.assertEqual(result.reason, 'continuous_route_local_prefix')
            self.assertLessEqual(math.dist((pose.x, pose.y), result.waypoint_xy), .2+1.e-9)
            self.assertGreater(result.waypoint_xy[0], pose.x)
            if pinned is None:
                pinned = result.waypoint_xy
            self.assertEqual(result.waypoint_xy, pinned)
            metadata = ex.mission_metadata(False)
            self.assertEqual(metadata['global_plan_stamp_s'], 100.+t)
            self.assertEqual(metadata['revalidation_stamp_s'], 100.+t)
            self.assertTrue(metadata['route_revalidated'])
            advice = ingest(output, ex, result, pose, 100.+t, t)
            self.assertTrue(advice['valid'])
            self.assertGreater(advice['vx_mps'], 0.)
            # Independent occupied-square distance along the commanded nominal
            # circular arc includes the unchanged 25 cm disk plus 1 cm margin.
            curvature = advice['wz_rps']/advice['vx_mps']
            bearing = math.atan2(pinned[1]-pose.y, pinned[0]-pose.x)-pose.yaw
            angles = np.linspace(0., 2*bearing, 1001)
            points = np.column_stack((pose.x+(np.sin(pose.yaw+angles)-math.sin(pose.yaw))/curvature,
                pose.y-(np.cos(pose.yaw+angles)-math.cos(pose.yaw))/curvature))
            for row, col in np.argwhere(value.classification == OCCUPIED):
                lower = np.array(value.origin_xy)+np.array((col, row))*value.resolution_m
                upper = lower+value.resolution_m
                gap = np.maximum(np.maximum(lower-points, points-upper), 0.)
                self.assertGreaterEqual(float(np.min(np.linalg.norm(gap, axis=1))), .26)
        expired = output.sample(101.1, 1.1, Pose(pose.x, pose.y, pose.yaw, 101.1))
        self.assertFalse(expired['valid'])
        self.assertEqual(expired['vx_mps'], 0.)

        # A pinned prefix is only a current observation, never permission to
        # reuse an earlier free cell after it becomes unknown.
        obstacle(value, pinned, UNKNOWN)
        mask = (value.classification == FREE) & ~inflate_occupied(value, ex.config.traversability)
        ex._last_sensor_stamp = 101.2
        blocked = ex._finish(ex._guard_tracking_route(pose, raw, value, mask))
        self.assertTrue(blocked.should_stop)
        self.assertEqual(blocked.reason, 'continuous_committed_route_blocked')
        stopped = ingest(output, ex, blocked, pose, 101.2, 1.2)
        self.assertEqual(stopped['vx_mps'], 0.)
        self.assertEqual(stopped['wz_rps'], 0.)


if __name__ == '__main__':
    unittest.main()
