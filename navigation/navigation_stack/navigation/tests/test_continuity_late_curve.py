"""Synthetic geometry for the late 22.93-degree route rejection.

Only the pose and inferred local waypoint come from debug sequence 11509.
The occupied cell is deliberately synthetic: no recorded occupancy grid was
available. This is a policy regression, not a replay or an SDK motion model.
"""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock, frame
from test_continuous_forward_escape import ingest
from test_route_alignment import scene, obstacle
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.planning import traversable_line_of_sight
from navi_intent_core.exploration.route_alignment import (
    nominal_tracking_arc_clear, straight_heading_waypoint)
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_core.exploration.types import FREE, TraversabilityConfig
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


LATE_POSE = Pose2D(2.5193234975595, .6548812709350097, -.6743899263442593)
LATE_WAYPOINT = (2.725, .275)
RADIUS_M = .26


def late_curve_scene():
    value = scene(.05, (1., -1.), 61)
    # The closed occupied square is [2.25, 2.30] x [.40, .45].
    obstacle(value, (2.275, .425))
    return value


def explorer_for(value, target, explorer_class=ContinuousExplorer):
    base = Base(value)
    base.config = replace(base.config, traversability=TraversabilityConfig(.25, .01),
        map=replace(base.config.map, resolution_m=value.resolution_m))
    explorer = explorer_class(base, ContinuousConfig(startup_gate_enabled=False,
        known_unvisited_routes_enabled=False), Clock())
    explorer._entry_gate.released = True
    explorer._startup_complete = True
    explorer._last_sensor_stamp = 100.
    explorer._global_plan_stamp_s = 90.
    explorer._route_cache = dict(goal=target, reason='continuous_revisit_pending_branch',
        source_stamp=90.)
    mask = (value.classification == FREE) & ~inflate_occupied(value, base.config.traversability)
    return explorer, mask


class LateCurveContinuityTests(unittest.TestCase):
    def test_clear_curve_survives_blocked_forced_straight_and_prefix(self):
        value = late_curve_scene()
        ex, mask = explorer_for(value, LATE_WAYPOINT)
        yaw = math.atan2(LATE_WAYPOINT[1]-LATE_POSE.y, LATE_WAYPOINT[0]-LATE_POSE.x)
        self.assertAlmostEqual(math.degrees(abs(yaw-LATE_POSE.yaw)), 22.92816475612475)
        self.assertTrue(traversable_line_of_sight(mask,
            value.world_to_cell((LATE_POSE.x, LATE_POSE.y)), value.world_to_cell(LATE_WAYPOINT)))
        self.assertTrue(nominal_tracking_arc_clear(value, mask, LATE_POSE,
            LATE_WAYPOINT, physical_radius_m=RADIUS_M))
        ray_pose = replace(LATE_POSE, yaw=yaw)
        self.assertFalse(nominal_tracking_arc_clear(value, mask, ray_pose,
            LATE_WAYPOINT, physical_radius_m=RADIUS_M))
        self.assertIsNone(straight_heading_waypoint(value, mask, ray_pose, .20,
            physical_radius_m=RADIUS_M))

        raw = ex._motion(LATE_POSE, 'continuous_revisit_pending_branch', waypoint=LATE_WAYPOINT)
        result = ex._guard_tracking_route(LATE_POSE, raw, value, mask)
        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'track')
        self.assertEqual(result.waypoint_xy, LATE_WAYPOINT)
        self.assertEqual(result.reason, raw.reason)
        np.testing.assert_array_equal(result.path_xy, raw.path_xy)
        self.assertTrue(ex._usable(result, LATE_POSE, value, mask))
        self.assertIsNone(ex._tracking_action)

    def test_curve_output_keeps_route_generation_and_requires_fresh_revalidation(self):
        value = late_curve_scene()
        ex, mask = explorer_for(value, LATE_WAYPOINT)
        raw = ex._motion(LATE_POSE, 'continuous_revisit_pending_branch', waypoint=LATE_WAYPOINT)
        result = ex._finish(ex._guard_tracking_route(LATE_POSE, raw, value, mask))
        metadata = ex.mission_metadata(False)
        self.assertEqual(metadata['global_plan_stamp_s'], 90.)
        self.assertEqual(metadata['revalidation_stamp_s'], 100.)
        self.assertTrue(metadata['route_revalidated'])
        output = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1,
            max_plan_age_s=.8, max_pose_age_s=.5))
        advice = ingest(output, ex, result, LATE_POSE, 100., 0.)
        self.assertTrue(advice['valid'], advice)
        self.assertGreater(advice['vx_mps'], 0.)
        self.assertLess(advice['wz_rps'], 0.)
        stale_validation = output.sample(100.9, .9,
            Pose(LATE_POSE.x, LATE_POSE.y, LATE_POSE.yaw, 100.9))
        self.assertFalse(stale_validation['valid'])
        self.assertEqual(stale_validation['reason'], 'route_revalidation_stale_or_invalid')
        self.assertEqual(stale_validation['vx_mps'], 0.)
        # An old global route remains old even if this local arc is clear.
        ex._route_cache['source_stamp'] = 84.
        result = ex._finish(ex._guard_tracking_route(LATE_POSE, raw, value, mask))
        expired = ingest(IntentEngine(output.config), ex, result, LATE_POSE, 100., 0.)
        self.assertFalse(expired['valid'])
        self.assertEqual(expired['reason'], 'global_route_data_stale')
        self.assertEqual(ex.mission_metadata(False)['global_plan_stamp_s'], 84.)

    def test_fresh_obstacle_cannot_reuse_previously_clear_curve(self):
        value = late_curve_scene()
        ex, mask = explorer_for(value, LATE_WAYPOINT)
        raw = ex._motion(LATE_POSE, 'continuous_revisit_pending_branch', waypoint=LATE_WAYPOINT)
        self.assertEqual(ex._guard_tracking_route(LATE_POSE, raw, value, mask).motion_mode, 'track')
        obstacle(value, LATE_WAYPOINT)
        mask = (value.classification == FREE) & ~inflate_occupied(value, ex.config.traversability)
        ex._last_sensor_stamp = 100.1
        result = ex._guard_tracking_route(LATE_POSE, raw, value, mask)
        self.assertTrue(result.should_stop or result.motion_mode == 'turn_in_place')

    def test_changed_junction_owner_still_guards_new_tracking_arc(self):
        value = scene()
        obstacle(value, (.22, -.22))
        pose, target = Pose2D(0., 0., 0.), (.4, .3)
        ex, mask = explorer_for(value, target)
        raw = ex._motion(pose, 'continuous_revisit_pending_branch', waypoint=target)
        self.assertTrue(traversable_line_of_sight(mask,
            value.world_to_cell((pose.x, pose.y)), value.world_to_cell(target)))
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, target,
            physical_radius_m=RADIUS_M))
        ex.base.output = raw
        ex._junction_alignment_goal = (9., 9.)
        # Isolate the real update dispatch and geometry; mission selection has
        # already returned the new route after the former owner changed.
        with patch.object(ex, '_choose_pending', return_value=raw), \
                patch.object(ex, '_refresh_ledger'), \
                patch.object(ex, '_startup_decision', return_value=None):
            result = ex.update(pose, frame(100.1))
        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'turn_in_place')
        self.assertIsNotNone(ex._tracking_action)


if __name__ == '__main__':
    unittest.main()
