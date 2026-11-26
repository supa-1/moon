"""Exact physical-footprint escape geometry and the actual output controller."""
import math
import unittest
from dataclasses import replace

import numpy as np

from test_continuous_mission import Base, Clock, frame, snapshot
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot, TraversabilityConfig
from navi_intent_core.exploration.continuous_mission import ContinuousExplorer, ContinuousConfig
from navi_intent_core.exploration.forward_escape import observed_clearance_escape, _segment_square_distances
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


def wall_map(front=False):
    cells = np.full((70, 90), FREE, dtype=np.int8)
    cells[:, 17] = OCCUPIED  # Rear wall's right surface is x=.80.
    if front:
        cells[:, 27] = OCCUPIED  # Opposite wall's left surface is x=1.70.
    return snapshot(cells)


def ingest(engine, explorer, result, pose, stamp, now):
    metadata = explorer.mission_metadata(False)
    engine.ingest(dict(state=result.state.value, reason=result.reason,
        should_stop=result.should_stop, scan_stamp_s=stamp,
        global_plan_stamp_s=metadata['global_plan_stamp_s'],
        route_revalidated=metadata['route_revalidated'],
        revalidation_stamp_s=metadata['revalidation_stamp_s'],
        revalidation_pose_stamp_s=stamp, global_frame='odom', base_frame='base_link',
        decision_pose_xy_yaw=[pose.x, pose.y, pose.yaw],
        waypoint_xy=result.waypoint_xy, motion_mode=result.motion_mode,
        target_yaw_rad=result.target_yaw_rad,
        target_yaw_tolerance_rad=result.target_yaw_tolerance_rad,
        turn_direction=result.turn_direction), now)
    return engine.sample(stamp, now, Pose(pose.x, pose.y, pose.yaw, stamp))


class ForwardEscapeTests(unittest.TestCase):
    def test_segment_square_distance_includes_interior_and_parallel_edges(self):
        lower, upper = np.array([[0., 0.]]), np.array([[1., 1.]])
        self.assertEqual(_segment_square_distances(np.array([-1., 2.]),
            np.array([2., -1.]), lower, upper)[0], 0.)
        self.assertAlmostEqual(_segment_square_distances(np.array([-1., 1.2]),
            np.array([2., 1.2]), lower, upper)[0], .2)

    def test_extra_inflation_can_be_left_without_reducing_real_disk(self):
        result = observed_clearance_escape(wall_map(), (1.05, .05), (1.30, .05), .25)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result[0], .25)
        self.assertAlmostEqual(result[1], .50)

    def test_real_footprint_overlap_is_rejected_even_when_clearance_improves(self):
        self.assertIsNone(observed_clearance_escape(wall_map(),
            (1.04, .05), (1.29, .05), .25))

    def test_production_escape_reserves_one_centimetre_for_execution_pose_tolerance(self):
        base = Base(wall_map())
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .03))
        ex = ContinuousExplorer(base, ContinuousConfig(), Clock())
        self.assertIsNone(ex._forward_escape_valid(Pose2D(1.055, .05, 0.),
            (1.305, .05), base.grid.value))
        self.assertIsNotNone(ex._forward_escape_valid(Pose2D(1.06, .05, 0.),
            (1.31, .05), base.grid.value))
        self.assertEqual(base.config.traversability.robot_radius_m, .25)

    def test_nearest_clearance_cannot_rise_then_fall_between_two_walls(self):
        # Nearest clearance: .25 at start, .45 in the middle, .40 at end.
        # Merely comparing the end to the start would incorrectly admit this.
        self.assertIsNone(observed_clearance_escape(wall_map(front=True),
            (1.05, .05), (1.30, .05), .25))

    def test_unknown_and_forbidden_entry_cells_cannot_be_reused_as_trail(self):
        value = wall_map()
        cells = value.classification.copy()
        cells[35, 21] = UNKNOWN
        self.assertIsNone(observed_clearance_escape(snapshot(cells),
            (1.05, .05), (1.30, .05), .25))
        self.assertIsNone(observed_clearance_escape(value, (1.05, .05),
            (1.30, .05), .25, lambda point: point[0] < 1.2))

    def test_off_axis_escape_aligns_before_controller_can_draw_unsafe_arc(self):
        cells = np.full((60, 60), FREE, dtype=np.int8)
        cells[16, 24] = OCCUPIED  # Square [.19,.24] x [-.24,-.19].
        value = GridMapSnapshot(np.where(cells == FREE, .1, .9),
            np.ones(cells.shape, dtype=bool), cells, .05, (-1.01, -1.04))
        base, clock = Base(value), Clock()
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .03))
        ex = ContinuousExplorer(base, ContinuousConfig(), clock)
        ex._recovery_target = (.25/math.sqrt(2.), .25/math.sqrt(2.))
        ex._recovery_escape = True
        ex._last_sensor_stamp = 100.
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
        pose = Pose2D(0., 0., 0.)
        decision = ex._finish(ex._forward_escape_decision(pose, value))
        advice = ingest(engine, ex, decision, pose, 100., 0.)
        self.assertEqual(decision.reason, 'continuous_forward_clearance_align')
        self.assertEqual(advice['vx_mps'], 0.)
        self.assertGreater(advice['wz_rps'], 0.)
        # Even a small residual angle must issue an actually straight, freshly
        # checked ray, rather than the arc to the original off-axis waypoint.
        pose = Pose2D(0., 0., math.pi/4+math.radians(1.))
        decision = ex._finish(ex._forward_escape_decision(pose, value))
        advice = ingest(engine, ex, decision, pose, 100., .1)
        self.assertEqual(decision.reason, 'continuous_forward_clearance_escape')
        self.assertEqual(decision.motion_mode, 'forward_straight')
        self.assertGreater(advice['vx_mps'], 0.)
        self.assertAlmostEqual(advice['wz_rps'], 0., places=10)

    def test_escape_preview_keeps_fresh_source_past_route_age_limit(self):
        base, clock = Base(wall_map()), Clock()
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .03))
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False), clock)
        ex.set_control_active(False)
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1,
                                          max_route_age_s=15.))
        pose = Pose2D(1.06, .05, 0.)
        for i in range(21):
            clock.t = float(i)
            decision = ex.update(pose, frame(100.+i))
            advice = ingest(engine, ex, decision, pose, 100.+i, float(i))
            self.assertEqual(decision.reason, 'continuous_forward_clearance_escape')
            self.assertGreater(advice['vx_mps'], 0.)
            self.assertAlmostEqual(advice['wz_rps'], 0.)
            self.assertEqual(ex.mission_metadata()['global_plan_stamp_s'], 100.+i)
        self.assertEqual(ex._recovery_failure_count, 0)
        self.assertEqual(base.config.traversability.robot_radius_m, .25)


if __name__ == '__main__':
    unittest.main()
