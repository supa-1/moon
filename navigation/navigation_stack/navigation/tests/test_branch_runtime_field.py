"""Portable, independent regression for the recorded FINAL field snapshot.

This is map/route validation, not an online replay or a physical-site test.
The map was saved about 92 s after the logged reversal; it cannot explain
which exact occupied cell invalidated the route at that earlier instant.
"""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from branch_field_probe import recorded_snapshot, connected, square_clearance
from forward_recovery_probe import make_explorer
from navi_intent_core.exploration import FREE, UNKNOWN, Pose2D
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_core.exploration import OCCUPIED, LaserScan2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from test_junction_geometry_regression import RecordedBase, Clock, snapshot, intent, move, engine


class RecordedFieldGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot, cls.metadata = recorded_snapshot()
        cls.pose = Pose2D(*cls.metadata['mission']['last_pose_xy_yaw'])
        cls.clearance = square_clearance(cls.snapshot)
        cls.start = cls.snapshot.world_to_cell((cls.pose.x, cls.pose.y))
        cls.free = cls.snapshot.classification == FREE

    def planner(self):
        explorer, engine = make_explorer(lambda: 0.)
        explorer._last_sensor_stamp = self.metadata['scan_stamp_s']
        mask = self.free & ~inflate_occupied(self.snapshot, explorer.config.traversability)
        return explorer, engine, mask

    def test_recorded_final_map_retains_unknown_and_bounded_observations(self):
        points = np.argwhere(self.snapshot.observed)
        self.assertEqual(self.snapshot.shape, (960, 960))
        self.assertEqual(len(points), 9312)
        self.assertEqual(points.min(axis=0).tolist(), [509, 506])
        self.assertEqual((points.max(axis=0)+1).tolist(), [688, 682])
        self.assertEqual(int(np.sum(self.snapshot.classification == UNKNOWN)), 912288)
        self.assertAlmostEqual(self.metadata['scan_stamp_s'], 1793705028.4094112)
        self.assertFalse(self.metadata['mission']['control_active'])

    def test_deployed_rectangle_and_output_limits_are_preserved(self):
        explorer, engine, _ = self.planner()
        self.assertEqual(explorer.config.traversability.robot_radius_m, .20)
        self.assertTrue(explorer.continuous_config.oriented_footprint_enabled)
        self.assertEqual(explorer.continuous_config.footprint_length_m, .40)
        self.assertEqual(explorer.continuous_config.footprint_width_m, .30)
        self.assertEqual(explorer._geometry_radius(), math.hypot(.2, .15))
        self.assertEqual(explorer.config.traversability.safety_margin_m, .01)
        self.assertEqual(engine.config.max_speed_mps, .10)
        self.assertEqual(engine.config.max_yaw_rate_rps, .1)

    def test_route33_free_center_is_rejected_because_the_body_overlaps_occupancy(self):
        explorer, _, mask = self.planner()
        goal = (3.225, -1.925)
        cell = self.snapshot.world_to_cell(goal)
        self.assertEqual(self.snapshot.classification[cell], FREE)
        self.assertTrue(self.snapshot.observed[cell])
        self.assertAlmostEqual(self.clearance[cell], .12747548783981963)
        self.assertLess(self.clearance[cell], .25)
        self.assertFalse(mask[cell])
        self.assertIsNone(explorer._route(self.pose, goal, self.snapshot, mask, 'field_route33'))

    def test_deep_free_targets_do_not_authorize_a_shortcut_through_the_narrow_mapped_connection(self):
        explorer, _, mask = self.planner()
        raw_connected = connected(self.free, self.start)
        body_connected = connected(self.free & (self.clearance >= .25-1.e-10), self.start)
        safe_connected = connected(mask, self.start)
        for goal in ((3.925, -3.125), (3.825, -3.125)):
            with self.subTest(goal=goal):
                cell = self.snapshot.world_to_cell(goal)
                self.assertTrue(mask[cell], 'The endpoint itself is clear.')
                self.assertTrue(raw_connected[cell], 'There is a point-sized FREE connection.')
                self.assertFalse(body_connected[cell], 'The historical .25 m disk cannot cross this connection.')
                self.assertFalse(safe_connected[cell])
                # Smaller proposal inflation admits more candidates, but this
                # observed component is STILL disconnected from the start.
                self.assertEqual(int(connected(mask, cell).sum()), 582)
                self.assertIsNone(explorer._route(self.pose, goal, self.snapshot, mask, 'field_deep_route'))

    def test_observed_approach_before_the_blockage_remains_executable(self):
        explorer, _, mask = self.planner()
        # This is a final-map reachable approach, not proof about the prior
        # reversal frame and not evidence of entering the unreachable branch.
        goal = (2.775, -1.475)
        cell = self.snapshot.world_to_cell(goal)
        self.assertTrue(connected(mask, self.start)[cell])
        route = explorer._route(self.pose, goal, self.snapshot, mask, 'field_safe_approach')
        self.assertIsNotNone(route)
        self.assertFalse(route.should_stop)
        self.assertGreater(len(route.path_xy), 1)
        for point in route.path_xy:
            self.assertTrue(mask[self.snapshot.world_to_cell(point)])
            self.assertGreaterEqual(self.clearance[self.snapshot.world_to_cell(point)], .25)


class RecoveryTrackingArcRegressionTests(unittest.TestCase):
    def test_forward_route_correction_does_not_arc_into_the_reserved_wall_margin(self):
        # Explicit recorded-map geometry, NOT a perception test.  This isolates
        # the same ordinary recovery/intent arc witnessed by the forward-scan
        # short_side run. The proposed straight segment is safe; translating
        # with the remaining heading error swings towards the lower wall.
        rows, cols = np.indices((80, 100))
        x, y = -2.5+(cols+.5)*.05, -2.+(rows+.5)*.05
        cells = np.where((np.abs(y)<.5) & (np.abs(x)<2.), FREE, OCCUPIED).astype(np.int8)
        observed = snapshot(cells, .05, (-2.5, -2.))
        clock = Clock()
        explorer = ContinuousExplorer(RecordedBase(observed), ContinuousConfig(
            startup_gate_enabled=False, known_unvisited_routes_enabled=False), clock)
        explorer._last_refresh = math.inf
        pose = Pose2D(.4006509382560626, -.23995933273885175, -2.9170981572367833)
        target = (.075, -.225)
        explorer._phase = 'forward'
        explorer._phase_origin = (pose.x, pose.y, pose.yaw)
        explorer._recovery_target = target
        output = engine()
        minimum = .5-abs(pose.y)-.26
        for index in range(250):
            clock.t = index*.1
            scan = LaserScan2D(np.full(181, np.nan), np.linspace(-math.pi/2., math.pi/2., 181),
                4., 100.+clock.t)
            decision = explorer.update(pose, scan)
            advice = intent(output, explorer, decision, pose, clock.t)
            explorer.set_control_active(bool(advice['valid']))
            pose = move(pose, advice['vx_mps'], advice['wz_rps'])
            minimum = min(minimum, .5-abs(pose.y)-.26)
            self.assertGreaterEqual(minimum, 0., dict(t=clock.t, pose=pose,
                reason=decision.reason, waypoint=decision.waypoint_xy, advice=advice))
            if math.dist((pose.x, pose.y), target) <= .1:
                break
        self.assertLessEqual(math.dist((pose.x, pose.y), target), .1,
            'The bounded safe correction must also make progress to its recorded target.')


if __name__ == '__main__':
    unittest.main()
