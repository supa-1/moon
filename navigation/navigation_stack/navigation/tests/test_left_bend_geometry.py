"""Independent final-map evidence checks, never a physical-exit assertion."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from left_bend_field_probe import (field_report, exact_segment_square_clearance,
    grid_neighbors, independent_search, segment_box_intersection, path_geometry,
    RADIUS_M, LOG_WAYPOINT)
from navi_intent_core.exploration.planning import traversable_lookahead_waypoint


class LeftBendRecordedGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.snapshot, cls.mask, cls.poses = field_report()

    def test_paired_final_fixture_and_pose_are_identified(self):
        report = self.report
        self.assertEqual(report['fixture_sha256'], 'eb89e1b98d1b9de7f864b6ecc62ad9b8b9e270755dfa18deeeba2e991cee5308')
        self.assertEqual(report['poses_sha256'], '7c956caafab59d66a707b326f8bdd28dcad2acb9f5743832d4820980f4ecbefe')
        self.assertTrue(report['final_pose_record_matches_map'])
        self.assertEqual(report['recorded_pose_count'], 676)
        self.assertAlmostEqual(report['scan_stamp_s'], 1793711865.308229)
        np.testing.assert_allclose(report['final_pose_xy_yaw'],
            [2.376947974067017, 1.5401581634722448, .7003459923655055], atol=1.e-12)
        self.assertFalse(report['physical_exit_identified'])
        self.assertIsNone(report['physical_exit_coordinate'])

    def test_independent_grid_oracle_confirms_current_goal_connectivity(self):
        report = self.report
        self.assertTrue(report['independent_inflation_matches_production'])
        self.assertTrue(report['final_start_traversable'])
        self.assertTrue(report['route42_reachable'])
        self.assertEqual(report['reachable_inflated_free_cells'], 2926)
        self.assertEqual(report['selected_task']['id'], 'route_42')
        self.assertEqual(report['selected_task']['status'], 'pending')
        self.assertFalse(report['recorded_control_active'])
        self.assertIsNone(report['recorded_recovery_phase'])
        self.assertEqual(report['recorded_branch_commitment']['blocked_scans'], 0)

    def test_goal_chord_hits_mapped_wall_but_both_routes_clear_all_segments(self):
        direct = self.report['direct_to_route42']
        self.assertFalse(direct['all_centerline_observed_free'])
        self.assertEqual(direct['minimum_occupied_square_clearance_m'], 0.)
        for key in ('shortest_grid_path', 'configured_reconstructed_path'):
            path = self.report[key]
            self.assertTrue(path['all_centerline_observed_free'], key)
            self.assertTrue(path['all_centerline_in_inflated_free'], key)
            for segment in path['segments']:
                self.assertGreaterEqual(segment['nearest_occupied_square_m'], RADIUS_M+.01-1.e-12)
            self.assertAlmostEqual(path['minimum_physical_disk_reserve_m'], .025, places=10)
        self.assertGreater(self.report['configured_reconstructed_path']['length_m'], direct['length_m']+.4)

    def test_reconstruction_matches_logged_waypoint_and_bends_around_wall(self):
        report = self.report
        np.testing.assert_allclose(report['reconstructed_waypoint_xy'], LOG_WAYPOINT, atol=1.e-12)
        self.assertAlmostEqual(report['reconstructed_waypoint_body_bearing_deg'], -6.118070143955737)
        path = np.array(report['configured_reconstructed_path']['points_xy'])
        self.assertTrue(np.any((path[:, 0] >= 2.7) & (path[:, 0] <= 3.3) & (path[:, 1] >= 1.77)))
        self.assertTrue(np.any((path[:, 0] >= 3.5) & (path[:, 1] <= 1.3)))
        np.testing.assert_allclose(path[-1], [3.525, 1.225], atol=1.e-12)
        logged = report['logged_waypoint']['evaluated_on_final_map']
        self.assertTrue(logged['all_centerline_in_inflated_free'])
        self.assertGreater(logged['minimum_physical_disk_reserve_m'], .13)

    def test_every_remaining_lookahead_chord_has_continuous_mapped_clearance(self):
        # Production grid path vertices are certified by the independent exact
        # segment-square oracle. This tests straight lookahead chords, not the
        # vehicle's future pure-pursuit arcs or dynamics.
        points = self.report['configured_reconstructed_path']['points_xy'][1:]
        cells = np.array([self.snapshot.world_to_cell(point) for point in points])
        for index in range(len(cells)-1):
            waypoint = traversable_lookahead_waypoint(self.snapshot, self.mask, cells[index:], .45,
                robot_xy=tuple(points[index]), minimum_distance_m=.01)
            self.assertIsNotNone(waypoint)
            checked = path_geometry(self.snapshot, self.mask, [points[index], waypoint])
            self.assertTrue(checked['all_centerline_observed_free'])
            self.assertTrue(checked['all_centerline_in_inflated_free'])
            self.assertGreaterEqual(checked['minimum_configured_margin_reserve_m'], -1.e-12)

    def test_farther_pending_observed_targets_remain_reachable(self):
        report = self.report
        self.assertEqual(report['ledger_status_counts'], {'pending': 21, 'resolved_observation': 22})
        self.assertEqual(report['pending_reachable_count'], 21)
        expected = {'frontier_33', 'frontier_34', 'route_38', 'route_43'}
        self.assertEqual(set(report['farther_pending_reconstructed_paths']), expected)
        for name, path in report['farther_pending_reconstructed_paths'].items():
            self.assertTrue(path['all_centerline_in_inflated_free'], name)
            self.assertGreaterEqual(path['minimum_configured_margin_reserve_m'], 0., name)
            self.assertGreater(path['points_xy'][-1][0], 3.7)
        for name, path in report['continuations_from_route42'].items():
            self.assertTrue(path['all_centerline_in_inflated_free'], name)
            self.assertGreaterEqual(path['minimum_configured_margin_reserve_m'], 0., name)
            np.testing.assert_allclose(path['points_xy'][0], [3.525, 1.225], atol=1.e-12)
        # The evidence stops at observed task coordinates, not a surveyed exit.
        self.assertFalse(report['physical_exit_identified'])


class IndependentGeometryOracleTests(unittest.TestCase):
    def test_graph_refuses_diagonal_corner_cut(self):
        mask = np.array([[True, False], [False, True]])
        self.assertEqual(list(grid_neighbors(mask, (0, 0))), [])
        distances, _ = independent_search(mask, (0, 0), .05)
        self.assertNotIn((1, 1), distances)

    def test_segment_interior_collision_is_not_hidden_by_clear_endpoints(self):
        low, high = np.array([[0., 0.]]), np.array([[1., 1.]])
        self.assertEqual(exact_segment_square_clearance([-1., .5], [2., .5], low, high), 0.)
        self.assertAlmostEqual(exact_segment_square_clearance([-1., 1.3], [2., 1.3], low, high), .3)
        self.assertAlmostEqual(exact_segment_square_clearance([-1., 2.], [-1., 2.], low, high), math.sqrt(2.))
        self.assertTrue(segment_box_intersection([-1., 0.], [0., 0.], low, high)[0])


if __name__ == '__main__':
    unittest.main()
