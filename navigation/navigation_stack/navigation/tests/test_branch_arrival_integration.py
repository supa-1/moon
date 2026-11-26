"""Optional endpoint experiment; default routing retains the original goal."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from test_continuous_mission import Base, Clock
import test_stable_route_alignment as stable_alignment
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.types import FREE, OCCUPIED, GridMapSnapshot, TraversabilityConfig
from navi_intent_core.exploration.traversability import traversable_mask


def make(*, arrival_region_enabled=True):
    values = np.full((80, 100), FREE, dtype=np.int8)
    # A terminal wall, with the original goal already safe but unnecessarily
    # close to it. All coordinates intentionally lie at 5 cm cell centres.
    values[:, 77:] = OCCUPIED
    value = GridMapSnapshot(np.where(values == FREE, .1, .9),
        np.ones(values.shape, dtype=bool), values, .05, (-2., -2.))
    base = Base(value)
    base.config = replace(base.config, traversability=TraversabilityConfig(.25, .01))
    ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
        known_unvisited_routes_enabled=False, arrival_region_enabled=arrival_region_enabled), Clock())
    ex._home = (0., .025)
    ex._initial_yaw = 0.
    ex._last_refresh = 1.e6
    ex._last_sensor_stamp = 100.
    ex._add_branch('terminal', (1.525, .025), 'observed_unvisited_route')
    return ex, value, traversable_mask(value, ex.config.traversability)


class BranchArrivalIntegrationTests(unittest.TestCase):
    def test_default_does_not_relocate_endpoint_for_clearance(self):
        self.assertFalse(ContinuousConfig().arrival_region_enabled)
        ex, value, mask = make(arrival_region_enabled=False)
        result = ex._choose_pending(Pose2D(.525, .025, 0.), value, mask)
        self.assertIsNotNone(result)
        self.assertEqual(ex._route_cache['endpoint'], ex._route_cache['goal'])
        self.assertEqual(ex._route_cache['goal'], (1.525, .025))
        self.assertIsNone(ex.mission_metadata()['branch_arrival_region'])

    def test_route_keeps_task_identity_and_does_not_visit_by_planning(self):
        ex, value, mask = make()
        pose = Pose2D(.525, .025, 0.)
        result = ex._choose_pending(pose, value, mask)
        self.assertIsNotNone(result)
        self.assertEqual(ex._ledger[0]['status'], 'pending')
        self.assertEqual(ex._route_cache['goal'], (1.525, .025))
        endpoint = ex._route_cache['endpoint']
        self.assertLess(endpoint[0], 1.525)
        self.assertLessEqual(math.dist(endpoint, ex._route_cache['goal']), .2+1.e-9)
        self.assertEqual(ex._selected_id, 'terminal')
        self.assertIsNotNone(ex.mission_metadata()['branch_arrival_region'])

    def test_real_arrival_is_inside_original_visit_radius_before_intent_stops(self):
        ex, value, mask = make()
        ex._choose_pending(Pose2D(.525, .025, 0.), value, mask)
        endpoint = ex._route_cache['endpoint']
        # Even stopping the normal 5 cm before the new endpoint still pays
        # the unchanged original-target arrival condition.
        stop = Pose2D(endpoint[0]-.049, endpoint[1], 0.)
        self.assertLess(math.dist((stop.x, stop.y), ex._ledger[0]['target_xy']), .25)
        ex._refresh_ledger(Pose2D(1.20, .025, 0.), value, mask)
        self.assertEqual(ex._ledger[0]['status'], 'pending')
        ex._refresh_ledger(stop, value, mask)
        self.assertEqual(ex._ledger[0]['status'], 'visited')

    def test_cached_stance_keeps_original_stamp_without_another_search(self):
        ex, value, mask = make()
        ex._choose_pending(Pose2D(.525, .025, 0.), value, mask)
        count = ex._planning_metrics['global_searches']
        endpoint = ex._route_cache['endpoint']
        for stamp, x in [(100.1, .55), (100.2, .58), (100.3, .61)]:
            ex._last_sensor_stamp = stamp
            result = ex._choose_pending(Pose2D(x, .025, 0.), value, mask)
            self.assertIsNotNone(result)
            self.assertEqual(ex._route_cache['source_stamp'], 100.)
            self.assertEqual(ex._route_cache['endpoint'], endpoint)
            self.assertEqual(ex._planning_metrics['global_searches'], count)

    def test_changed_original_target_connection_invalidates_cached_stance(self):
        ex, value, mask = make()
        ex._choose_pending(Pose2D(.525, .025, 0.), value, mask)
        changed = mask.copy()
        changed[value.world_to_cell(ex._route_cache['goal'])] = False
        ex._last_sensor_stamp = 100.1
        result = ex._reuse_route(Pose2D(.55, .025, 0.), (1.525, .025), value,
                                 changed, 'continuous_revisit_pending_branch')
        self.assertIsNone(result)
        self.assertEqual(ex._planning_metrics['last_invalidation'],
                         'arrival_region_connection_changed')

    def test_exact_home_or_escape_route_has_no_arrival_region(self):
        ex, value, mask = make()
        ex._route(Pose2D(.525, .025, 0.), (1.525, .025), value, mask, 'home')
        self.assertEqual(ex._route_cache['endpoint'], (1.525, .025))
        self.assertIsNone(ex._route_cache['arrival_region'])

    def test_nondefault_arrival_radius_preserves_exact_route(self):
        for radius in (.04, 1.2):
            with self.subTest(radius=radius):
                ex, value, mask = make()
                result = ex._route(Pose2D(.525, .025, 0.), (1.525, .025),
                    value, mask, 'branch', arrival_radius_m=radius)
                self.assertIsNotNone(result)
                self.assertEqual(ex._route_cache['endpoint'], (1.525, .025))
                self.assertIsNone(ex._route_cache['arrival_region'])

    def test_output_stop_slack_is_reserved_inside_original_visit_radius(self):
        for slack in (.10, .15):
            with self.subTest(slack=slack):
                ex, value, mask = make()
                ex.continuous_config = replace(ex.continuous_config, arrival_stop_slack_m=slack)
                self.assertIsNotNone(ex._choose_pending(Pose2D(.525, .025, 0.), value, mask))
                endpoint = ex._route_cache['endpoint']
                self.assertLessEqual(math.dist(endpoint, (1.525, .025))+slack, .25+1.e-9)

    def test_disabled_or_oversized_slack_preserves_exact_target(self):
        for slack in (0., .25, .3):
            with self.subTest(slack=slack):
                ex, value, mask = make()
                ex.continuous_config = replace(ex.continuous_config, arrival_stop_slack_m=slack)
                self.assertIsNotNone(ex._choose_pending(Pose2D(.525, .025, 0.), value, mask))
                self.assertEqual(ex._route_cache['endpoint'], (1.525, .025))
                self.assertIsNone(ex._route_cache['arrival_region'])

    def test_turn_displacement_and_original_rejection_survive_recovery(self):
        helper = stable_alignment.StableRouteAlignmentTests()
        ex, value, mask, pose, raw, _ = helper.setup_scene()
        ex._guard_tracking_route(pose, raw, value, mask)
        moved = replace(pose, x=.02, yaw=math.radians(10.))
        turn = ex._guard_tracking_route(moved, raw, value, mask)
        self.assertEqual(turn.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(ex._tracking_diagnostics['turn_displacement_m'], .02)
        self.assertAlmostEqual(ex._tracking_diagnostics['turn_progress_deg'], 10.)
        blocked = mask.copy()
        blocked[value.world_to_cell((moved.x, moved.y))] = False
        result = ex._guard_tracking_route(moved, raw, value, blocked)
        self.assertTrue(result.should_stop)
        ex._start_recovery(moved, value, blocked, due_to_block=True, failed_decision=result)
        evidence = ex.mission_metadata()['last_tracking_rejection']
        self.assertEqual(evidence['reason'], 'continuous_tracking_start_not_traversable')
        self.assertAlmostEqual(evidence['action_displacement_m'], .02)
        # Recovery alternatives may be rejected in the same scan. Preserve the
        # FIRST failed action instead of overwriting its origin with None.
        ex._reject_tracking(moved, 'later_alternative_rejected', None)
        self.assertEqual(ex.mission_metadata()['last_tracking_rejection'], evidence)
        ex._last_sensor_stamp = 101.
        ex._reject_tracking(moved, 'later_scan_rejected', None)
        self.assertEqual(ex.mission_metadata()['last_tracking_rejection']['reason'],
                         'later_scan_rejected')


if __name__ == '__main__':
    unittest.main()
