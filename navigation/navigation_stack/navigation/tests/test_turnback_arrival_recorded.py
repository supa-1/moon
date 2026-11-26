"""Arrival-region regression on an unchanged cropped recorded FINAL map.

This fixture is not the map at the earlier decision timestamp. These tests prove
endpoint geometry and blocked-goal preservation on the final evidence, not that
the historical robot would have executed the selected path or avoided contact.
"""
from pathlib import Path
import hashlib
import json
import math
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_core.exploration.arrival_region import choose_arrival_region
from navi_intent_core.exploration.planning import dijkstra_grid, path_clearance_cost_multiplier, traversable_line_of_sight
from navi_intent_core.exploration.traversability import traversable_mask
from navi_intent_core.exploration.types import FREE, OCCUPIED, GridMapSnapshot, TraversabilityConfig


FIXTURES = Path(__file__).resolve().parent / 'fixtures'


def recorded_fixture():
    with np.load(FIXTURES / 'navi_turnback_20261105_final.npz', allow_pickle=False) as data:
        odds, observed = data['log_odds'], data['observed']
        provenance = json.loads(str(data['metadata_json']))
        array_hash = hashlib.sha256(odds.tobytes() + observed.tobytes()).hexdigest()
        probability = 1. / (1. + np.exp(-odds))
        classification = np.full(odds.shape, -1, dtype=np.int8)
        classification[observed] = 2
        classification[observed & (probability <= .35)] = FREE
        classification[observed & (probability >= .65)] = OCCUPIED
        for array in (probability, observed, classification):
            array.setflags(write=False)
        snapshot = GridMapSnapshot(probability, observed, classification,
                                   float(data['resolution_m']), tuple(data['origin_xy']))
    poses = json.loads((FIXTURES / 'navi_turnback_20261105_poses.json').read_text())
    mask = traversable_mask(snapshot, TraversabilityConfig(.25, .01))
    start = snapshot.world_to_cell(poses['approach_pose']['xy'])
    distances, _ = dijkstra_grid(mask, start, snapshot.resolution_m)
    mask.setflags(write=False)
    distances.setflags(write=False)
    return snapshot, mask, distances, poses, provenance, array_hash


def occupied_square_gap(snapshot, xy):
    """Independent full-fixture closed-square oracle, without helper diagnostics."""
    cells = np.argwhere(snapshot.classification == OCCUPIED)
    centers = np.asarray(snapshot.origin_xy) + (cells[:, ::-1] + .5) * snapshot.resolution_m
    gap = np.maximum(np.abs(centers - np.asarray(xy)) - snapshot.resolution_m / 2, 0.)
    return float(np.linalg.norm(gap, axis=1).min())


def choose(snapshot, mask, distances, target):
    return choose_arrival_region(snapshot, mask, distances, target,
        arrival_radius_m=.25, stop_slack_m=.05, physical_radius_m=.26)


def comparison_report():
    snapshot, mask, distances, poses, provenance, _ = recorded_fixture()
    results = {}
    for name, target in poses['route_goals'].items():
        original = snapshot.world_to_cell(target)
        endpoint, diagnostics = choose(snapshot, mask, distances, target)
        value = dict(original_target_xy=target, original_mask_valid=bool(mask[original]),
                     original_clearance_m=occupied_square_gap(snapshot, target), diagnostics=diagnostics)
        if endpoint is not None:
            xy = snapshot.cell_to_world(endpoint)
            value.update(endpoint_xy=list(xy), endpoint_clearance_m=occupied_square_gap(snapshot, xy),
                endpoint_target_distance_m=math.dist(xy, target),
                stopping_disk_farthest_target_distance_m=math.dist(xy, target)+.05,
                endpoint_search_distance_m=float(distances[endpoint]))
            trace = np.asarray([p['xy'] for p in poses['turn_and_settling_poses']])
            delta = trace - poses['turn_start']['xy']
            value['translated_recorded_trace_min_clearance_m'] = min(
                occupied_square_gap(snapshot, np.asarray(xy)+step) for step in delta)
        results[name] = value
    return dict(scope='Final map endpoint comparison; no temporal replay and no live motion guarantee.',
        fixture_provenance=provenance, synthetic_map_variant_used=False,
        stationary_body_plus_margin_radius_m=.26, existing_arrival_radius_m=.25,
        output_stop_slack_m=.05, routes=results,
        actual_turn_onset_clearance_m=occupied_square_gap(snapshot, poses['turn_start']['xy']),
        actual_first_stop_clearance_m=occupied_square_gap(snapshot, poses['first_stop']['xy']),
        translated_trace_limit='Reusing the measured XY displacement at another center is only a geometric illustration; it does not predict identical gait or localization.')


class RecordedTurnbackArrivalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot, cls.mask, cls.distances, cls.poses, cls.provenance, cls.array_hash = recorded_fixture()

    def test_fixture_is_unmodified_final_evidence_not_an_earlier_frame(self):
        self.assertEqual(self.array_hash, self.provenance['crop_arrays_sha256'])
        self.assertFalse(self.provenance['altered_occupancy'])
        self.assertTrue(self.provenance['all_observed_cells_preserved'])
        self.assertGreater(self.provenance['checkpoint_scan_stamp_s'], self.poses['first_stop']['stamp_s'] + 30.)
        self.assertEqual(self.snapshot.resolution_m, .05)

    def test_actual_route40_selects_a_clearer_endpoint_inside_existing_arrival(self):
        target = self.poses['route_goals']['route_40']
        original = self.snapshot.world_to_cell(target)
        self.assertTrue(self.mask[original])
        before = [a.copy() for a in (self.snapshot.classification, self.snapshot.observed,
                                    self.mask, self.distances)]
        endpoint, diagnostics = choose(self.snapshot, self.mask, self.distances, target)
        self.assertIsNotNone(endpoint)
        self.assertNotEqual(endpoint, original)
        xy = self.snapshot.cell_to_world(endpoint)
        # The meaningful field criterion is increased clearance, not one exact
        # implementation-selected cell. Preserve room for equivalent tie breaks.
        self.assertGreater(occupied_square_gap(self.snapshot, xy),
                           occupied_square_gap(self.snapshot, target) + .10)
        self.assertLessEqual(math.dist(xy, target) + .05, .25)
        self.assertTrue(self.snapshot.observed[endpoint])
        self.assertEqual(self.snapshot.classification[endpoint], FREE)
        self.assertTrue(self.mask[endpoint])
        self.assertTrue(math.isfinite(float(self.distances[endpoint])))
        self.assertTrue(traversable_line_of_sight(self.mask, endpoint, original))
        self.assertEqual(diagnostics['original_target_xy'], target)
        for expected, actual in zip(before, (self.snapshot.classification, self.snapshot.observed,
                                            self.mask, self.distances)):
            np.testing.assert_array_equal(expected, actual)

    def test_route40_improvement_survives_the_existing_clearance_weighted_search(self):
        start = self.snapshot.world_to_cell(self.poses['approach_pose']['xy'])
        multiplier = path_clearance_cost_multiplier(self.mask, .05, .50, 1.)
        weighted, _ = dijkstra_grid(self.mask, start, .05, multiplier)
        target = self.poses['route_goals']['route_40']
        endpoint, _ = choose(self.snapshot, self.mask, weighted, target)
        self.assertIsNotNone(endpoint)
        xy = self.snapshot.cell_to_world(endpoint)
        self.assertGreater(occupied_square_gap(self.snapshot, xy),
                           occupied_square_gap(self.snapshot, target) + .10)
        self.assertLessEqual(math.dist(xy, target) + .05, .25)

    def test_actual_blocked_route37_cannot_be_replaced_by_a_nearby_valid_goal(self):
        target = self.poses['route_goals']['route_37']
        original = self.snapshot.world_to_cell(target)
        self.assertEqual(self.snapshot.classification[original], FREE)
        self.assertFalse(self.mask[original])
        # A reachable alternative really exists in the arrival region; it must
        # not erase the evidence that the original task goal is now blocked.
        nearby = self.snapshot.world_to_cell((3.175, -1.025))
        self.assertTrue(self.mask[nearby])
        self.assertTrue(math.isfinite(float(self.distances[nearby])))
        self.assertLess(math.dist(self.snapshot.cell_to_world(nearby), target), .20)
        endpoint, diagnostics = choose(self.snapshot, self.mask, self.distances, target)
        self.assertIsNone(endpoint)
        self.assertEqual(diagnostics['reason'], 'original_goal_not_reachable')

    def test_unreachable_original_task_is_not_replaced_even_with_reachable_neighbors(self):
        target = self.poses['route_goals']['route_40']
        disconnected = self.distances.copy()
        disconnected[self.snapshot.world_to_cell(target)] = np.inf
        endpoint, diagnostics = choose(self.snapshot, self.mask, disconnected, target)
        self.assertIsNone(endpoint)
        self.assertEqual(diagnostics['reason'], 'original_goal_not_reachable')

    def test_recorded_center_drift_consumed_turn_clearance(self):
        onset = self.poses['turn_start']['xy']
        stop = self.poses['first_stop']['xy']
        self.assertGreater(occupied_square_gap(self.snapshot, onset), .31)
        self.assertLess(occupied_square_gap(self.snapshot, stop), .26)
        self.assertGreater(math.dist(onset, stop), .16)
        target = self.poses['route_goals']['route_40']
        endpoint, _ = choose(self.snapshot, self.mask, self.distances, target)
        xy = np.asarray(self.snapshot.cell_to_world(endpoint))
        # A scoped geometric illustration on the final map; not a physical
        # rollout or assertion that the future gait displacement will repeat.
        trace = np.asarray([p['xy'] for p in self.poses['turn_and_settling_poses']])
        moved_trace = xy + trace - onset
        self.assertGreater(min(occupied_square_gap(self.snapshot, p) for p in moved_trace), .30)


if __name__ == '__main__':
    unittest.main()
