"""Bounded branch-arrival endpoint choice on an unchanged shared search."""
import math
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration.arrival_region import choose_arrival_region
from navi_intent_core.exploration.planning import dijkstra_grid
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot


def scene():
    cells = np.full((81, 81), FREE, dtype=np.int8)
    return GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool),
                           cells, .05, (-2.025, -2.025))


class ArrivalRegionTests(unittest.TestCase):
    def choose(self, snapshot, target, *, mask=None, distances=None, **kwargs):
        if mask is None:
            mask = snapshot.classification == FREE
        if distances is None:
            distances, _ = dijkstra_grid(mask, snapshot.world_to_cell((-.8, 0.)),
                                          snapshot.resolution_m)
        config = dict(arrival_radius_m=.25, stop_slack_m=.05, physical_radius_m=.26)
        config.update(kwargs)
        return choose_arrival_region(snapshot, mask, distances, target, **config)

    def test_clearer_endpoint_is_inside_existing_arrival_region_without_map_edits(self):
        value = scene()
        # Closed wall begins at x=.275: target at x=0 has just .275 m clearance.
        value.classification[:, 46:] = OCCUPIED
        mask = value.classification == FREE
        distances, _ = dijkstra_grid(mask, value.world_to_cell((-.8, 0.)), .05)
        before = (value.classification.copy(), value.observed.copy(), mask.copy(), distances.copy())
        cell, info = self.choose(value, (0., 0.), mask=mask, distances=distances)
        self.assertTrue(info['selected'])
        self.assertLessEqual(math.dist(info['endpoint_xy'], (0., 0.)), .20+1.e-10)
        self.assertGreater(info['endpoint_clearance_m'], info['original_clearance_m'])
        self.assertGreater(info['endpoint_clearance_m'], .26)
        self.assertTrue(np.isfinite(distances[cell]))
        for expected, actual in zip(before, (value.classification, value.observed, mask, distances)):
            np.testing.assert_array_equal(actual, expected)

    def test_open_capped_scene_keeps_exact_original_coordinate(self):
        value = scene()
        target = (.003, -.002)
        cell, info = self.choose(value, target)
        self.assertFalse(info['selected'])
        self.assertEqual(cell, value.world_to_cell(target))
        self.assertEqual(info['endpoint_xy'], list(target))
        self.assertEqual(info['endpoint_clearance_m'], .5)

    def test_blocked_unknown_or_unreachable_original_goal_cannot_be_replaced(self):
        for kind in ('masked', 'unknown', 'unobserved', 'unreachable'):
            with self.subTest(kind=kind):
                value = scene()
                target = (0., 0.)
                goal = value.world_to_cell(target)
                mask = np.ones(value.shape, bool)
                distances = np.zeros(value.shape)
                if kind == 'masked': mask[goal] = False
                if kind == 'unknown': value.classification[goal] = UNKNOWN
                if kind == 'unobserved': value.observed[goal] = False
                if kind == 'unreachable': distances[goal] = math.inf
                cell, info = self.choose(value, target, mask=mask, distances=distances)
                self.assertIsNone(cell)
                self.assertEqual(info['reason'], 'original_goal_not_reachable')

    def test_candidate_must_be_observed_and_reachable_even_with_permissive_mask(self):
        value = scene()
        value.classification[:, 46:] = OCCUPIED
        goal = value.world_to_cell((0., 0.))
        distances = np.full(value.shape, math.inf)
        distances[goal] = 1.
        cell, info = self.choose(value, (0., 0.), mask=np.ones(value.shape, bool),
                                 distances=distances)
        self.assertEqual(cell, goal)
        self.assertFalse(info['selected'])
        value.observed[:, :40] = False
        value.classification[:, :40] = UNKNOWN
        cell, info = self.choose(value, (0., 0.), mask=np.ones(value.shape, bool),
                                 distances=np.zeros(value.shape))
        self.assertEqual(cell, goal)
        self.assertFalse(info['selected'])

    def test_wall_separated_candidate_cannot_claim_original_goal_arrival(self):
        value = scene()
        # A masked barrier (for example inflation) blocks LOS to the original.
        value.classification[:, 46:] = OCCUPIED
        mask = value.classification == FREE
        mask[:, 39] = False
        distances = np.zeros(value.shape)  # Reachable by a remote route is insufficient.
        cell, info = self.choose(value, (0., 0.), mask=mask, distances=distances)
        self.assertEqual(cell, value.world_to_cell((0., 0.)))
        self.assertFalse(info['selected'])

    def test_exact_square_clearance_rejects_subcell_physical_contact(self):
        value = scene()
        value.classification[:, 46:] = OCCUPIED
        mask = value.classification == FREE
        goal = value.world_to_cell((.05, 0.))
        distances = np.full(value.shape, math.inf)
        distances[goal] = 1.
        distances[value.world_to_cell((0., 0.))] = 2.
        # x=0 clears the wall by .275, but a .276 disk still overlaps it.
        cell, info = self.choose(value, (.05, 0.), mask=mask, distances=distances,
                                 physical_radius_m=.276)
        self.assertEqual(cell, goal)
        self.assertFalse(info['selected'])
        cell, info = self.choose(value, (.05, 0.), mask=mask, distances=distances,
                                 physical_radius_m=.274)
        self.assertTrue(info['selected'])
        self.assertAlmostEqual(info['endpoint_clearance_m'], .275)

    def test_clearance_ties_use_shared_search_distance(self):
        value = scene()
        value.classification[:, 46:] = OCCUPIED
        mask = value.classification == FREE
        distances = np.full(value.shape, math.inf)
        target = (0., 0.)
        distances[value.world_to_cell(target)] = 10.
        a, b = value.world_to_cell((-.15, .05)), value.world_to_cell((-.15, -.05))
        distances[a], distances[b] = 2., 1.
        cell, info = self.choose(value, target, mask=mask, distances=distances)
        self.assertEqual(cell, b)
        self.assertTrue(info['selected'])

    def test_diagonal_corner_cut_cannot_create_a_reachable_candidate(self):
        value = scene()
        value.classification[:, 46:] = OCCUPIED
        goal = value.world_to_cell((0., 0.))
        candidate = value.world_to_cell((-.05, -.05))
        mask = np.zeros(value.shape, bool)
        mask[goal] = mask[candidate] = True
        distances, _ = dijkstra_grid(mask, goal, value.resolution_m)
        self.assertFalse(np.isfinite(distances[candidate]))
        cell, info = self.choose(value, (0., 0.), mask=mask, distances=distances)
        self.assertEqual(cell, goal)
        self.assertFalse(info['selected'])

    def test_subcell_target_does_not_round_the_arrival_radius_outward(self):
        value = scene()
        value.classification[:, 46:] = OCCUPIED
        mask = value.classification == FREE
        candidate = value.world_to_cell((-.20, 0.))
        distances = np.full(value.shape, math.inf)
        distances[value.world_to_cell((0., 0.))] = 2.
        distances[candidate] = 1.
        cell, info = self.choose(value, (.002, 0.), mask=mask, distances=distances)
        self.assertEqual(cell, value.world_to_cell((.002, 0.)))
        self.assertNotEqual(cell, candidate)
        self.assertLessEqual(math.dist(info['endpoint_xy'], (.002, 0.)), .20+1.e-10)

    def test_bounds_and_invalid_arguments_fail_without_new_search(self):
        value = scene()
        for arguments in (dict(arrival_radius_m=1.01), dict(stop_slack_m=.25),
                          dict(physical_radius_m=True), dict(clearance_cap_m=float('nan'))):
            with self.subTest(arguments=arguments):
                cell, info = self.choose(value, (0., 0.), **arguments)
                self.assertIsNone(cell)
                self.assertEqual(info['reason'], 'invalid_arrival_region_input')
        value = replace(value, resolution_m=.0001, origin_xy=(-.00405, -.00405))
        cell, info = self.choose(value, (0., 0.), distances=np.zeros(value.shape),
                                 arrival_radius_m=.5)
        self.assertEqual(cell, value.world_to_cell((0., 0.)))
        self.assertEqual(info['reason'], 'arrival_region_work_bound')


if __name__ == '__main__':
    unittest.main()
