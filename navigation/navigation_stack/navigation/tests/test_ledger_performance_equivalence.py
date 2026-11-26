"""Exact geometry, graph tie order, and per-update cache lifetime checks."""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock, frame, snapshot
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration import continuous_mission as cm
from navi_intent_core.exploration.planning import dijkstra_distances, dijkstra_grid
from navi_intent_core.exploration.traversability import local_clearance_m
from navi_intent_core.exploration.types import FREE, OCCUPIED


def original_clearance(grid, cell, resolution, maximum):
    """Frozen scalar definition, independent of the optimized implementation."""
    row, column = cell
    if not (0 <= row < grid.shape[0] and 0 <= column < grid.shape[1]) or not grid[row, column]:
        return 0.
    radius, best = math.ceil(maximum/resolution), maximum
    for r in range(max(0, row-radius), min(grid.shape[0], row+radius+1)):
        for c in range(max(0, column-radius), min(grid.shape[1], column+radius+1)):
            if not grid[r, c]:
                best = min(best, math.hypot(r-row, c-column)*resolution)
    return float(min(best, min(row+1, column+1, grid.shape[0]-row,
                              grid.shape[1]-column)*resolution, maximum))


class ExactClearanceTests(unittest.TestCase):
    def test_random_obstacles_edges_and_ranges_are_bitwise_equal(self):
        rng = np.random.default_rng(2802)
        for shape in ((1, 1), (3, 7), (15, 19), (80, 60)):
            for density in (0., .05, .5, .95, 1.):
                grid = rng.random(shape) < density
                for _ in range(8):
                    cell = (int(rng.integers(shape[0])), int(rng.integers(shape[1])))
                    for resolution, maximum in ((.05, 2.), (.1, .3), (.07, .001), (.3, 0.)):
                        expected = original_clearance(grid, cell, resolution, maximum)
                        self.assertEqual(local_clearance_m(grid, cell, resolution, maximum), expected)
                self.assertEqual(local_clearance_m(grid, (-1, 0), .05), 0.)

    def test_euclidean_distance_and_map_boundary_stay_distinct(self):
        grid = np.ones((50, 50), dtype=bool)
        grid[23, 24] = False  # 3-4-5 triangle from the query point.
        self.assertEqual(local_clearance_m(grid, (20, 20), .05), .25)
        self.assertEqual(local_clearance_m(grid, (0, 20), .05), .05)


class UnitWeightSearchTests(unittest.TestCase):
    def test_distance_only_ledger_search_is_bitwise_equal_on_random_maps(self):
        rng = np.random.default_rng(1105)
        for shape in ((1, 1), (3, 8), (25, 21), (80, 64)):
            for density in (.05, .2, .8, 1.):
                mask = rng.random(shape) < density
                start = (shape[0]//2, shape[1]//2)
                for resolution in (.05, .07, .1):
                    expected, _ = dijkstra_grid(mask, start, resolution)
                    actual = dijkstra_distances(mask, start, resolution)
                    self.assertTrue(np.array_equal(actual, expected))

    def test_unit_fast_path_retains_all_distances_and_predecessor_ties(self):
        # An explicit ones field takes the unchanged weighted implementation.
        # Compare the entire predecessor grid, not only one path length.
        rng = np.random.default_rng(1028)
        for shape in ((1, 1), (3, 8), (25, 21), (48, 40)):
            for density in (.2, .8, 1.):
                mask = rng.random(shape) < density
                start = (shape[0]//2, shape[1]//2)
                for resolution in (.05, .07, .1):
                    distances, parents = dijkstra_grid(mask, start, resolution)
                    reference, previous = dijkstra_grid(mask, start, resolution, np.ones(shape))
                    self.assertTrue(np.array_equal(distances, reference))
                    self.assertTrue(np.array_equal(parents, previous))

    def test_no_diagonal_connection_through_touching_obstacles(self):
        mask = np.eye(3, dtype=bool)
        distances, _ = dijkstra_grid(mask, (0, 0), .05)
        self.assertEqual(np.count_nonzero(np.isfinite(distances)), 1)


class InflationLifetimeTests(unittest.TestCase):
    def test_one_inflation_per_update_is_recomputed_for_next_map(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        base, clock = Base(snapshot(cells)), Clock()
        explorer = cm.ContinuousExplorer(base, cm.ContinuousConfig(), clock)
        pose = Pose2D(0., .05, 0.)
        with patch.object(cm, 'inflate_occupied', wraps=cm.inflate_occupied) as inflate:
            explorer.update(pose, frame())
            self.assertEqual(inflate.call_count, 1)
            self.assertFalse(explorer._input_diagnostics['start_in_obstacle_inflation'])
            cells[35, 10] = OCCUPIED
            base.grid.value = snapshot(cells)
            clock.t = 1.1
            explorer.update(pose, frame(101.1))
            self.assertEqual(inflate.call_count, 2)
            self.assertTrue(explorer._input_diagnostics['start_in_obstacle_inflation'])

    def test_standalone_layers_keeps_two_result_contract(self):
        explorer = cm.ContinuousExplorer(Base(), cm.ContinuousConfig(), Clock())
        value, mask = explorer._layers()
        self.assertEqual(value.shape, mask.shape)


if __name__ == '__main__':
    unittest.main()
