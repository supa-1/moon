"""Geometry equivalence and search lifetime regressions for sparse-map work."""
import math
from dataclasses import replace
from unittest.mock import patch
import unittest

import numpy as np

from test_continuous_mission import Base, Clock, frame, snapshot
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration import continuous_mission as cm
from navi_intent_core.exploration.planning import path_clearance_cost_multiplier
from navi_intent_core.exploration.types import FREE, UNKNOWN


class SparseClearanceTests(unittest.TestCase):
    def test_matches_nearest_blocked_octile_distance_including_map_edges(self):
        rng = np.random.default_rng(20261028)
        for shape in ((1, 1), (3, 7), (12, 15), (19, 9)):
            for density in (0., .05, .5, 1.):
                mask = rng.random(shape) < density
                actual = path_clearance_cost_multiplier(mask, .05, .50, 1.)
                padded = np.pad(mask, 1, constant_values=False)
                blocked = np.argwhere(~padded)
                for row, col in np.argwhere(mask):
                    delta = np.abs(blocked-np.array((row+1, col+1)))
                    octile = delta.max(axis=1)+(math.sqrt(2.)-1.)*delta.min(axis=1)
                    clearance = float(octile.min())*.05
                    expected = 1.+max(0., (.5-clearance)/.5)**2
                    self.assertAlmostEqual(actual[row, col], expected, places=14)
                self.assertTrue(np.all(np.isinf(actual[~mask])))

    def test_zero_weight_preserves_legacy_no_cost_contract(self):
        self.assertTrue(np.array_equal(
            path_clearance_cost_multiplier(np.zeros((8, 9), dtype=bool), .05, .5, 0.),
            np.ones((8, 9))))


class SharedSearchTests(unittest.TestCase):
    def make(self):
        cells = np.full((70, 90), UNKNOWN, dtype=np.int8)
        cells[25:45, 5:30] = FREE
        cells[25:45, 40:65] = FREE
        value = snapshot(cells)
        base, clock = Base(value), Clock()
        base.config = replace(base.config, planner=replace(base.config.planner,
            path_clearance_weight=1.))
        explorer = cm.ContinuousExplorer(base, cm.ContinuousConfig(startup_gate_enabled=False), clock)
        pose = Pose2D(0., .05, 0.)
        explorer._remember_pose(pose)
        explorer._add_branch('disconnected1', value.cell_to_world((30, 45)), 'observed_frontier')
        explorer._add_branch('disconnected2', value.cell_to_world((35, 50)), 'observed_frontier')
        explorer._add_branch('reachable', value.cell_to_world((35, 25)), 'observed_frontier')
        explorer._selected_id = 'disconnected1'
        return explorer, pose, value, cells == FREE

    def test_one_weighted_search_for_multiple_candidate_goals(self):
        explorer, pose, value, mask = self.make()
        with patch.object(cm, 'dijkstra_grid', wraps=cm.dijkstra_grid) as search:
            decision = explorer._choose_pending(pose, value, mask)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(explorer._selected_id, 'reachable')
        self.assertFalse(decision.should_stop)

    def test_next_call_recomputes_after_map_and_pose_change(self):
        explorer, pose, value, mask = self.make()
        with patch.object(cm, 'dijkstra_grid', wraps=cm.dijkstra_grid) as search:
            self.assertIsNotNone(explorer._choose_pending(pose, value, mask))
            mask[:, 20] = False  # Newly observed wall cuts off former goal.
            current = Pose2D(.05, .05, 0.)
            decision = explorer._choose_pending(current, value, mask)
        self.assertGreaterEqual(search.call_count, 2)
        self.assertEqual(explorer._selected_id, 'reachable')
        self.assertEqual(decision.reason, 'continuous_forward_recovery')
        self.assertLess(decision.waypoint_xy[0], value.cell_to_world((35, 20))[0])
        self.assertTrue(cm.traversable_line_of_sight(mask,
            value.world_to_cell((current.x, current.y)), value.world_to_cell(decision.waypoint_xy)))

    def test_timing_covers_wrapper_as_well_as_base(self):
        explorer, pose, _, _ = self.make()
        explorer.update(pose, frame())
        timing = explorer.last_update_timing_s
        self.assertEqual(set(timing), {'prepare', 'base', 'layers_and_inputs',
            'branch_ledger', 'decision_and_recovery', 'total'})
        self.assertAlmostEqual(sum(value for key, value in timing.items() if key != 'total'),
            timing['total'], places=8)


if __name__ == '__main__':
    unittest.main()
