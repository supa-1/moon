"""Atomic contracts for unvisited physical branch obligations."""

import unittest

import numpy as np

from test_continuous_mission import (
    Base,
    Clock,
    ContinuousConfig,
    ContinuousExplorer,
    FREE,
    OCCUPIED,
    Pose2D,
    snapshot,
)
from navi_intent_core.exploration.planning import dijkstra_distances


class PhysicalBranchObligationTests(unittest.TestCase):
    def make(self, cells=None):
        base, clock = Base(snapshot(cells)), Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
        ), clock)
        pose = Pose2D(1.05, 0.05, 0.0)
        explorer._remember_pose(pose)
        explorer._entry_gate.released = True
        explorer._time = 2.0
        explorer._last_sensor_stamp = 102.0
        return explorer, base, pose

    def test_unvisited_route_endpoint_becoming_occupied_stays_unresolved(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        # With the test map origin/resolution this is world (2.05, 0.05).
        cells[35, 30] = OCCUPIED
        explorer, _, pose = self.make(cells)
        explorer._add_branch('unwalked_physical_route', (2.05, 0.05),
                             'observed_unvisited_route')
        item = explorer._ledger[0]
        self.assertIsNone(explorer._selected_id)

        value, mask, inflated = explorer._layers(include_inflation=True)
        explorer._refresh_ledger(pose, value, mask, inflated=inflated)

        self.assertIn(item['status'], ('pending', 'deferred'))
        self.assertIn(item, explorer._unresolved())
        self.assertIsNone(item['visited_s'])
        self.assertNotEqual(item.get('resolution_reason'),
                            'goal_replaced_by_observed_obstacle')

    def test_last_deferred_physical_obligation_does_not_start_auto_return(self):
        explorer, _, pose = self.make()
        explorer._add_branch('only_unwalked_route', (2.05, 0.05),
                             'observed_unvisited_route')
        item = explorer._ledger[0]
        explorer._selected_id = item['id']
        explorer._branch_commitment = {
            'id': item['id'],
            'target_xy': list(item['target_xy']),
            'approach_xy': [pose.x, pose.y],
            'heading_rad': 0.0,
            'blocked_since_s': explorer._time - 4.0,
            'blocked_scans': 3,
            'last_blocked_scan_s': explorer._last_sensor_stamp,
        }

        explorer._defer_selected()

        self.assertEqual(item['status'], 'deferred')
        self.assertTrue(item['blocked_branch_obligation'])
        self.assertIn(item, explorer._unresolved())
        self.assertFalse(explorer._auto_return)
        self.assertFalse(explorer.mission_metadata(False)['continuous_returning_home'])

    def test_deferred_physical_obligation_becomes_pending_at_retry_deadline(self):
        explorer, _, pose = self.make()
        explorer._add_branch('temporarily_blocked_arm', (2.05, 0.05),
                             'observed_unvisited_route')
        item = explorer._ledger[0]
        explorer._selected_id = item['id']
        explorer._branch_commitment = {
            'id': item['id'],
            'target_xy': list(item['target_xy']),
            'approach_xy': [pose.x, pose.y],
            'heading_rad': 0.0,
            'blocked_since_s': explorer._time - 4.0,
            'blocked_scans': 3,
            'last_blocked_scan_s': explorer._last_sensor_stamp,
        }
        explorer._defer_selected()
        retry_after = item['retry_after_s']

        value, mask, inflated = explorer._layers(include_inflation=True)
        explorer._last_refresh = retry_after
        explorer._time = retry_after - 0.01
        explorer._refresh_ledger(pose, value, mask, inflated=inflated)
        self.assertEqual(item['status'], 'deferred')
        self.assertFalse(explorer._auto_return)

        explorer._time = retry_after
        explorer._refresh_ledger(pose, value, mask, inflated=inflated)
        self.assertEqual(item['status'], 'pending')
        self.assertIn(item, explorer._pending())
        self.assertFalse(explorer._auto_return)

        decision = explorer._choose_pending(pose, value, mask)
        self.assertIsNotNone(decision)
        self.assertEqual(explorer._selected_id, item['id'])

    @staticmethod
    def _raw_route_layers(cells, start):
        value = snapshot(cells)
        mask = cells == FREE
        distances = dijkstra_distances(mask, start, value.resolution_m)
        return value, mask, distances

    def test_invalidated_route_retargets_within_same_open_passage(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        # A five-cell-wide passage can remain connected around one FREE target
        # excluded only by footprint inflation.  The physical obligation keeps
        # its identity and moves deeper into this same observed-free component.
        cells[33:38, 10:51] = FREE
        old_cell = (35, 30)
        value, mask, distances = self._raw_route_layers(cells, (35, 10))
        mask[old_cell] = False
        distances = dijkstra_distances(mask, (35, 10), value.resolution_m)
        explorer, _, _ = self.make(cells)
        explorer._home = value.cell_to_world((35, 10))
        explorer._initial_yaw = 0.0
        explorer._actual_trail = [value.cell_to_world((35, column))
                                  for column in range(10, 20)]
        old_target = value.cell_to_world(old_cell)
        explorer._add_branch('same_passage', old_target,
                             'observed_unvisited_route')
        item = explorer._ledger[0]
        item['target_observation_invalidated_s'] = explorer._time

        explorer._remember_unvisited_routes(
            value, mask, distances, addition_budget=2)

        self.assertNotEqual(item['target_xy'], old_target)
        self.assertNotIn('target_observation_invalidated_s', item)
        self.assertEqual(item['status'], 'pending')
        self.assertIsNone(item['visited_s'])

    def test_invalidated_route_cannot_retarget_across_one_cell_wall(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        # Two long parallel passages are joined only at the far-left end.  The
        # old route pixel is a wall cell between them.  Exempting that one cell
        # from a line-of-sight check must not let the old duty jump through the
        # wall and become the other passage's duty.
        cells[34, 10:51] = FREE
        cells[36, 10:51] = FREE
        cells[34:37, 10] = FREE
        old_cell = (35, 30)
        value, mask, distances = self._raw_route_layers(cells, (34, 10))
        explorer, _, _ = self.make(cells)
        explorer._home = value.cell_to_world((34, 10))
        explorer._initial_yaw = 0.0
        explorer._actual_trail = [value.cell_to_world((34, column))
                                  for column in range(10, 51)]
        old_target = value.cell_to_world(old_cell)
        explorer._add_branch('old_upper_passage', old_target,
                             'observed_unvisited_route')
        item = explorer._ledger[0]
        item['target_observation_invalidated_s'] = explorer._time

        explorer._remember_unvisited_routes(
            value, mask, distances, addition_budget=2)

        self.assertEqual(item['target_xy'], old_target)
        self.assertIn('target_observation_invalidated_s', item)
        self.assertIn(item, explorer._unresolved())
        other = [candidate for candidate in explorer._ledger
                 if candidate['id'] != item['id']
                 and candidate['kind'] == 'observed_unvisited_route']
        self.assertTrue(other, explorer._ledger)


if __name__ == '__main__':
    unittest.main()
