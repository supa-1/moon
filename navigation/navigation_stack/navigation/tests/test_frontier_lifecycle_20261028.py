"""Moving observation boundaries must not become permanent wall-waypoints."""
import unittest

import numpy as np

from test_continuous_mission import (
    Base, Clock, ContinuousConfig, ContinuousExplorer, FREE, OCCUPIED,
    UNKNOWN, Pose2D, snapshot,
)


class FrontierLifecycleTests(unittest.TestCase):
    def make(self, cells=None, routes=True):
        base, clock = Base(snapshot(cells)), Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False, known_unvisited_routes_enabled=routes), clock)
        pose = Pose2D(1.05, .05, 0.)
        explorer._remember_pose(pose)
        return explorer, base, pose

    def refresh(self, explorer, base, pose, time=2.):
        explorer._time = time
        value, mask = explorer._layers()
        explorer._refresh_ledger(pose, value, mask)

    def test_boundary_later_measured_as_wall_is_resolved_not_visited(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        cells[35, 30] = OCCUPIED
        explorer, base, pose = self.make(cells, routes=False)
        explorer._add_branch('old_boundary', (2.05, .05), 'observed_frontier')
        explorer._selected_id = 'old_boundary'
        explorer._ledger[0]['blocked_confirmed_s'] = 1.
        explorer._branch_commitment = {'branch_id': 'old_boundary'}
        explorer._phase = 'forward'
        explorer._phase_origin = (pose.x, pose.y, pose.yaw)
        explorer._recovery_target = (1.75, .05)
        explorer._recovery_cycles = 2
        explorer._tracking_action = {'owner': ('recovery', 'old_boundary')}
        explorer._route_cache = {'goal': (1.75, .05), 'reason': 'test'}
        self.refresh(explorer, base, pose)
        item = explorer._ledger[0]
        self.assertEqual(item['status'], 'resolved_observation')
        self.assertIsNone(item['visited_s'])
        self.assertEqual(explorer.mission_metadata()['visited_count'], 0)
        self.assertEqual(explorer.mission_metadata()['resolved_observation_count'], 1)
        self.assertIsNone(explorer._selected_id)
        self.assertIsNone(explorer._branch_commitment)
        self.assertIsNone(explorer._phase)
        self.assertIsNone(explorer._recovery_target)
        self.assertIsNone(explorer._tracking_action)
        self.assertIsNone(explorer._route_cache)
        self.assertEqual(explorer._recovery_cycles, 0)
        self.assertFalse(explorer._unresolved())

    def test_selected_arrival_finishes_terminal_forward_recovery_before_handoff(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        explorer, base, pose = self.make(cells, routes=False)
        explorer._add_branch('branch_end', (1.25, .05), 'observed_unvisited_route')
        explorer._add_branch('next_branch', (.05, .05), 'observed_unvisited_route')
        explorer._selected_id = 'branch_end'
        explorer._branch_commitment = {'id': 'branch_end'}
        explorer._phase = 'forward'
        explorer._phase_origin = (pose.x, pose.y, pose.yaw)
        explorer._phase_since = explorer._time
        explorer._recovery_target = (1.45, .05)
        explorer._recovery_cycles = 2

        self.refresh(explorer, base, pose)

        self.assertEqual(explorer._ledger[0]['status'], 'visited')
        self.assertEqual(explorer._ledger[1]['status'], 'pending')
        self.assertIsNone(explorer._selected_id)
        self.assertIsNone(explorer._branch_commitment)
        self.assertEqual(explorer._phase, 'forward')
        self.assertEqual(explorer._recovery_target, (1.45, .05))
        self.assertEqual(explorer._recovery_cycles, 0)
        value, mask = explorer._layers()
        decision = explorer._recover(pose, value, mask)
        self.assertIsNotNone(decision)
        self.assertFalse(decision.should_stop)
        self.assertEqual(explorer._phase, 'forward')
        self.assertIsNone(explorer._selected_id)

        reached = Pose2D(1.44, .05, 0.)
        self.assertIsNone(explorer._recover(reached, value, mask))
        self.assertIsNone(explorer._phase)
        next_decision = explorer._choose_pending(reached, value, mask)
        self.assertIsNotNone(next_decision)
        self.assertEqual(explorer._selected_id, 'next_branch')

    def test_observed_frontier_disappears_but_unwalked_corridor_remains_task(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[32:38, 5:60] = FREE
        explorer, base, pose = self.make(cells)
        explorer._add_branch('observed_end', (4.85, .05), 'observed_frontier')
        self.refresh(explorer, base, pose)
        self.assertEqual(explorer._ledger[0]['status'], 'resolved_observation')
        self.assertTrue(any(item['kind'] == 'observed_unvisited_route'
            and item['status'] == 'pending' for item in explorer._ledger))
        self.assertEqual(explorer.mission_metadata()['visited_count'], 0)

    def test_old_route_goal_becoming_wall_preserves_physical_obligation(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[32:38, 5:65] = FREE
        cells[35, 60] = OCCUPIED
        explorer, base, pose = self.make(cells)
        explorer._add_branch('old_route_pixel', (5.05, .05), 'observed_unvisited_route')
        self.refresh(explorer, base, pose)
        self.assertIn(explorer._ledger[0]['status'], ('pending', 'deferred'))
        self.assertIsNone(explorer._ledger[0]['visited_s'])
        self.assertIn(explorer._ledger[0], explorer._unresolved())
        self.assertEqual(explorer.mission_metadata()['visited_count'], 0)

    def test_lost_or_uncertain_observation_does_not_resolve_branch(self):
        for classification in (UNKNOWN, 2):
            with self.subTest(classification=classification):
                cells = np.full((70, 90), FREE, dtype=np.int8)
                cells[35, 30] = classification
                explorer, base, pose = self.make(cells, routes=False)
                explorer._add_branch('uncertain_boundary', (2.05, .05), 'observed_frontier')
                self.refresh(explorer, base, pose)
                self.assertEqual(explorer._ledger[0]['status'], 'pending')

    def test_disconnected_free_area_does_not_resolve_unseen_route(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        cells[:, 25] = OCCUPIED
        explorer, base, pose = self.make(cells, routes=False)
        explorer._add_branch('disconnected_boundary', (3.05, .05), 'observed_frontier')
        self.refresh(explorer, base, pose)
        self.assertEqual(explorer._ledger[0]['status'], 'pending')

    def test_frontier_advancement_preserves_identifier_and_updates_target(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[32:38, 5:60] = FREE
        cells[32:38, 60:65] = UNKNOWN
        explorer, base, pose = self.make(cells, routes=False)
        self.refresh(explorer, base, pose)
        active = [item for item in explorer._ledger if item['status'] == 'pending']
        self.assertEqual(len(active), 1)
        item = active[0]
        identifier, old_target = item['id'], item['target_xy']
        cells[32:38, 60:62] = FREE
        base.grid.value = snapshot(cells)
        self.refresh(explorer, base, pose, time=4.)
        active = [item for item in explorer._ledger if item['status'] == 'pending']
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]['id'], identifier)
        self.assertGreater(active[0]['target_xy'][0], old_target[0])

    def test_remaining_connected_region_does_not_accumulate_wall_pixel_tasks(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[32:38, 5:60] = FREE
        explorer, base, pose = self.make(cells)
        self.refresh(explorer, base, pose)
        initial = [item for item in explorer._ledger if item['kind'] == 'observed_unvisited_route']
        self.assertEqual(len(initial), 1)
        # Extend the same corridor in a small increment, while the first route
        # goal remains unvisited in the same connected unwalked region.
        cells[32:38, 60:64] = FREE
        base.grid.value = snapshot(cells)
        self.refresh(explorer, base, pose, time=4.)
        active = [item for item in explorer._ledger if item['kind'] == 'observed_unvisited_route'
                  and item['status'] == 'pending']
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]['id'], initial[0]['id'])


if __name__ == '__main__':
    unittest.main()
