"""Pending branch selection uses executable global route cost.

These tests model the shared return corridor after completing one arm of a
T-junction.  Endpoint distance is deliberately misleading: the entrance-side
obligation is closer in Euclidean space, while the other arm has the shorter
executable route from the current pose.
"""

import math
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


class BranchRoutePriorityTests(unittest.TestCase):
    def make(self, *, workset_size=8):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[12:54, 36:45] = FREE
        cells[31:40, 10:45] = FREE
        base, clock = Base(snapshot(cells)), Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            route_replan_s=10.0,
            ledger_candidate_workset_size=workset_size,
        ), clock)
        explorer._entry_gate.released = True
        explorer._last_refresh = 1.0e6
        explorer._add_branch('completed_right_dead_end', (3.05, -2.05),
                             'observed_unvisited_route')
        explorer._ledger[-1]['status'] = 'visited'
        explorer._ledger[-1]['visited_s'] = 1.0
        explorer._add_branch('near_entrance_endpoint', (0.55, 0.05),
                             'observed_unvisited_route')
        explorer._add_branch('shorter_side_route', (3.05, 1.45),
                             'observed_unvisited_route')
        # The lower arm is complete and the robot is returning north.  Both
        # pending tasks share the corridor up to the junction.
        pose = Pose2D(3.05, -1.85, math.pi / 2.0)
        value, mask = explorer._layers()
        explorer._ever_departed = True
        return explorer, pose, value, mask

    def test_global_path_cost_beats_nearer_endpoint(self):
        explorer, pose, value, mask = self.make()
        entrance = explorer._ledger[1]
        side = explorer._ledger[2]
        self.assertLess(math.dist((pose.x, pose.y), entrance['target_xy']),
                        math.dist((pose.x, pose.y), side['target_xy']))

        decision = explorer._choose_pending(pose, value, mask)

        self.assertIsNotNone(decision)
        self.assertEqual(explorer._selected_id, 'shorter_side_route')
        self.assertEqual(entrance['status'], 'pending')
        self.assertEqual(side['status'], 'pending')
        self.assertEqual(
            explorer.mission_metadata(False)['branch_selection_policy'],
            'committed-task-otherwise-global-route-cost-v2',
        )

    def test_existing_commitment_cannot_be_preempted_by_shorter_route(self):
        explorer, pose, value, mask = self.make()
        owner = explorer._ledger[1]
        explorer._selected_id = owner['id']
        explorer._branch_commitment = {
            'id': owner['id'],
            'target_xy': list(owner['target_xy']),
            'approach_xy': [pose.x, pose.y],
            'heading_rad': math.atan2(owner['target_xy'][1] - pose.y,
                                      owner['target_xy'][0] - pose.x),
            'blocked_since_s': None,
            'blocked_scans': 0,
            'last_blocked_scan_s': None,
        }

        decision = explorer._choose_pending(pose, value, mask)

        self.assertIsNotNone(decision)
        self.assertEqual(explorer._selected_id, owner['id'])
        self.assertEqual(explorer._branch_commitment['id'], owner['id'])
        self.assertEqual(explorer._ledger[2]['status'], 'pending')

    def test_workset_of_one_still_selects_global_shortest_route(self):
        explorer, pose, value, mask = self.make(workset_size=1)

        decision = explorer._choose_pending(pose, value, mask)

        self.assertIsNotNone(decision)
        self.assertEqual(explorer._selected_id, 'shorter_side_route')
        self.assertEqual(explorer._candidate_workset_ids,
                         ('shorter_side_route',))
        self.assertEqual(
            explorer.mission_metadata(False)['planning_metrics'][
                'ledger_candidate_workset'], 1)


if __name__ == '__main__':
    unittest.main()
