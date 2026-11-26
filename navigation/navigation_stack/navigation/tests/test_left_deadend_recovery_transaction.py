"""Regression tests for a blocked return turn at a branch end."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer,
)


class LeftDeadendRecoveryTransactionTests(unittest.TestCase):
    def make(self):
        base = Base()
        explorer = ContinuousExplorer(base,
            ContinuousConfig(startup_gate_enabled=False,
                             known_unvisited_routes_enabled=False), Clock())
        explorer._entry_gate.released = True
        return explorer, base

    @staticmethod
    def commitment(task_id, target, pose, heading):
        return dict(id=task_id, target_xy=list(target),
            approach_xy=[pose.x, pose.y], heading_rad=heading,
            blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)

    def test_rejected_return_preview_keeps_recovery_and_original_ownership(self):
        ex, base = self.make()
        pose = Pose2D(.05, .05, 0.)
        snapshot = base.grid.value
        mask = np.ones(snapshot.shape, dtype=bool)
        old_target, rejected_target = (.55, .05), (.05, .55)
        ex._last_sensor_stamp = 100.
        ex._phase = 'waiting'
        ex._phase_origin = (pose.x, pose.y, pose.yaw)
        ex._ledger = [
            dict(id='return_route', status='pending', target_xy=old_target),
            dict(id='blocked_preview', status='pending', target_xy=rejected_target),
        ]
        old_ledger = [dict(item) for item in ex._ledger]
        ex._selected_id = 'return_route'
        old_commitment = self.commitment('return_route', old_target, pose, 0.)
        ex._branch_commitment = dict(old_commitment)
        old_cache = dict(goal=old_target, reason='old', cursor=2,
            path=np.asarray(((pose.x, pose.y), old_target)))
        ex._route_cache = old_cache
        candidate = ex._motion(pose, 'continuous_revisit_pending_branch', rejected_target)

        def choose(*_args, **_kwargs):
            ex._selected_id = 'blocked_preview'
            ex._branch_commitment = self.commitment(
                'blocked_preview', rejected_target, pose, math.pi/2)
            old_cache['cursor'] = 7
            ex._route_cache = dict(goal=rejected_target, reason='preview', cursor=0,
                path=np.asarray(((pose.x, pose.y), rejected_target)))
            ex._ledger[0]['status'] = 'deferred'
            return candidate

        blocked = ex._stop('continuous_turn_footprint_blocked')
        with patch.object(ex, '_choose_pending', side_effect=choose), \
             patch.object(ex, '_usable', return_value=True), \
             patch.object(ex, '_align_junction_route', return_value=blocked), \
             patch.object(ex, '_cancel_recovery', wraps=ex._cancel_recovery) as cancel:
            result = ex._try_recovery_alternative(pose, snapshot, mask)

        self.assertIsNone(result)
        cancel.assert_not_called()
        self.assertEqual(ex._phase, 'waiting')
        self.assertEqual(ex._selected_id, 'return_route')
        self.assertEqual(ex._branch_commitment, old_commitment)
        self.assertIs(ex._route_cache, old_cache)
        self.assertEqual(ex._route_cache['cursor'], 2)
        self.assertEqual(ex._ledger, old_ledger)
        self.assertEqual(ex._recovery_alternative_result,
                         'mission_route_rejected_before_commit')
        self.assertEqual(ex._recovery_rejection,
                         'continuous_turn_footprint_blocked')

    def test_rejected_preview_falls_through_to_displacement_recovery(self):
        ex, base = self.make()
        pose = Pose2D(.05, .05, 0.)
        snapshot = base.grid.value
        mask = np.ones(snapshot.shape, dtype=bool)
        target = (.05, .55)
        ex._last_sensor_stamp = 100.
        ex._phase = 'waiting'
        ex._phase_origin = (pose.x, pose.y, pose.yaw)
        ex._recovery_retry_after = ex._time
        ex._ledger = [dict(id='return_route', status='pending', target_xy=target)]
        ex._selected_id = 'return_route'
        ex._branch_commitment = self.commitment(
            'return_route', target, pose, math.pi/2)
        candidate = ex._motion(pose, 'continuous_revisit_pending_branch', target)
        fallback = ex._motion(pose, 'continuous_forward_recovery', (.25, .05))

        def choose(*_args, **_kwargs):
            ex._route_cache = dict(goal=target, reason='preview', cursor=0,
                path=np.asarray(((pose.x, pose.y), target)))
            return candidate

        with patch.object(ex, '_choose_pending', side_effect=choose), \
             patch.object(ex, '_usable', return_value=True), \
             patch.object(ex, '_align_junction_route',
                          return_value=ex._stop('continuous_turn_footprint_blocked')), \
             patch.object(ex, '_observe_blocked_recovery_start'), \
             patch.object(ex, '_select_forward_recovery', return_value=fallback) as select:
            result = ex._recover(pose, snapshot, mask)

        self.assertIs(result, fallback)
        select.assert_called_once_with(pose, snapshot, mask)
        self.assertEqual(ex._phase, 'waiting')

    def test_accepted_preview_commits_after_guard_and_preserves_action(self):
        ex, base = self.make()
        pose = Pose2D(.05, .05, 0.)
        snapshot = base.grid.value
        mask = np.ones(snapshot.shape, dtype=bool)
        target = (.05, .55)
        ex._phase = 'waiting'
        ex._ledger = [dict(id='old', status='pending', target_xy=(.55, .05)),
                      dict(id='new', status='pending', target_xy=target)]
        ex._selected_id = 'old'
        ex._branch_commitment = self.commitment('old', (.55, .05), pose, 0.)
        candidate = ex._motion(pose, 'continuous_revisit_pending_branch', target)

        def choose(*_args, **_kwargs):
            ex._selected_id = 'new'
            ex._branch_commitment = self.commitment('new', target, pose, math.pi/2)
            ex._route_cache = dict(goal=target, reason='new', cursor=0,
                path=np.asarray(((pose.x, pose.y), target)))
            return candidate

        with patch.object(ex, '_choose_pending', side_effect=choose), \
             patch.object(ex, '_usable', return_value=True), \
             patch.object(ex, '_align_junction_route', return_value=candidate):
            result = ex._try_recovery_alternative(pose, snapshot, mask)

        self.assertIs(result, candidate)
        self.assertEqual(ex._selected_id, 'new')
        self.assertEqual(ex._branch_commitment['id'], 'new')
        self.assertIsNone(ex._phase)


if __name__ == '__main__':
    unittest.main()
