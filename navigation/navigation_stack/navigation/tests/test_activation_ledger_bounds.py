"""Execution-session determinism and bounded ledger work regressions."""
import unittest
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock, frame
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer,
)
from navi_intent_core.exploration.types import FrontierCluster


class ActivationSessionTests(unittest.TestCase):
    def make(self):
        base, clock = Base(), Clock()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            preactivation_ledger_freeze_enabled=True,
            preactivation_warmup_scans=5,
            known_unvisited_routes_enabled=False), clock)
        # This test isolates fixed ledger admission from the independent entry
        # commitment exercised by test_continuous_entry_commitment.py.
        explorer._entry_gate.released = True
        explorer.set_control_active(False)
        return explorer, base, clock

    @staticmethod
    def clusters(base):
        cells = [(35, 20), (35, 30)]
        # This route appears only after the fixed initial window.  Different
        # operator wait durations must not admit it before execution starts.
        if base.grid.scan_count > 5:
            cells.append((35, 40))
        return [FrontierCluster(index, np.asarray([cell], dtype=np.int32),
            cell, base.grid.value.cell_to_world(cell), 10, 0.)
            for index, cell in enumerate(cells)]

    def run_inactive_for(self, seconds):
        explorer, base, clock = self.make()
        with patch(
                'navi_intent_core.exploration.continuous_mission.extract_frontier_clusters',
                side_effect=lambda *args, **kwargs: self.clusters(base)):
            for second in range(seconds):
                clock.t = float(second)
                decision = explorer.update(
                    Pose2D(.05, .05, 0.), frame(100.+clock.t))
        return explorer, base, clock, decision

    def test_waiting_17_or_62_seconds_keeps_same_initial_ledger_and_selection(self):
        short, short_base, _, short_decision = self.run_inactive_for(17)
        long, long_base, _, long_decision = self.run_inactive_for(62)
        short_meta, long_meta = short.mission_metadata(), long.mission_metadata()
        self.assertEqual(short_base.grid.scan_count, 17)
        self.assertEqual(long_base.grid.scan_count, 62)
        self.assertEqual(short_meta['preactivation_ledger_signature'],
                         long_meta['preactivation_ledger_signature'])
        self.assertEqual(short_meta['preactivation_selected_id'],
                         long_meta['preactivation_selected_id'])
        self.assertEqual(len(short_meta['branch_ledger']), 2)
        self.assertEqual(len(long_meta['branch_ledger']), 2)
        self.assertFalse(short_decision.should_stop, short_decision.reason)
        self.assertFalse(long_decision.should_stop, long_decision.reason)

    def test_first_takeover_keeps_valid_preview_without_reset_or_second_warmup(self):
        explorer, base, clock, preview = self.run_inactive_for(17)
        before_count = base.grid.scan_count
        before_signature = explorer.mission_metadata()[
            'preactivation_ledger_signature']
        self.assertFalse(preview.should_stop, preview.reason)

        explorer.set_control_active(True)
        metadata = explorer.mission_metadata()
        self.assertEqual(base.grid.scan_count, before_count)
        self.assertTrue(metadata['activation_session_started'])
        self.assertFalse(metadata['preactivation_ledger_frozen'])
        self.assertEqual(metadata['startup_required_scans'], 5)
        clock.t += 1.
        decision = explorer.update(Pose2D(.05, .05, 0.), frame(200.+clock.t))
        self.assertFalse(decision.should_stop, decision.reason)
        self.assertEqual(base.grid.scan_count, before_count+1)

        # A watchdog false/true edge belongs to the same execution session.
        explorer.set_control_active(False)
        explorer.set_control_active(True)
        self.assertEqual(base.grid.scan_count, before_count+1)
        metadata = explorer.mission_metadata()
        self.assertTrue(metadata['activation_session_started'])
        self.assertFalse(metadata['preactivation_ledger_frozen'])
        self.assertEqual(metadata['preactivation_ledger_signature'], before_signature)

    def test_blocked_preview_cannot_switch_or_retire_frozen_obligation(self):
        explorer, _, _, _ = self.run_inactive_for(17)
        before = explorer.mission_metadata()
        pose = Pose2D(.05, .05, 0.)
        value, mask = explorer._layers()
        with patch.object(explorer, '_reuse_route', return_value=None), \
                patch.object(explorer, '_route', return_value=None):
            decision = explorer._choose_pending(pose, value, mask)
        after = explorer.mission_metadata()
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason,
                         'continuous_preactivation_selected_route_unavailable')
        self.assertEqual(after['selected_branch_id'], before['selected_branch_id'])
        self.assertEqual(after['branch_ledger'], before['branch_ledger'])


class LedgerBoundTests(unittest.TestCase):
    def make(self, **settings):
        base, clock = Base(), Clock()
        settings.setdefault('startup_gate_enabled', False)
        settings.setdefault('known_unvisited_routes_enabled', False)
        explorer = ContinuousExplorer(base, ContinuousConfig(**settings), clock)
        pose = Pose2D(.05, .05, 0.)
        explorer._remember_pose(pose)
        return explorer, base, clock, pose

    def test_route_choice_pages_candidates_without_deleting_obligations(self):
        explorer, _, _, pose = self.make(ledger_candidate_workset_size=3)
        for index in range(8):
            explorer._add_branch('task_' + str(index),
                (.55+index*.4, .05), 'observed_frontier')
        value, mask = explorer._layers()
        with patch.object(explorer, '_route', return_value=None) as route:
            self.assertIsNone(explorer._choose_pending(pose, value, mask))
            first = explorer._candidate_workset_ids
            self.assertEqual(route.call_count, 3)
            route.reset_mock()
            self.assertIsNone(explorer._choose_pending(pose, value, mask))
            second = explorer._candidate_workset_ids
            self.assertEqual(route.call_count, 3)
        self.assertTrue(set(first).isdisjoint(second))
        self.assertEqual(len(explorer._pending()), 8)
        self.assertEqual(len(explorer._unresolved()), 8)
        self.assertTrue(all(item['status'] == 'pending'
                            for item in explorer._ledger))

    def test_refresh_admits_bounded_new_tasks_then_reconsiders_overflow(self):
        explorer, base, _, pose = self.make(
            ledger_max_new_tasks_per_refresh=2)
        cells = [(35, column) for column in (20, 30, 40, 50, 60)]
        clusters = [FrontierCluster(index, np.asarray([cell], dtype=np.int32),
            cell, base.grid.value.cell_to_world(cell), 10, 0.)
            for index, cell in enumerate(cells)]
        with patch(
                'navi_intent_core.exploration.continuous_mission.extract_frontier_clusters',
                return_value=clusters):
            explorer._time = 2.
            value, mask = explorer._layers()
            explorer._refresh_ledger(pose, value, mask)
            self.assertEqual(len(explorer._pending()), 2)
            self.assertEqual(
                explorer._planning_metrics['ledger_new_tasks_deferred'], 3)

            explorer._time = 4.
            value, mask = explorer._layers()
            explorer._refresh_ledger(pose, value, mask)
        # The first page was retained and the next page was admitted; no task
        # was evicted merely to satisfy the bound.
        self.assertEqual(len(explorer._pending()), 4)
        self.assertEqual(len({item['id'] for item in explorer._ledger}), 4)

    def test_first_refresh_prioritizes_inward_cluster_before_row_major_rear(self):
        explorer, base, _, pose = self.make(
            ledger_max_new_tasks_per_refresh=2)
        explorer._home = (pose.x, pose.y)
        explorer._initial_yaw = 0.
        cells = [(35, 0), (35, 4), (35, 30)]
        clusters = [FrontierCluster(index, np.asarray([cell], dtype=np.int32),
            cell, base.grid.value.cell_to_world(cell), 10, 0.)
            for index, cell in enumerate(cells)]
        with patch(
                'navi_intent_core.exploration.continuous_mission.extract_frontier_clusters',
                return_value=clusters), \
                patch.object(explorer, '_leaves_home_backwards', return_value=False):
            explorer._time = 2.
            value, mask = explorer._layers()
            explorer._refresh_ledger(pose, value, mask)
        self.assertEqual(len(explorer._pending()), 2)
        self.assertTrue(any(item['target_xy'][0] > pose.x
                            for item in explorer._pending()))


if __name__ == '__main__':
    unittest.main()
