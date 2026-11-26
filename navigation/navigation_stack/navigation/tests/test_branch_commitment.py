"""Real-grid route commitment: temporary blockage must not reverse a branch."""
import math
import unittest
import numpy as np

from test_continuous_mission import (Base, Clock, ContinuousConfig, ContinuousExplorer,
    FREE, OCCUPIED, UNKNOWN, Pose2D, LaserScan2D, snapshot)
from test_continuous_forward_escape import ingest
from navi_intent_ros.intent_core import IntentConfig, IntentEngine


class BranchCommitmentTests(unittest.TestCase):
    def make(self, wide=False):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[30:41 if wide else 38, 3:70] = FREE
        if not wide:
            cells[:33] = OCCUPIED
        base, clock = Base(snapshot(cells)), Clock()
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False, route_replan_s=10.), clock)
        ex._entry_gate.released = True
        ex._last_refresh = 1.e6
        ex._add_branch('right_deep', (3.05, .05), 'observed_unvisited_route')
        ex._add_branch('other_branch', (-.45, .05), 'observed_unvisited_route')
        ex._selected_id = 'right_deep'
        pose = Pose2D(1.05, .05, 0.)
        self.step(ex, clock, pose, 0.)
        self.assertEqual(ex._selected_id, 'right_deep')
        return ex, base, clock, pose, cells

    def step(self, ex, clock, pose, t):
        clock.t = t
        scan = LaserScan2D(np.full(30, np.nan), np.linspace(-math.pi, math.pi, 30), 8., 100.+t)
        return ex.update(pose, scan)

    def obstruct(self, base, cells, column=22):
        cells[:, column] = OCCUPIED
        base.grid.value = snapshot(cells)

    def test_one_obstructed_frame_preserves_selected_task_instead_of_turning_back(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        result = self.step(ex, clock, pose, .1)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_branch_blocked_reobserving')
        self.assertEqual(ex._selected_id, 'right_deep')
        self.assertEqual(ex._ledger[0]['status'], 'pending')
        self.assertIsNone(ex._ledger[0]['visited_s'])
        evidence = ex.mission_metadata()['route_block_evidence']
        self.assertFalse(evidence['traversable'])
        self.assertTrue(evidence['in_obstacle_inflation'])

    def test_disappearing_obstacle_continues_same_branch(self):
        ex, base, clock, pose, cells = self.make()
        before = cells.copy()
        self.obstruct(base, cells)
        self.step(ex, clock, pose, .1)
        base.grid.value = snapshot(before)
        result = self.step(ex, clock, pose, .3)
        self.assertFalse(result.should_stop)
        self.assertGreater(result.waypoint_xy[0], pose.x)
        self.assertEqual(ex._selected_id, 'right_deep')
        self.assertIsNone(ex._branch_commitment['blocked_since_s'])

    def test_recovered_frontier_cannot_pay_later_deeper_goal_with_old_blockage_anchor(self):
        ex, base, clock, pose, cells = self.make()
        original = cells.copy()
        self.obstruct(base, cells)
        self.step(ex, clock, pose, .1)
        self.assertEqual(ex._ledger[0]['blocked_target_xy'], [3.05, .05])
        base.grid.value = snapshot(original)
        ex._ledger[0]['target_xy'] = (4.05, .05)
        self.step(ex, clock, pose, .3)
        self.assertNotIn('blocked_target_xy', ex._ledger[0])
        self.obstruct(base, cells)
        self.step(ex, clock, pose, .5)
        self.assertEqual(ex._ledger[0]['blocked_target_xy'], [4.05, .05])

    def test_persistent_blockage_defers_without_fake_visit_then_can_choose_rear_task(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        for t in (.1, 1., 2.):
            self.assertTrue(self.step(ex, clock, pose, t).should_stop)
        result = self.step(ex, clock, pose, 3.2)
        self.assertFalse(result.should_stop)
        self.assertEqual(ex._ledger[0]['status'], 'deferred')
        self.assertIsNone(ex._ledger[0]['visited_s'])
        self.assertEqual(ex._selected_id, 'other_branch')
        event = ex.mission_metadata()['branch_switch']
        self.assertEqual(event['old_id'], 'right_deep')
        self.assertEqual(event['switch_reason'], 'confirmed_blockage_switch_to_remaining_task')

    def test_goal_inflation_refresh_does_not_erase_current_commitment(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells, 40)
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        ex._refresh_ledger(pose, value, mask, inflated=inflated)
        self.assertEqual(ex._selected_id, 'right_deep')
        self.assertEqual(ex._ledger[0]['status'], 'pending')
        self.assertIsNone(ex._ledger[0]['visited_s'])
        self.assertIn('target_observation_invalidated_s', ex._ledger[0])

    def test_confirmed_blockage_debt_survives_later_inflation_and_retry(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        for t in (.1, 1., 2., 3.2):
            self.step(ex, clock, pose, t)
        item = ex._ledger[0]
        self.assertEqual(item['status'], 'deferred')
        cells[35, 40] = OCCUPIED
        base.grid.value = snapshot(cells)
        for now, expected in ((5., 'deferred'), (30., 'pending')):
            ex._time, ex._last_refresh = now, -math.inf
            value, mask, inflated = ex._layers(include_inflation=True)
            ex._refresh_ledger(pose, value, mask, inflated=inflated)
            self.assertEqual(item['status'], expected)
            self.assertIn(item, ex._unresolved())
            self.assertIsNone(item['visited_s'])

    def test_repeated_same_sensor_frame_does_not_confirm_blockage(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        self.step(ex, clock, pose, .1)
        ex._time += 10.
        value, mask = ex._layers()
        for _ in range(5):
            result = ex._choose_pending(pose, value, mask)
            self.assertTrue(result.should_stop)
        self.assertEqual(ex._branch_commitment['blocked_scans'], 1)
        self.assertEqual(ex._ledger[0]['status'], 'pending')

    def test_fresh_observations_confirm_blockage_while_execution_is_inactive(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        ex.set_control_active(False)
        for t in (.1, 1., 2., 3.2):
            self.step(ex, clock, pose, t)
        self.assertFalse(ex.control_active)
        self.assertEqual(ex._ledger[0]['status'], 'deferred')
        self.assertEqual(ex._selected_id, 'other_branch')

    def test_execution_recovery_exhaustion_also_preserves_unfinished_branch_debt(self):
        ex, base, clock, pose, cells = self.make()
        ex._recovery_cycles = ex.continuous_config.recovery_cycles_before_defer-1
        ex._recovery_target = (1.45, .05)
        ex._fail_forward_recovery(pose, 'continuous_recovery_targets_exhausted')
        item = ex._ledger[0]
        self.assertEqual(item['status'], 'deferred')
        self.assertTrue(item['blocked_branch_obligation'])
        self.obstruct(base, cells, 40)
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        ex._refresh_ledger(pose, value, mask, inflated=inflated)
        self.assertEqual(item['status'], 'deferred')
        self.assertIsNone(item['visited_s'])

    def test_blocked_distant_goal_advances_over_current_observed_free_short_route(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells, 30)
        result = self.step(ex, clock, pose, .1)
        self.assertFalse(result.should_stop)
        self.assertGreater(result.waypoint_xy[0], pose.x)
        self.assertEqual(ex._selected_id, 'right_deep')
        self.assertEqual(ex._phase, 'forward')
        self.assertEqual(ex._ledger[0]['status'], 'pending')

    def test_forward_successor_preferred_to_rear_branch(self):
        ex, base, clock, pose, cells = self.make(wide=True)
        cells[35, 40] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._add_branch('deeper_same_side', (4.05, -.25), 'observed_unvisited_route')
        result = self.step(ex, clock, pose, .1)
        self.assertFalse(result.should_stop)
        self.assertEqual(ex._selected_id, 'deeper_same_side')
        self.assertGreater(result.waypoint_xy[0], pose.x)
        self.assertEqual(ex._ledger[0]['successor_id'], 'deeper_same_side')
        self.assertIsNone(ex._ledger[0]['visited_s'])

    def test_wait_cannot_be_bypassed_by_recovery_alternative(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        self.step(ex, clock, pose, .1)
        value, mask = ex._layers()
        ex._start_recovery(pose, value, mask, due_to_block=True)
        result = ex._recover(pose, value, mask)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_branch_blocked_reobserving')
        self.assertEqual(ex._selected_id, 'right_deep')

    def test_operator_return_immediately_releases_branch_commitment(self):
        ex, base, clock, pose, cells = self.make()
        self.obstruct(base, cells)
        self.step(ex, clock, pose, .1)
        ex.request_return_home()
        self.assertTrue(ex._explicit_return)
        self.assertIsNone(ex._branch_commitment)
        self.assertIsNone(ex._selected_id)
        self.assertNotEqual(ex._ledger[0]['status'], 'visited')

    def test_wall_viewpoint_debt_resolves_only_after_actual_same_side_depth_traversal(self):
        ex, base, clock, pose, cells = self.make(wide=True)
        ex._defer_selected()
        cells[35, 40] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._remember_pose(Pose2D(3.05, .35, 0.))
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        ex._refresh_ledger(Pose2D(3.05, .35, 0.), value, mask, inflated=inflated)
        item = ex._ledger[0]
        self.assertEqual(item['status'], 'resolved_observation')
        self.assertIsNone(item['visited_s'])
        self.assertEqual(item['resolution_reason'], 'obsolete_goal_beside_actual_branch_traversal')
        self.assertEqual(item['resolution_evidence']['actual_xy'], [3.05, .35])

    def test_nearby_parallel_passage_across_wall_does_not_pay_branch_debt(self):
        ex, base, clock, pose, cells = self.make(wide=True)
        ex._defer_selected()
        cells[35, 40] = OCCUPIED
        cells[36, :] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._remember_pose(Pose2D(3.05, .35, 0.))
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        ex._refresh_ledger(Pose2D(3.05, .35, 0.), value, mask, inflated=inflated)
        self.assertEqual(ex._ledger[0]['status'], 'deferred')
        self.assertIsNone(ex._ledger[0]['visited_s'])

    def test_near_but_not_at_committed_depth_does_not_pay_branch_debt(self):
        ex, base, clock, pose, cells = self.make(wide=True)
        ex._defer_selected()
        cells[35, 40] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._remember_pose(Pose2D(2.75, .35, 0.))
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        ex._refresh_ledger(Pose2D(2.75, .35, 0.), value, mask, inflated=inflated)
        self.assertEqual(ex._ledger[0]['status'], 'deferred')

    def test_open_unwalked_short_target_is_not_resolved_by_nearby_trail(self):
        ex, base, clock, pose, cells = self.make(wide=True)
        ex._defer_selected()
        ex._remember_pose(Pose2D(3.05, .35, 0.))
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        self.assertTrue(mask[value.world_to_cell(ex._ledger[0]['target_xy'])])
        ex._refresh_ledger(Pose2D(3.05, .35, 0.), value, mask, inflated=inflated)
        self.assertEqual(ex._ledger[0]['status'], 'deferred')
        self.assertIsNone(ex._ledger[0]['visited_s'])

    def test_successor_links_reject_two_and_three_node_cycles(self):
        ex, base, clock, pose, cells = self.make()
        ex._add_branch('third', (4.05, .05), 'observed_unvisited_route')
        a, b, c = ex._ledger
        a['successor_id'] = b['id']
        self.assertTrue(ex._successor_would_cycle(b, a))
        b['successor_id'] = c['id']
        self.assertTrue(ex._successor_would_cycle(c, a))
        self.assertFalse(ex._successor_would_cycle(a, c))

    def test_visited_shallower_successor_never_pays_deep_branch_obligation(self):
        for deferred_first in (False, True):
            with self.subTest(deferred_first=deferred_first):
                ex, base, clock, pose, cells = self.make(wide=True)
                if deferred_first:
                    ex._defer_selected()
                ex._add_branch('shallow_successor', (2.05, .05), 'observed_unvisited_route')
                cells[35, 40] = OCCUPIED
                base.grid.value = snapshot(cells)
                if deferred_first:
                    ex._ledger[0]['successor_id'] = 'shallow_successor'
                else:
                    self.step(ex, clock, pose, .1)
                    self.assertEqual(ex._selected_id, 'shallow_successor')
                ex._ledger[-1]['status'] = 'visited'
                ex._ledger[-1]['visited_s'] = ex._time
                current = Pose2D(2.05, .05, 0.)
                ex._remember_pose(current)
                ex._last_refresh = -math.inf
                value, mask, inflated = ex._layers(include_inflation=True)
                ex._refresh_ledger(current, value, mask, inflated=inflated)
                old = ex._ledger[0]
                self.assertTrue(old['blocked_branch_obligation'])
                self.assertIn(old['status'], ('pending', 'deferred'))
                self.assertIn(old, ex._unresolved())
                self.assertIsNone(old['visited_s'])

    def test_confirmed_disappeared_frontier_is_observation_resolved_not_visited(self):
        ex, base, clock, pose, cells = self.make()
        item = ex._ledger[0]
        item['kind'] = 'observed_frontier'
        self.obstruct(base, cells)
        for t in (.1, 1., 2., 3.2):
            self.step(ex, clock, pose, t)
        self.assertEqual(item['status'], 'deferred')
        self.assertIsNotNone(item['blocked_confirmed_s'])
        cells[35, 40] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._last_refresh = -math.inf
        value, mask, inflated = ex._layers(include_inflation=True)
        ex._refresh_ledger(pose, value, mask, inflated=inflated)
        self.assertEqual(item['status'], 'resolved_observation')
        self.assertIsNone(item['visited_s'])

    def test_frontier_successor_does_not_erase_old_viewpoint_before_reobservation(self):
        ex, base, clock, pose, cells = self.make(wide=True)
        item = ex._ledger[0]
        item['kind'] = 'observed_frontier'
        ex._add_branch('same_branch_next', (2.05, .05), 'observed_unvisited_route')
        cells[35, 40] = OCCUPIED
        base.grid.value = snapshot(cells)
        self.step(ex, clock, pose, .1)
        self.assertEqual(ex._selected_id, 'same_branch_next')
        for t in (.2, 1.2, 2.2, 3.3):
            ex._time, ex._last_refresh, ex._last_sensor_stamp = t, -math.inf, 100.+t
            value, mask, inflated = ex._layers(include_inflation=True)
            ex._refresh_ledger(pose, value, mask, inflated=inflated)
            self.assertEqual(item['status'], 'pending' if t < 3.3 else 'resolved_observation')
            self.assertIsNone(item['visited_s'])

    def test_confirmed_frontier_unknown_or_disconnected_free_stays_unresolved(self):
        for classification in (UNKNOWN, FREE):
            with self.subTest(classification=classification):
                ex, base, clock, pose, cells = self.make(wide=True)
                item = ex._ledger[0]
                item['kind'] = 'observed_frontier'
                ex._defer_selected()
                cells[:, 30] = OCCUPIED
                cells[35, 40] = classification
                base.grid.value = snapshot(cells)
                ex._last_refresh = -math.inf
                value, mask, inflated = ex._layers(include_inflation=True)
                ex._refresh_ledger(pose, value, mask, inflated=inflated)
                self.assertEqual(item['status'], 'deferred')
                self.assertIsNone(item['visited_s'])

    def test_clear_forward_recovery_tracks_without_renewing_episode(self):
        ex, base, clock, initial, cells = self.make(wide=True)
        value, mask = ex._layers()
        pose = Pose2D(initial.x, initial.y, math.radians(-29.6))
        ex._phase_origin = (pose.x, pose.y, 0.)
        result = ex._select_forward_recovery(pose, value, mask)
        self.assertEqual(result.reason, 'continuous_forward_recovery')
        target, phase_since = ex._recovery_target, ex._phase_since
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
        advice = ingest(engine, ex, result, pose, 100., 0.)
        self.assertTrue(advice['valid'])
        self.assertGreater(advice['vx_mps'], 0.)
        self.assertGreater(advice['wz_rps'], 0.)
        self.assertIsNone(result.target_yaw_rad)
        goal_yaw = math.atan2(target[1]-pose.y, target[0]-pose.x)
        for t in (.1, .2, .3, 1., 2.):
            ex._time, ex._last_sensor_stamp = t, 100.+t
            current = Pose2D(pose.x+.03*t*math.cos(goal_yaw),
                             pose.y+.03*t*math.sin(goal_yaw), goal_yaw)
            result = ex._finish(ex._recover(current, value, mask))
            advice = ingest(engine, ex, result, current, 100.+t, t)
            self.assertEqual(result.motion_mode, 'track')
            self.assertTrue(advice['valid'])
            self.assertGreater(advice['vx_mps'], 0.)
            self.assertEqual(ex._phase_since, phase_since)
            self.assertEqual(ex._recovery_target, target)
            self.assertEqual(ex.mission_metadata(False)['revalidation_stamp_s'], 100.+t)


if __name__ == '__main__':
    unittest.main()
