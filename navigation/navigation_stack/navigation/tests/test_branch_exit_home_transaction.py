"""Regression contracts for physical branch exit and final trail return."""
from dataclasses import replace
import math
from pathlib import Path
import re
import unittest
from unittest.mock import patch

import numpy as np

from test_continuous_mission import (
    Base, Clock, LaserScan2D, Pose2D, frame, snapshot)
from navi_intent_core.exploration.continuous_mission import (
    BRANCH_EXIT_DIRECT_TURN_POLICY, BRANCH_EXIT_DIRECT_TURN_REASON,
    BRANCH_EXIT_TRAIL_RETURN_REASON, BRANCH_EXIT_TURN_TRACE_RETURN_REASON,
    ContinuousConfig, ContinuousExplorer,
    FAILSAFE_TRAIL_ALIGN_REASON, FAILSAFE_TRAIL_RETURN_REASON)


class BranchExitHomeTransactionTests(unittest.TestCase):
    def make(self, required=2):
        explorer = ContinuousExplorer(Base(), ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            single_branch_return_enabled=False,
            single_branch_terminal_confirm_s=3.,
            single_branch_terminal_min_scans=3,
            required_physical_branch_exits=required), Clock())
        explorer._entry_gate.released = True
        explorer._activation_session_started = True
        explorer.control_active = True
        explorer._startup_complete = True
        explorer._home = (0., 0.)
        explorer._first_branch_committed = True
        explorer._ever_departed = True
        explorer._phase = 'waiting'
        explorer._time = 10.
        explorer._last_sensor_stamp = 100.
        explorer._input_diagnostics = dict(
            finite_forward_beams=20,
            physical_terminal_wall_observed=True,
            physical_terminal_wall_hit_ratio=1.)
        explorer._actual_trail = [
            (0., 0.), (.5, 0.), (1., 0.), (1.2, 0.)]
        return explorer

    @staticmethod
    def completed(explorer, branch_id='left_end', terminal=(1.2, 0.)):
        explorer._last_completed_branch = dict(
            id=branch_id,
            reason='selected_frontier_observation_resolved',
            completed_s=explorer._time,
            pose_xy=list(terminal), trail_index=len(explorer._actual_trail)-1,
            approach_xy=[.5, 0.], approach_trail_index=1,
            heading_rad=0., target_xy=list(terminal))

    def confirm(self, explorer, pose):
        reason = 'continuous_recovery_targets_exhausted'
        explorer._seed_branch_exit_terminal_proof(pose, reason)
        wait = explorer._wait(reason)
        ready = False
        started = explorer._time
        source = explorer._last_sensor_stamp
        for now, stamp in ((started+1., source+1.),
                           (started+3.1, source+2.)):
            explorer._time = now
            explorer._last_sensor_stamp = stamp
            ready = explorer._branch_exit_terminal_ready(pose, wait)
        self.assertTrue(ready)
        return reason

    def finish_locked_turn(self, explorer, pose, value=None):
        value = snapshot() if value is None else value
        mask = value.classification == 0
        state = explorer._turn_staging
        target = state['target_yaw']
        return explorer._continue_turn_staging(
            Pose2D(pose.x, pose.y, target-math.copysign(.01, target or 1.)),
            value, mask)

    def finish_branch_exit_return(self, explorer, value=None):
        value = snapshot() if value is None else value
        mask = value.classification == 0
        result = None
        for _ in range(100):
            state = explorer._branch_exit_return
            if state is None:
                return result
            index = max(0, int(state['cursor'])-1)
            point = state['path_xy'][index]
            result = explorer._branch_exit_return_decision(
                Pose2D(point[0], point[1], math.pi), value, mask)
        self.fail('branch exit return did not reach its frozen approach')

    def test_two_branch_mode_confirms_exit_without_single_branch_return(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer)
        explorer._add_branch('route_24', (1.4, -.2), 'observed_unvisited_route')
        explorer._selected_id = 'route_24'

        reason = self.confirm(explorer, pose)
        explorer._latch_branch_exit_turn(pose, reason)

        self.assertFalse(explorer._single_branch_return_latched)
        self.assertFalse(explorer._auto_return)
        self.assertTrue(explorer._branch_exit_turn_latched)
        self.assertEqual(explorer._turn_staging['policy'],
                         BRANCH_EXIT_DIRECT_TURN_POLICY)
        self.assertEqual(explorer._turn_staging['reason'],
                         BRANCH_EXIT_DIRECT_TURN_REASON)
        self.assertAlmostEqual(abs(explorer._turn_staging['target_yaw']), math.pi)
        noise = next(item for item in explorer._ledger if item['id'] == 'route_24')
        self.assertEqual(noise['status'], 'deferred')

    def test_open_or_low_information_scans_cannot_confirm_a_physical_terminal(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer)
        reason = 'continuous_recovery_targets_exhausted'
        wait = explorer._wait(reason)

        explorer._input_diagnostics = dict(
            finite_forward_beams=40,
            physical_terminal_wall_observed=False,
            physical_terminal_wall_hit_ratio=.25)
        explorer._seed_branch_exit_terminal_proof(pose, reason)
        self.assertIsNone(explorer._branch_exit_terminal_proof)
        explorer._time += 4.
        explorer._last_sensor_stamp += 1.
        self.assertFalse(explorer._branch_exit_terminal_ready(pose, wait))

        explorer._input_diagnostics = dict(
            finite_forward_beams=20,
            physical_terminal_wall_observed=True,
            physical_terminal_wall_hit_ratio=.9)
        explorer._seed_branch_exit_terminal_proof(pose, reason)
        self.assertIsNotNone(explorer._branch_exit_terminal_proof)
        explorer._time += 1.
        explorer._last_sensor_stamp += 1.
        explorer._input_diagnostics = dict(
            finite_forward_beams=40,
            physical_terminal_wall_observed=False,
            physical_terminal_wall_hit_ratio=.3)
        self.assertFalse(explorer._branch_exit_terminal_ready(pose, wait))
        self.assertIsNone(explorer._branch_exit_terminal_proof)

    def test_selected_completion_does_not_own_branch_exit_transaction(self):
        explorer = self.make()
        explorer.last_pose_xy_yaw = (1.2, 0., 0.)
        explorer._selected_id = 'right_task'
        explorer._branch_commitment = dict(
            id='right_task', target_xy=[1.2, 0.], approach_xy=[.5, 0.],
            heading_rad=0., blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)
        item = dict(id='right_task', kind='observed_frontier',
                    target_xy=(1.2, 0.), status='visited', attempts=0)

        explorer._release_completed_selection(item, 'selected_task_arrived')

        self.assertIsNone(explorer._selected_id)
        self.assertIsNone(explorer._branch_commitment)
        self.assertIsNone(explorer._branch_exit_pending)
        self.assertTrue(
            explorer._last_completed_branch['physical_exit_requires_wall_proof'])
        self.assertEqual(
            explorer._last_completed_branch['approach_trail_index'], 1)

    def test_all_observation_completion_reasons_require_later_wall_proof(self):
        for reason in ('selected_task_arrived',
                       'selected_frontier_observation_resolved',
                       'selected_obsolete_goal_traversed'):
            with self.subTest(reason=reason):
                explorer = self.make()
                explorer.last_pose_xy_yaw = (1.2, 0., 0.)
                explorer._selected_id = 'local_observation'
                explorer._branch_commitment = dict(
                    id='local_observation', target_xy=[1.2, 0.],
                    approach_xy=[.5, 0.], approach_trail_index=1,
                    heading_rad=0., blocked_since_s=None, blocked_scans=0,
                    last_blocked_scan_s=None)
                item = dict(id='local_observation', kind='observed_frontier',
                            target_xy=(1.2, 0.), status='visited', attempts=0)

                explorer._release_completed_selection(item, reason)

                self.assertIsNone(explorer._branch_exit_pending)
                self.assertIsNone(explorer._branch_exit_terminal_proof)
                self.assertTrue(explorer._last_completed_branch[
                    'physical_exit_requires_wall_proof'])

    def test_real_wall_can_create_terminal_context_without_recent_task(self):
        explorer = self.make(required=1)
        explorer._last_completed_branch = None
        explorer._branch_commitment = None
        pose = Pose2D(1.2, 0., 0.)

        explorer._seed_branch_exit_terminal_proof(
            pose, 'continuous_no_observed_forward_route')

        proof = explorer._branch_exit_terminal_proof
        self.assertIsNotNone(proof)
        self.assertEqual(proof['record']['approach_trail_index'], 0)
        self.assertEqual(proof['record']['approach_xy'], [0., 0.])

    def test_unfinished_physical_branch_defers_rear_ledger_task(self):
        explorer = self.make(required=1)
        explorer._phase = None
        explorer._ledger = []
        explorer._add_branch('other_branch_behind', (0., 0.),
                             'observed_unvisited_route')
        pose = Pose2D(1.2, 0., 0.)
        value = snapshot()

        decision = explorer._choose_pending(
            pose, value, value.classification == 0, forward_only=True)

        self.assertIsNone(decision)
        self.assertIsNone(explorer._selected_id)
        task = explorer._ledger[0]
        self.assertEqual(task['status'], 'pending')
        self.assertIn(task['id'], [item['id'] for item in
            explorer._tracking_diagnostics[
                'physical_branch_rear_tasks_deferred']])

    def test_unfinished_physical_branch_accepts_forward_or_side_continuation(self):
        for target in ((2., 0.), (1.2, .8)):
            with self.subTest(target=target):
                explorer = self.make(required=1)
                explorer._phase = None
                explorer._ledger = []
                explorer._add_branch('deeper_route', target,
                                     'observed_frontier')
                pose = Pose2D(1.2, 0., 0.)
                value = snapshot()

                decision = explorer._choose_pending(
                    pose, value, value.classification == 0,
                    forward_only=True)

                self.assertIsNotNone(decision)
                self.assertFalse(decision.should_stop)
                self.assertEqual(explorer._selected_id, 'deeper_route')

    def test_wall_with_only_rear_task_reaches_terminal_proof_path(self):
        explorer = self.make(required=1)
        explorer._ledger = []
        explorer._add_branch('other_branch_behind', (0., 0.),
                             'observed_unvisited_route')
        pose = Pose2D(1.2, 0., 0.)
        value = snapshot()
        mask = value.classification == 0

        with patch.object(explorer, '_select_forward_recovery',
                          return_value=None):
            recovery = explorer._recover(pose, value, mask)

        self.assertTrue(recovery.should_stop)
        self.assertEqual(recovery.reason,
                         'continuous_no_observed_forward_route')
        self.assertIsNone(explorer._selected_id)
        self.assertFalse(explorer._branch_exit_terminal_ready(pose, recovery))
        self.assertIsNotNone(explorer._branch_exit_terminal_proof)
        self.assertEqual(explorer._ledger[0]['status'], 'pending')

    def test_far_disappearing_frontier_is_not_a_physical_exit_candidate(self):
        """Field regression: the false terminal task was still 1.64 m away."""
        explorer = self.make()
        explorer.last_pose_xy_yaw = (1.2, 0., 0.)
        explorer._selected_id = 'distant_frontier'
        explorer._branch_commitment = dict(
            id='distant_frontier', target_xy=[2.84, 0.],
            approach_xy=[.5, 0.], approach_trail_index=1,
            heading_rad=0., blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)
        item = dict(id='distant_frontier', kind='observed_frontier',
                    target_xy=(2.84, 0.), status='visited', attempts=0)

        explorer._release_completed_selection(
            item, 'selected_frontier_observation_resolved')

        self.assertFalse(
            explorer._last_completed_branch['physical_exit_candidate'])
        self.assertAlmostEqual(
            explorer._last_completed_branch['target_distance_m'], 1.64)
        self.assertIsNone(explorer._branch_exit_pending)
        self.assertIsNone(explorer._recent_completed_branch_exit(
            Pose2D(1.2, 0., 0.)))

    def test_same_task_replan_preserves_physical_approach_and_trail_index(self):
        """A moving frontier must not move the branch entrance behind the dog."""
        explorer = self.make()
        explorer._actual_trail = [(0., 0.), (.3, 0.)]
        item = dict(id='moving_frontier', kind='observed_frontier',
                    target_xy=(1.2, 0.), status='pending', attempts=0)
        first_pose = Pose2D(.3, 0., 0.)
        explorer._accept_branch_route(
            item, first_pose,
            explorer._motion(first_pose, 'first_route', (.6, 0.)))
        first = dict(explorer._branch_commitment)

        explorer._actual_trail.extend(((.6, 0.), (.9, 0.)))
        item['target_xy'] = (1.5, 0.)
        second_pose = Pose2D(.9, 0., 0.)
        explorer._accept_branch_route(
            item, second_pose,
            explorer._motion(second_pose, 'updated_route', (1.2, 0.)))

        commitment = explorer._branch_commitment
        self.assertEqual(commitment['approach_xy'], first['approach_xy'])
        self.assertEqual(commitment['approach_trail_index'],
                         first['approach_trail_index'])
        self.assertEqual(commitment['heading_rad'], first['heading_rad'])
        self.assertEqual(commitment['target_xy'], [1.5, 0.])

    def test_forward_successor_inherits_same_physical_branch_approach(self):
        explorer = self.make()
        explorer._actual_trail = [(0., 0.), (.3, 0.)]
        first_item = dict(id='near_frontier', kind='observed_frontier',
                          target_xy=(.9, 0.), status='pending', attempts=0)
        first_pose = Pose2D(.3, 0., 0.)
        explorer._accept_branch_route(
            first_item, first_pose,
            explorer._motion(first_pose, 'first_route', (.6, 0.)))
        first = dict(explorer._branch_commitment)

        explorer._actual_trail.extend(((.6, 0.), (.9, 0.)))
        successor = dict(id='deeper_frontier', kind='observed_frontier',
                         target_xy=(1.5, .2), status='pending', attempts=0)
        pose = Pose2D(.9, 0., 0.)
        explorer._accept_branch_route(
            successor, pose,
            explorer._motion(pose, 'successor_route', (1.1, .1)),
            'observed_forward_successor')

        commitment = explorer._branch_commitment
        self.assertEqual(commitment['id'], 'deeper_frontier')
        self.assertEqual(commitment['target_xy'], [1.5, .2])
        self.assertEqual(commitment['approach_xy'], first['approach_xy'])
        self.assertEqual(commitment['approach_trail_index'],
                         first['approach_trail_index'])
        self.assertEqual(commitment['heading_rad'], first['heading_rad'])

    def test_explicit_approach_index_beats_later_duplicate_coordinate(self):
        explorer = self.make()
        explorer._actual_trail = [
            (0., 0.), (.5, 0.), (1., 0.), (.5, 0.), (1.2, 0.)]
        explorer.last_pose_xy_yaw = (1.2, 0., 0.)
        explorer._selected_id = 'looping_branch'
        explorer._branch_commitment = dict(
            id='looping_branch', target_xy=[1.2, 0.],
            approach_xy=[.5, 0.], approach_trail_index=1,
            heading_rad=0., blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)
        item = dict(id='looping_branch', kind='observed_frontier',
                    target_xy=(1.2, 0.), status='visited', attempts=0)

        explorer._release_completed_selection(item, 'selected_task_arrived')

        self.assertEqual(
            explorer._last_completed_branch['approach_trail_index'], 1)

    def test_selected_task_arrival_can_be_confirmed_as_physical_terminal(self):
        """Match the completion reason observed in the 2026-11-11 field logs."""
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer)
        explorer._last_completed_branch['reason'] = 'selected_task_arrived'

        reason = self.confirm(explorer, pose)
        explorer._latch_branch_exit_turn(pose, reason)

        self.assertEqual(explorer._turn_staging['policy'],
                         BRANCH_EXIT_DIRECT_TURN_POLICY)
        self.assertEqual(explorer._turn_staging['branch_exit_record']['id'],
                         'left_end')

    def test_confirmed_terminal_replaces_old_task_completion_position(self):
        explorer = self.make()
        self.completed(explorer, 'long_branch', (1.2, 0.))
        explorer._branch_exit_pending = dict(explorer._last_completed_branch)
        explorer._actual_trail.extend(((1.6, 0.), (2.0, 0.), (2.2, 0.)))
        terminal_pose = Pose2D(2.2, 0., 0.)

        explorer._latch_branch_exit_turn(
            terminal_pose, self.confirm(explorer, terminal_pose))
        record = explorer._turn_staging['branch_exit_record']

        self.assertEqual(record['task_completion_xy'], [1.2, 0.])
        self.assertEqual(record['pose_xy'], [2.2, 0.])
        self.assertEqual(record['trail_index'], len(explorer._actual_trail)-1)

    def test_eligibility_without_proof_still_checks_new_route(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer)
        value = snapshot()
        mask = value.classification != value.classification
        start = value.world_to_cell((pose.x, pose.y))
        mask[start] = True
        with patch.object(explorer, '_try_recovery_alternative',
                          return_value=None) as alternate, \
                patch.object(explorer, '_select_forward_recovery', return_value=None):
            recovery = explorer._recover(pose, value, mask)
        self.assertTrue(recovery.should_stop)
        self.assertEqual(alternate.call_count, 1)
        self.assertEqual(recovery.reason, 'continuous_no_observed_forward_route')

    def test_started_terminal_proof_prevents_new_route_from_stealing_owner(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer)
        explorer._seed_branch_exit_terminal_proof(
            pose, 'continuous_no_observed_forward_route')
        self.assertIsNotNone(explorer._branch_exit_terminal_proof)
        value = snapshot()
        mask = value.classification != value.classification
        start = value.world_to_cell((pose.x, pose.y))
        mask[start] = True
        with patch.object(explorer, '_try_recovery_alternative') as alternate, \
                patch.object(explorer, '_select_forward_recovery', return_value=None):
            recovery = explorer._recover(pose, value, mask)
        self.assertTrue(recovery.should_stop)
        alternate.assert_not_called()
        self.assertEqual(recovery.reason, 'continuous_no_observed_forward_route')

    def test_sidewall_returns_do_not_count_as_a_front_wall(self):
        explorer = self.make()
        value = snapshot()
        angles = np.linspace(-math.pi, math.pi, 361)
        ranges = np.full(angles.shape, math.inf)
        side = ((np.abs(angles) >= math.radians(31.))
                & (np.abs(angles) <= math.radians(60.)))
        ranges[side] = .7
        scan = LaserScan2D(ranges, angles, 8., 101.)

        explorer._observe_inputs(
            Pose2D(1.2, 0., 0.), scan, value,
            value.classification == 0, explorer.base.output)

        self.assertGreaterEqual(
            explorer._input_diagnostics['finite_forward_beams'], 20)
        self.assertFalse(
            explorer._input_diagnostics['physical_terminal_wall_observed'])
        self.assertFalse(explorer._branch_exit_wall_observation_ready())

    def test_complete_short_return_front_wall_is_geometric_terminal_evidence(self):
        explorer = self.make()
        value = snapshot()
        angles = np.linspace(-math.pi, math.pi, 361)
        ranges = np.full(angles.shape, math.inf)
        front = np.abs(angles) <= math.radians(30.)
        ranges[front] = .8
        scan = LaserScan2D(ranges, angles, 8., 101.)

        explorer._observe_inputs(
            Pose2D(1.2, 0., 0.), scan, value,
            value.classification == 0, explorer.base.output)

        self.assertTrue(
            explorer._input_diagnostics['physical_terminal_wall_observed'])
        self.assertGreaterEqual(
            explorer._input_diagnostics['physical_terminal_wall_hit_ratio'], .8)
        self.assertTrue(explorer._branch_exit_wall_observation_ready())

    def test_locked_turn_direction_cannot_flip_and_first_exit_keeps_exploring(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer)
        explorer._latch_branch_exit_turn(pose, self.confirm(explorer, pose))
        state = dict(explorer._turn_staging)
        value = snapshot()
        blocked = value.classification != value.classification

        first = explorer._continue_turn_staging(
            Pose2D(1.35, .1, math.radians(70.)), value, blocked)
        second = explorer._continue_turn_staging(
            Pose2D(1.28, -.08, math.radians(120.)), value, blocked)
        self.assertEqual(first.turn_direction, state['direction'])
        self.assertEqual(second.turn_direction, state['direction'])
        self.assertAlmostEqual(first.target_yaw_rad, state['target_yaw'])
        self.assertAlmostEqual(second.target_yaw_rad, state['target_yaw'])

        turn_done = self.finish_locked_turn(explorer, pose, value)
        self.assertEqual(turn_done.reason, BRANCH_EXIT_TRAIL_RETURN_REASON)
        self.assertIsNotNone(explorer._branch_exit_return)
        self.assertEqual(len(explorer._completed_branch_exits), 0)
        done = self.finish_branch_exit_return(explorer, value)
        self.assertEqual(done.reason, 'continuous_branch_exit_handoff')
        self.assertFalse(explorer._branch_exit_turn_latched)
        self.assertFalse(explorer._failsafe_return_latched)
        self.assertEqual(len(explorer._completed_branch_exits), 1)

    def test_second_distinct_exit_latches_executed_trail_home(self):
        explorer = self.make()
        first_pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer, 'right_end', (1.2, 0.))
        explorer._latch_branch_exit_turn(
            first_pose, self.confirm(explorer, first_pose))
        self.assertEqual(self.finish_locked_turn(explorer, first_pose).reason,
                         BRANCH_EXIT_TRAIL_RETURN_REASON)
        self.assertEqual(self.finish_branch_exit_return(explorer).reason,
                         'continuous_branch_exit_handoff')

        explorer._time = 20.
        explorer._last_sensor_stamp = 200.
        explorer._phase = 'waiting'
        explorer._actual_trail.extend(((1.5, 0.), (2., 0.)))
        second_pose = Pose2D(2., 0., 0.)
        self.completed(explorer, 'left_end', (2., 0.))
        explorer._latch_branch_exit_turn(
            second_pose, self.confirm(explorer, second_pose))
        self.assertEqual(self.finish_locked_turn(explorer, second_pose).reason,
                         BRANCH_EXIT_TRAIL_RETURN_REASON)
        decision = self.finish_branch_exit_return(explorer)

        self.assertEqual(len(explorer._completed_branch_exits), 2)
        self.assertTrue(explorer._failsafe_return_latched)
        self.assertTrue(explorer._explicit_return)
        self.assertIsNotNone(explorer._failsafe_home_path)
        self.assertIsNotNone(decision)
        self.assertEqual(decision.reason, FAILSAFE_TRAIL_RETURN_REASON)

    def test_first_completed_exit_returns_home_and_reports_completion(self):
        """One physical branch must own return-home through the final stop."""
        explorer = self.make(required=1)
        terminal_pose = Pose2D(1.2, 0., 0.)
        self.completed(explorer, 'either_branch', (1.2, 0.))
        explorer._latch_branch_exit_turn(
            terminal_pose, self.confirm(explorer, terminal_pose))

        self.assertEqual(self.finish_locked_turn(explorer, terminal_pose).reason,
                         BRANCH_EXIT_TRAIL_RETURN_REASON)
        return_home = self.finish_branch_exit_return(explorer)

        self.assertEqual(len(explorer._completed_branch_exits), 1)
        self.assertTrue(explorer._failsafe_return_latched)
        self.assertTrue(explorer._explicit_return)
        self.assertEqual(explorer._failsafe_return_trigger['reason'],
                         'required_physical_branches_completed')
        self.assertFalse(explorer._auto_return)
        self.assertIsNone(explorer._selected_id)
        self.assertIsNone(explorer._branch_commitment)
        self.assertIn(return_home.reason, (
            FAILSAFE_TRAIL_ALIGN_REASON, FAILSAFE_TRAIL_RETURN_REASON))

        explorer._add_branch(
            'late_frontier', (.8, .4), 'observed_unvisited_route')
        with patch.object(explorer, '_choose_pending') as choose:
            returning = explorer.update(Pose2D(.4, 0., math.pi), frame(103.))
        choose.assert_not_called()
        self.assertIn(returning.reason, (
            FAILSAFE_TRAIL_ALIGN_REASON, FAILSAFE_TRAIL_RETURN_REASON))
        self.assertEqual(next(item for item in explorer._ledger
                              if item['id'] == 'late_frontier')['status'],
                         'pending')

        at_home = explorer.update(Pose2D(.1, 0., math.pi), frame(104.))

        self.assertTrue(at_home.should_stop)
        self.assertEqual(at_home.state.value, 'complete')
        self.assertEqual(at_home.reason, 'continuous_failsafe_home_reached')
        self.assertEqual(explorer._mission_result,
                         'failsafe_return_home_reached')
        self.assertEqual(explorer.base.mission_phase, 'home_reached')

    def test_turn_drift_near_stale_approach_requires_real_exit_translation(self):
        """Field regression: 0.225 m to a stale approach is not a handoff."""
        explorer = self.make(required=1)
        explorer._actual_trail = [(.1*index, 0.) for index in range(13)]
        stale = dict(
            id='right_terminal', reason='selected_task_arrived',
            completed_s=explorer._time, pose_xy=[1.18, 0.], trail_index=12,
            approach_xy=[1.18, 0.], approach_trail_index=12,
            heading_rad=0., target_xy=[1.2, 0.])
        terminal = explorer._terminalize_branch_exit_record(
            stale, Pose2D(1.2, 0., 0.))
        terminal_index = terminal['trail_index']

        # The real gait translated about 0.335 m while completing its 180 turn.
        # These points must never become the branch-exit route itself.
        explorer._actual_trail.extend(
            ((1.18, .08), (1.08, .12), (.95, .06), (.865, 0.)))
        post_turn = Pose2D(.865, 0., math.pi)
        value = snapshot()
        mask = value.classification == 0

        decision = explorer._start_branch_exit_return(
            terminal, post_turn, value, mask)

        self.assertEqual(decision.reason, BRANCH_EXIT_TRAIL_RETURN_REASON)
        self.assertIsNotNone(explorer._branch_exit_return)
        state = explorer._branch_exit_return
        self.assertEqual(state['terminal_trail_index'], terminal_index)
        self.assertNotIn((.865, 0.), state['path_xy'])
        self.assertEqual(len(explorer._completed_branch_exits), 0)
        self.assertFalse(explorer._failsafe_return_latched)
        forward = ((decision.waypoint_xy[0]-post_turn.x)*math.cos(post_turn.yaw)
                   +(decision.waypoint_xy[1]-post_turn.y)*math.sin(post_turn.yaw))
        self.assertGreater(forward, 0.)

        goal = state['goal_xy']
        return_home = explorer._branch_exit_return_decision(
            Pose2D(goal[0], goal[1], math.pi), value, mask)

        self.assertEqual(len(explorer._completed_branch_exits), 1)
        self.assertTrue(explorer._failsafe_return_latched)
        self.assertEqual(return_home.reason, FAILSAFE_TRAIL_RETURN_REASON)

    def test_large_turn_translation_rejoins_over_separate_executed_trace(self):
        """Field regression: a 0.47 m gait drift must not deadlock return."""
        explorer = self.make(required=1)
        terminal = dict(
            id='right_terminal', reason='selected_task_arrived',
            completed_s=explorer._time, pose_xy=[1.2, 0.], trail_index=3,
            approach_xy=[.5, 0.], approach_trail_index=1,
            heading_rad=0., target_xy=[1.2, 0.])
        turn_trace = ((1.24, -.10), (1.34, -.28), (1.50, -.45))
        explorer._actual_trail.extend(turn_trace)
        value = snapshot()
        mask = value.classification == 0

        post_turn = Pose2D(1.50, -.45, -2.4)
        decision = explorer._start_branch_exit_return(
            terminal, post_turn, value, mask)

        state = explorer._branch_exit_return
        self.assertEqual(decision.reason,
                         BRANCH_EXIT_TURN_TRACE_RETURN_REASON)
        self.assertTrue(state['turn_trace_active'])
        self.assertEqual(state['path_xy'][-1], (1.2, 0.))
        for point in turn_trace:
            self.assertNotIn(point, state['path_xy'])
        explorer._footprint_context = (post_turn, value, mask)
        admitted = explorer._finish(decision)
        self.assertFalse(admitted.should_stop)
        self.assertEqual(admitted.reason,
                         BRANCH_EXIT_TURN_TRACE_RETURN_REASON)

        for point in reversed(((1.2, 0.),) + turn_trace[:-1]):
            decision = explorer._branch_exit_return_decision(
                Pose2D(point[0], point[1], -2.4), value, mask)

        self.assertFalse(state['turn_trace_active'])
        self.assertEqual(decision.reason, BRANCH_EXIT_TRAIL_RETURN_REASON)
        self.assertIsNotNone(decision.waypoint_xy)

    def test_turn_trace_rejoin_does_not_cross_a_new_occupied_cell(self):
        explorer = self.make(required=1)
        explorer.continuous_config = replace(
            explorer.continuous_config, oriented_footprint_enabled=True)
        terminal = dict(
            id='right_terminal', reason='selected_task_arrived',
            completed_s=explorer._time, pose_xy=[1.2, 0.], trail_index=3,
            approach_xy=[.5, 0.], approach_trail_index=1,
            heading_rad=0., target_xy=[1.2, 0.])
        explorer._actual_trail.extend(
            ((1.24, -.10), (1.34, -.28), (1.50, -.45)))
        value = snapshot()
        post_turn = Pose2D(1.50, -.45, -2.4)
        decision = explorer._start_branch_exit_return(
            terminal, post_turn, value, value.classification == 0)
        occupied = value.classification.copy()
        occupied[value.world_to_cell(decision.waypoint_xy)] = 1
        blocked = replace(value, classification=occupied)
        explorer._footprint_context = (
            post_turn, blocked, blocked.classification == 0)

        result = explorer._finish(decision)

        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_rectangle_sweep_blocked')

    def test_large_turn_offset_without_recorded_trace_stays_off_path(self):
        explorer = self.make(required=1)
        terminal = dict(
            id='right_terminal', reason='selected_task_arrived',
            completed_s=explorer._time, pose_xy=[1.2, 0.], trail_index=3,
            approach_xy=[.5, 0.], approach_trail_index=1,
            heading_rad=0., target_xy=[1.2, 0.])
        value = snapshot()

        decision = explorer._start_branch_exit_return(
            terminal, Pose2D(1.50, -.45, -2.4), value,
            value.classification == 0)

        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason,
                         'continuous_branch_exit_trail_off_path')
        self.assertFalse(explorer._branch_exit_return['turn_trace_active'])

    def test_same_terminal_is_spatially_deduplicated(self):
        explorer = self.make()
        record = dict(id='old', reason='turnaround_fixed_180',
                      pose_xy=[1.2, 0.])
        self.assertFalse(explorer._record_completed_branch_exit(
            record, Pose2D(1.2, 0., math.pi)))
        self.assertFalse(explorer._record_completed_branch_exit(
            dict(record, id='new', pose_xy=[1.35, .1]),
            Pose2D(1.35, .1, math.pi)))
        self.assertEqual(len(explorer._completed_branch_exits), 1)

    def test_first_handoff_without_current_frontier_does_not_return_home(self):
        explorer = self.make()
        explorer._completed_branch_exits = [dict(
            branch_id='right_end', terminal_xy=[1.2, 0.],
            completed_s=10., source_reason='selected_task_arrived')]
        explorer._phase = None
        explorer._last_completed_branch = None
        explorer._branch_exit_pending = None
        explorer._branch_exit_return = None

        result = explorer.update(Pose2D(.5, 0., math.pi), frame(101.))

        self.assertFalse(explorer._auto_return)
        self.assertFalse(explorer._explicit_return)
        self.assertFalse(explorer._failsafe_return_latched)
        self.assertNotIn(result.reason, (
            'continuous_returning_home', 'continuous_failsafe_trail_return'))

    def test_descending_trail_mask_contains_curved_intermediate_segment(self):
        explorer = self.make()
        value = snapshot()
        hidden = replace(value, observed=np.zeros_like(value.observed, dtype=bool))
        path = ((0., 0.), (.5, 0.), (.5, .5))
        state = dict(path_xy=path, cursor=2)

        allowed = explorer._executed_trail_mask(
            state, hidden, Pose2D(.5, .5, -math.pi/2), 0, (0., 0.))

        corner = hidden.world_to_cell((.5, 0.))
        self.assertTrue(allowed[corner])

    def test_cursor_zero_still_requires_actual_handoff_tolerance(self):
        explorer = self.make()
        value = snapshot()
        mask = value.classification == 0
        explorer._branch_exit_return = dict(
            policy='branch-exit-executed-trail-v1',
            path_xy=((0., 0.), (1., 0.)), cursor=0, target_index=None,
            goal_xy=(0., 0.), record=dict(id='right_end', pose_xy=[1.2, 0.]),
            progress_active=False, progress_xy=(.35, 0.), progress_yaw=math.pi,
            progress_cursor=0, progress_s=explorer._time)

        result = explorer._branch_exit_return_decision(
            Pose2D(.35, 0., math.pi), value, mask)

        self.assertEqual(result.reason, BRANCH_EXIT_TRAIL_RETURN_REASON)
        self.assertIsNotNone(explorer._branch_exit_return)

    def test_next_pending_recovery_segment_uses_current_yaw(self):
        explorer = self.make()
        explorer._branch_exit_pending = dict(
            id='curved_branch', reason='selected_task_arrived',
            completed_s=10., pose_xy=[.5, 0.], approach_xy=[0., 0.],
            approach_trail_index=0, heading_rad=0., target_xy=[.5, 0.])
        explorer._phase = 'forward'
        explorer._phase_origin = (0., 0., 0.)
        explorer._recovery_target = (.5, 0.)
        current_yaw = 1.2

        result = explorer.update(Pose2D(.5, 0., current_yaw), frame(101.))

        self.assertEqual(result.reason, 'continuous_branch_exit_advancing')
        self.assertEqual(explorer._phase, 'waiting')
        self.assertAlmostEqual(explorer._phase_origin[2], current_yaw)

    def test_turn_block_keeps_committed_branch_recovery_owner(self):
        explorer = self.make(required=0)
        explorer._last_completed_branch = None
        pose = Pose2D(1.2, 0., .4)
        explorer._branch_commitment = dict(
            id='left_branch', target_xy=[1.2, 1.], approach_xy=[1., 0.],
            heading_rad=math.pi/2, blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)
        value = snapshot()
        mask = value.classification == 0
        blocked = explorer._wait('continuous_turn_footprint_blocked')
        explorer._start_recovery(pose, value, mask, True, blocked)
        self.assertAlmostEqual(explorer._phase_origin[2], math.pi/2)
        committed_route = explorer._motion(
            pose, 'continuous_observed_side_recovery', (1.2, .2))
        with patch.object(explorer, '_select_forward_recovery',
                          return_value=None) as select, \
                patch.object(explorer, '_try_recovery_alternative',
                             return_value=committed_route) as alternate:
            result = explorer._recover(pose, value, mask)
        self.assertIs(result, committed_route)
        alternate.assert_called_once_with(pose, value, mask)
        select.assert_not_called()

    def test_field_profile_returns_after_one_physical_branch_exit(self):
        root = Path(__file__).resolve().parents[1]
        for profile in (
                root / 'src/navi_intent_ros/config/continuous_explore.yaml',
                root.parent / 'profiles/continuous_explore.yaml'):
            text = profile.read_text(encoding='utf-8')
            self.assertEqual(re.findall(
                r'^\s*continuous_required_physical_branch_exits:\s*(\d+)\s*$',
                text, flags=re.MULTILINE), ['1'], str(profile))


if __name__ == '__main__':
    unittest.main()
