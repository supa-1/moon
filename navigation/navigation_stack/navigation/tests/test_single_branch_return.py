"""Dedicated one-physical-branch mission and home-return contracts."""
import math
from pathlib import Path
import re
import unittest

from test_continuous_mission import Base, Clock, Pose2D, snapshot
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer,
    SINGLE_BRANCH_DIRECT_TURN_POLICY, SINGLE_BRANCH_DIRECT_TURN_REASON)


class SingleBranchReturnTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        explorer = ContinuousExplorer(Base(), ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            single_branch_return_enabled=True,
            single_branch_terminal_confirm_s=3.,
            single_branch_terminal_min_scans=3), clock)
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
        explorer._input_diagnostics = dict(finite_forward_beams=20)
        return explorer

    def test_terminal_proof_requires_executed_recovery_and_real_departure(self):
        explorer = self.make()
        pose = Pose2D(.4, 0., 0.)
        explorer._seed_single_branch_terminal_proof(
            pose, 'continuous_recovery_targets_exhausted', 'route_7')
        self.assertIsNone(explorer._single_branch_terminal_proof)

        pose = Pose2D(1.2, 0., 0.)
        explorer._first_branch_committed = False
        explorer._seed_single_branch_terminal_proof(
            pose, 'continuous_recovery_targets_exhausted', 'route_7')
        self.assertIsNone(explorer._single_branch_terminal_proof)

        explorer._first_branch_committed = True
        explorer._entry_gate.distance_m = .5
        explorer._entry_gate.origin = (0., 0.)
        explorer._entry_gate.yaw = 0.
        explorer._entry_gate.released = False
        explorer._seed_single_branch_terminal_proof(
            pose, 'continuous_recovery_targets_exhausted', 'route_7')
        self.assertIsNone(explorer._single_branch_terminal_proof)

    def test_three_seconds_and_distinct_scans_are_both_required(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        reason = 'continuous_recovery_targets_exhausted'
        explorer._seed_single_branch_terminal_proof(pose, reason, 'route_7')
        wait = explorer._wait(reason)

        explorer._time = 14.
        self.assertFalse(explorer._single_branch_terminal_ready(pose, wait))
        self.assertEqual(explorer._single_branch_terminal_proof['distinct_scans'], 1)

        for now, stamp in ((14.1, 101.), (14.2, 102.)):
            explorer._time = now
            explorer._last_sensor_stamp = stamp
            ready = explorer._single_branch_terminal_ready(pose, wait)
        self.assertTrue(ready)
        self.assertEqual(explorer._single_branch_terminal_proof['distinct_scans'], 3)

    def test_terminal_confirmation_survives_control_watchdog_pause(self):
        explorer = self.make()
        explorer.control_active = False
        pose = Pose2D(1.2, 0., 0.)
        reason = 'continuous_no_observed_forward_route'
        explorer._seed_single_branch_terminal_proof(pose, reason, 'route_7')
        self.assertIsNotNone(explorer._single_branch_terminal_proof)
        wait = explorer._wait(reason)
        for now, stamp in ((11., 101.), (13.1, 102.)):
            explorer._time = now
            explorer._last_sensor_stamp = stamp
            ready = explorer._single_branch_terminal_ready(pose, wait)
        self.assertTrue(ready)

        never_activated = self.make()
        never_activated._activation_session_started = False
        never_activated._seed_single_branch_terminal_proof(
            pose, reason, 'route_7')
        self.assertIsNone(never_activated._single_branch_terminal_proof)

    def test_no_forward_recovery_target_starts_proof_before_other_branch(self):
        explorer = self.make()
        pose = Pose2D(1.2, .05, 0.)
        explorer._add_branch('entered_branch', (2.5, .05),
                             'observed_unvisited_route')
        explorer._add_branch('other_branch', (-.5, .05),
                             'observed_unvisited_route')
        explorer._selected_id = 'entered_branch'
        explorer._branch_commitment = dict(
            id='entered_branch', target_xy=[2.5, .05],
            approach_xy=[.8, .05], heading_rad=0.,
            blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)

        value = snapshot()
        mask = value.classification != value.classification
        start = value.world_to_cell((pose.x, pose.y))
        mask[start] = True
        recovery = explorer._recover(pose, value, mask)
        self.assertTrue(recovery.should_stop)
        self.assertEqual(recovery.reason, 'continuous_no_observed_forward_route')
        self.assertEqual(explorer._recovery_alternative_attempts, 0)
        self.assertFalse(explorer._single_branch_terminal_ready(pose, recovery))
        self.assertEqual(
            explorer._single_branch_terminal_proof['branch_id'], 'entered_branch')
        self.assertEqual(explorer._selected_id, 'entered_branch')

    def test_executable_recovery_clears_unconfirmed_terminal(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        explorer._seed_single_branch_terminal_proof(
            pose, 'continuous_recovery_targets_exhausted', 'route_7')
        explorer._phase = 'forward'
        motion = explorer._motion(pose, 'continuous_forward_recovery', (1.4, 0.))
        self.assertFalse(explorer._single_branch_terminal_ready(pose, motion))
        self.assertIsNone(explorer._single_branch_terminal_proof)

    def test_latched_return_ignores_pending_other_branch_and_completes_at_home(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        reason = 'continuous_recovery_targets_exhausted'
        explorer._seed_single_branch_terminal_proof(pose, reason, 'right_branch')
        explorer._time = 13.1
        explorer._last_sensor_stamp = 101.
        explorer._single_branch_terminal_ready(pose, explorer._wait(reason))
        explorer._last_sensor_stamp = 102.
        self.assertTrue(explorer._single_branch_terminal_ready(pose, explorer._wait(reason)))
        explorer._latch_single_branch_return(pose, reason)

        explorer._ledger = [dict(id='left_branch', status='pending')]
        self.assertTrue(explorer._single_branch_return_latched)
        self.assertTrue(explorer._auto_return)
        self.assertIsNone(explorer._selected_id)

        value = snapshot()
        mask = value.classification == 0
        result = explorer._home_decision(Pose2D(0., 0., math.pi), value, mask)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_single_branch_home_reached')
        self.assertEqual(explorer._mission_result, 'single_branch_visited_home_reached')
        self.assertEqual(explorer._ledger[0]['status'], 'pending')

    def test_terminal_latch_owns_one_direct_180_turn_without_map_veto(self):
        explorer = self.make()
        pose = Pose2D(1.2, 0., 0.)
        explorer._single_branch_terminal_proof = dict(
            branch_id='right_branch', started_s=10., confirmed_s=13.,
            distinct_scans=30, elapsed_s=3.)

        explorer._latch_single_branch_return(
            pose, 'continuous_recovery_targets_exhausted')

        state = explorer._turn_staging
        self.assertEqual(state['policy'], SINGLE_BRANCH_DIRECT_TURN_POLICY)
        self.assertEqual(state['reason'], SINGLE_BRANCH_DIRECT_TURN_REASON)
        self.assertAlmostEqual(abs(state['target_yaw']), math.pi)

        value = snapshot()
        blocked_mask = value.classification != value.classification
        # The previous invalid intent has already dropped control_active by the
        # time terminal confirmation closes. The direct turn itself must be the
        # valid preview which lets the relay take control again.
        explorer.control_active = False
        turn = explorer._continue_turn_staging(pose, value, blocked_mask)
        self.assertFalse(turn.should_stop)
        self.assertEqual(turn.reason, SINGLE_BRANCH_DIRECT_TURN_REASON)
        self.assertEqual(turn.motion_mode, 'turn_in_place')

        # The common planner exit must not reapply the rectangle/map veto to
        # this already-owned terminal turn.
        explorer._footprint_context = (pose, value, blocked_mask)
        finished = explorer._finish(turn)
        self.assertFalse(finished.should_stop)
        self.assertEqual(finished.reason, SINGLE_BRANCH_DIRECT_TURN_REASON)

        # Gait translation does not cancel the locked target. Completion is
        # based only on reaching its 180-degree heading tolerance.
        moved = Pose2D(1.45, .20, math.radians(90.))
        still_turning = explorer._continue_turn_staging(
            moved, value, blocked_mask)
        self.assertFalse(still_turning.should_stop)
        done = explorer._continue_turn_staging(
            Pose2D(1.45, .20, math.radians(177.)), value, blocked_mask)
        self.assertIsNone(done)
        self.assertIsNone(explorer._turn_staging)

    def test_exhausted_selected_branch_hands_off_to_home_not_pending_branch(self):
        """Exercise the real recovery/defer/proof/home ownership chain."""
        explorer = self.make()
        pose = Pose2D(1.2, .05, 0.)
        explorer._add_branch('entered_branch', (2.5, .05),
                             'observed_unvisited_route')
        explorer._add_branch('other_branch', (-.5, .05),
                             'observed_unvisited_route')
        explorer._selected_id = 'entered_branch'
        explorer._branch_commitment = dict(
            id='entered_branch', target_xy=[2.5, .05],
            approach_xy=[.8, .05], heading_rad=0.,
            blocked_since_s=None, blocked_scans=0,
            last_blocked_scan_s=None)
        explorer._phase = 'forward'
        explorer._recovery_cycles = (
            explorer.continuous_config.recovery_cycles_before_defer-1)
        explorer._recovery_target = (1.5, .05)

        explorer._fail_forward_recovery(
            pose, 'continuous_recovery_targets_exhausted')
        self.assertEqual(explorer._ledger[0]['status'], 'deferred')
        self.assertEqual(explorer._ledger[1]['status'], 'pending')
        self.assertEqual(
            explorer._single_branch_terminal_proof['branch_id'], 'entered_branch')

        value = snapshot()
        mask = value.classification == 0
        for now, stamp in ((11., 101.), (13.1, 102.)):
            explorer._time = now
            explorer._last_sensor_stamp = stamp
            recovery = explorer._recover(pose, value, mask)
            ready = explorer._single_branch_terminal_ready(pose, recovery)
        self.assertTrue(ready)
        explorer._latch_single_branch_return(pose, recovery.reason)

        # The unresolved other branch remains truthful but cannot own motion.
        self.assertEqual(explorer._ledger[1]['status'], 'pending')
        self.assertIsNone(explorer._selected_id)
        home_route = explorer._home_decision(pose, value, mask)
        self.assertIsNotNone(home_route)
        self.assertFalse(home_route.should_stop)
        self.assertEqual(home_route.reason, 'continuous_returning_home')
        self.assertLess(home_route.waypoint_xy[0], pose.x)

        complete = explorer._home_decision(Pose2D(0., 0., 0.), value, mask)
        self.assertTrue(complete.should_stop)
        self.assertEqual(complete.reason, 'continuous_single_branch_home_reached')
        self.assertEqual(explorer._mission_result,
                         'single_branch_visited_home_reached')

    def test_core_default_and_field_profiles_keep_one_branch_policy_off(self):
        self.assertFalse(ContinuousConfig().single_branch_return_enabled)
        root = Path(__file__).resolve().parents[1]
        profiles = {
            root / 'src/navi_intent_ros/config/continuous_explore.yaml': 'false',
            root.parent / 'profiles/continuous_explore.yaml': 'false',
            root / 'src/navi_intent_ros/config/continuous_course.yaml': 'false',
            root.parent / 'profiles/continuous_course.yaml': 'false',
        }
        for profile, expected in profiles.items():
            text = profile.read_text(encoding='utf-8')
            matches = re.findall(
                r'^\s*continuous_single_branch_return_enabled:\s*(true|false)\s*$',
                text, flags=re.MULTILINE)
            self.assertEqual(matches, [expected], str(profile))

    def test_proven_turn_contract_stays_030_metres_and_135_degrees(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / 'src/navi_intent_ros/navi_intent_core/exploration/'
                  'continuous_mission.py').read_text(encoding='utf-8')
        admission = re.search(
            r"base_decision\.motion_mode == 'turn_in_place'.{0,300}?"
            r">= math\.radians\(([0-9.]+)\)", source, flags=re.DOTALL)
        self.assertIsNotNone(admission)
        self.assertEqual(admission.group(1), '135.')
        for profile in (
                root / 'src/navi_intent_ros/config/continuous_explore.yaml',
                root.parent / 'profiles/continuous_explore.yaml'):
            text = profile.read_text(encoding='utf-8')
            matches = re.findall(
                r'^\s*continuous_turn_staging_backtrack_m:\s*(0\.30)\s*$',
                text, flags=re.MULTILINE)
            self.assertEqual(matches, ['0.30'], str(profile))


if __name__ == '__main__':
    unittest.main()
