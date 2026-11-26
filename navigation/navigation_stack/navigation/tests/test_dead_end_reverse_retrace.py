"""Dead-end reverse retrace contracts; synthetic maps, no robot transport."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))

from test_continuous_mission import Base, Clock, frame, snapshot
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import (
    ContinuousConfig, ContinuousExplorer, REVERSE_RETRACE_REASON)
from navi_intent_core.exploration.branch_memory import BranchTarget
from navi_intent_core.exploration.types import (
    FREE, OCCUPIED, ExplorationDecision, ExplorationState)
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


class ReturnBase(Base):
    def __init__(self, value=None, goal=(0., 0.), goal_kind='junction'):
        super().__init__(value)
        self._return_trigger = 'persistent_closed_front_without_forward_route'
        self._return_goal_xy = tuple(goal)
        self._return_goal_kind = goal_kind
        self._return_path = np.empty((0, 2))
        self._return_plan_stamp = None
        self._turn_done = False
        self._turn_yaw = math.pi
        self._turn_origin = (1., 0.)
        self._branch_target = object() if goal_kind == 'junction' else None
        self.goal_reached_calls = 0

    def _goal_reached(self):
        self.goal_reached_calls += 1
        if self._return_goal_kind == 'junction':
            self._return_goal_kind = 'branch_frontier'
            self.mission_phase = 'exploring_branch'
            reason = 'junction_reached_entering_unexplored_branch'
        else:
            self.mission_phase = 'home_reached'
            reason = 'home_reached'
        return ExplorationDecision(ExplorationState.BOOTSTRAP, None,
            np.empty((0, 2)), 0, self.grid.known_fraction, True, reason, 0.)


class TriggerBase(ReturnBase):
    def __init__(self, value=None):
        super().__init__(value)
        self.observe_count = 0

    def update(self, pose, scan, upper_open_fraction=None):
        self.grid.update_scan(pose, scan)
        self.mission_phase = 'turnaround'
        return ExplorationDecision(ExplorationState.TRACK, self._return_goal_xy,
            np.asarray(((pose.x, pose.y), self._return_goal_xy), dtype=float),
            0, self.grid.known_fraction, False, 'turnaround_fixed_180', 0.,
            'turn_in_place', pose.yaw+math.pi, math.radians(5.), 1)

    def observe_only(self, pose, scan, upper_open_fraction=None):
        self.observe_count += 1
        self.grid.update_scan(pose, scan)
        return self.output


class WrapperOwnedBase(ReturnBase):
    """Turn/return surface whose dead-end update was bypassed by observe_only."""
    def __init__(self, value=None):
        super().__init__(value, goal=(0., 0.), goal_kind='home')
        self._return_trigger = None
        self.mission_phase = 'exploring'
        self.home_xy = None
        self._initial_heading_yaw = None
        self._trail = []
        self._ever_departed = False
        self.initialize_return_calls = 0

    def _initialize_return(self, pose):
        self.initialize_return_calls += 1
        self._return_goal_xy = self.home_xy
        self._return_goal_kind = 'home'
        self._branch_target = None
        self._return_path = np.empty((0, 2))
        self._return_plan_stamp = None
        self._turn_done = False
        self._turn_yaw = pose.yaw+math.pi
        self._turn_origin = (pose.x, pose.y)


def curved_trail():
    points = [(x, 0.) for x in np.linspace(0., .5, 11)]
    for theta in np.linspace(-math.pi/2., 0., 17)[1:]:
        points.append((.5+.5*math.cos(theta), .5+.5*math.sin(theta)))
    points.extend((1., y) for y in np.linspace(.55, 1., 10))
    return [tuple(map(float, point)) for point in points]


def forward_yaw(path, index):
    if index == 0:
        a, b = path[0], path[1]
    else:
        a, b = path[index-1], path[index]
    return math.atan2(b[1]-a[1], b[0]-a[0])


class ReverseRetraceTests(unittest.TestCase):
    def make(self, value=None, goal=(0., 0.), goal_kind='junction'):
        base = ReturnBase(value, goal, goal_kind)
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            oriented_footprint_enabled=True,
            reverse_retrace_enabled=True), Clock())
        explorer._last_sensor_stamp = 100.
        return explorer, base

    def test_confirmed_dead_end_first_command_is_reverse_not_turn(self):
        explorer, base = self.make()
        explorer._actual_trail = [(x, 0.) for x in np.linspace(0., 1., 21)]
        base.mission_phase = 'turnaround'
        decision = explorer._maybe_reverse_retrace(Pose2D(1., 0., 0.))
        self.assertEqual(decision.motion_mode, 'back_up')
        self.assertEqual(decision.reason, REVERSE_RETRACE_REASON)
        self.assertLess(decision.waypoint_xy[0], 1.)
        self.assertEqual(base.mission_phase, 'backtracking_to_junction')
        self.assertTrue(base._turn_done)

        engine = IntentEngine(IntentConfig(goal_tolerance_m=.05))
        engine.ingest(dict(state='track', reason=decision.reason,
            should_stop=False, waypoint_xy=decision.waypoint_xy,
            scan_stamp_s=100., global_plan_stamp_s=100.,
            global_frame='odom', base_frame='base_link',
            motion_mode=decision.motion_mode), 100.)
        output = engine.sample(100.01, 100.01, Pose(1., 0., 0., 100.01))
        self.assertTrue(output['valid'], output)
        self.assertLess(output['vx_mps'], 0.)
        self.assertNotEqual(output['reason'], 'recover_aligning_for_reverse')

    def test_update_intercepts_wrapped_turn_and_mapping_becomes_observe_only(self):
        base = TriggerBase()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            oriented_footprint_enabled=True,
            reverse_retrace_enabled=True), Clock())
        explorer._entry_gate.released = True
        explorer._home = (0., 0.)
        explorer._actual_trail = [(x, 0.) for x in np.linspace(0., 1., 21)]
        first = explorer.update(Pose2D(1., 0., 0.), frame(100.))
        self.assertEqual(first.motion_mode, 'back_up')
        self.assertEqual(first.reason, REVERSE_RETRACE_REASON)
        self.assertNotEqual(first.motion_mode, 'turn_in_place')
        second = explorer.update(Pose2D(.9, 0., 0.), frame(100.1))
        self.assertEqual(second.motion_mode, 'back_up')
        self.assertEqual(base.observe_count, 1)

    def wrapper_owned_dead_end(self):
        base = WrapperOwnedBase()
        explorer = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            known_unvisited_routes_enabled=False,
            oriented_footprint_enabled=True,
            reverse_retrace_enabled=True), Clock())
        explorer._entry_gate.released = True
        explorer._activation_session_started = True
        explorer._home = (0., 0.)
        explorer._initial_yaw = 0.
        explorer._ever_departed = True
        explorer._actual_trail = [(x, 0.) for x in np.linspace(0., 1.5, 31)]
        explorer._phase = 'waiting'
        explorer._recovery_due_to_block = True
        explorer._recovery_target = None
        explorer._recovery_wait_reason = 'continuous_recovery_targets_exhausted'
        explorer._branch_switch = dict(sequence=7,
            switch_reason='confirmed_blockage_switch_to_remaining_task',
            new_id='remaining_task')
        explorer._selected_id = 'remaining_task'
        return explorer, base

    def confirm_wrapper_reverse(self, explorer, pose):
        decision = None
        started = explorer._time
        for offset, stamp in ((0., 100.), (1., 101.), (2., 102.), (3.1, 103.)):
            explorer._time = started+offset
            explorer._last_sensor_stamp = stamp
            decision = explorer._maybe_reverse_retrace(pose)
        return decision

    def test_wrapper_confirmed_branch_exhaustion_starts_reverse_to_frozen_junction(self):
        explorer, base = self.wrapper_owned_dead_end()
        # Invalid intent makes the motion relay release control in the field;
        # that must not erase the already-confirmed wrapper-owned dead end.
        explorer.control_active = False
        branch = BranchTarget((.45, 0.), (.45, .8), 1.05)
        with patch('navi_intent_core.exploration.continuous_mission.choose_branch',
                   return_value=branch):
            decision = self.confirm_wrapper_reverse(explorer, Pose2D(1.5, 0., 0.))
        self.assertEqual(decision.reason, REVERSE_RETRACE_REASON)
        self.assertEqual(decision.motion_mode, 'back_up')
        self.assertLess(decision.waypoint_xy[0], 1.5)
        self.assertEqual(base.initialize_return_calls, 1)
        self.assertEqual(base._return_goal_kind, 'junction')
        self.assertEqual(base._return_goal_xy, branch.junction_xy)
        self.assertEqual(base._trail, explorer._actual_trail)
        self.assertEqual(explorer._reverse_retrace['trigger_source'],
            'continuous_confirmed_branch_recovery_exhausted')
        self.assertEqual(explorer._reverse_retrace_consumed_switch_sequence, 7)

    def test_generic_or_entrance_no_route_does_not_arm_wrapper_reverse(self):
        explorer, _ = self.wrapper_owned_dead_end()
        explorer._branch_switch = None
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))

        explorer, _ = self.wrapper_owned_dead_end()
        explorer._entry_gate.distance_m = .30
        explorer._entry_gate.reset(Pose2D(0., 0., 0.))
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))

        explorer, _ = self.wrapper_owned_dead_end()
        explorer._ever_departed = False
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))

    def test_wrapper_switch_is_consumed_once_and_forward_recovery_does_not_reverse(self):
        explorer, _ = self.wrapper_owned_dead_end()
        explorer._reverse_retrace_consumed_switch_sequence = 7
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))

        explorer, _ = self.wrapper_owned_dead_end()
        explorer._phase = 'forward'
        explorer._recovery_target = (1.8, 0.)
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))

    def test_stale_wrapper_switch_does_not_own_later_no_route(self):
        explorer, _ = self.wrapper_owned_dead_end()
        explorer._selected_id = 'different_task'
        explorer._branch_switch['new_id'] = 'remaining_task'
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))

    def test_one_frame_wrapper_no_route_does_not_reverse(self):
        explorer, _ = self.wrapper_owned_dead_end()
        explorer._last_sensor_stamp = 100.
        self.assertIsNone(explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.)))
        self.assertEqual(explorer._reverse_retrace_candidate['scan_count'], 1)

    def test_wrapper_confirmation_resets_when_forward_route_recovers(self):
        explorer, _ = self.wrapper_owned_dead_end()
        pose = Pose2D(1.5, 0., 0.)
        for offset, stamp in ((0., 100.), (1., 101.), (2., 102.)):
            explorer._time = 1.+offset
            explorer._last_sensor_stamp = stamp
            self.assertIsNone(explorer._maybe_reverse_retrace(pose))
        self.assertEqual(explorer._reverse_retrace_candidate['scan_count'], 3)
        explorer._phase = 'forward'
        explorer._recovery_target = (1.8, 0.)
        explorer._last_sensor_stamp = 103.
        self.assertIsNone(explorer._maybe_reverse_retrace(pose))
        self.assertIsNone(explorer._reverse_retrace_candidate)

    def test_legacy_dead_end_keeps_priority_over_mature_wrapper_candidate(self):
        explorer, base = self.wrapper_owned_dead_end()
        explorer._reverse_retrace_candidate = dict(
            key=(7, 'remaining_task', 'continuous_recovery_targets_exhausted'),
            switch_sequence=7, since_s=1., scan_count=3, last_scan_s=102.)
        explorer._time = 4.1
        explorer._last_sensor_stamp = 103.
        base._return_trigger = 'persistent_closed_front_without_forward_route'
        base.mission_phase = 'turnaround'
        base._return_goal_xy = (0., 0.)
        base._return_goal_kind = 'home'
        decision = explorer._maybe_reverse_retrace(Pose2D(1.5, 0., 0.))
        self.assertEqual(decision.reason, REVERSE_RETRACE_REASON)
        self.assertEqual(explorer._reverse_retrace['trigger_source'], 'base_dead_end')

    def test_wrapper_branch_lookup_none_uses_explicit_home_fallback(self):
        explorer, base = self.wrapper_owned_dead_end()
        stale = BranchTarget((1.2, 0.), (1.2, .8), .3)
        original_initialize = base._initialize_return
        def initialize_with_stale_branch(pose):
            original_initialize(pose)
            base._branch_target = stale
            base._return_goal_xy = stale.junction_xy
            base._return_goal_kind = 'junction'
        base._initialize_return = initialize_with_stale_branch
        with patch('navi_intent_core.exploration.continuous_mission.choose_branch',
                   return_value=None):
            decision = self.confirm_wrapper_reverse(explorer, Pose2D(1.5, 0., 0.))
        self.assertEqual(decision.reason, REVERSE_RETRACE_REASON)
        self.assertEqual(base._return_goal_kind, 'home')
        self.assertEqual(base._return_goal_xy, (0., 0.))
        self.assertIsNone(base._branch_target)

    def test_wrapper_retrace_handoff_returns_remaining_work_to_continuous_ledger(self):
        explorer, base = self.wrapper_owned_dead_end()
        explorer._ledger = [dict(id='remaining_left', target_xy=(.4, .8),
            kind='observed_unvisited_route', status='pending')]
        branch = BranchTarget((.45, 0.), (.45, .8), 1.05)
        with patch('navi_intent_core.exploration.continuous_mission.choose_branch',
                   return_value=branch):
            self.confirm_wrapper_reverse(explorer, Pose2D(1.5, 0., 0.))
        decision = explorer._complete_reverse_retrace()
        self.assertEqual(decision.reason, 'continuous_reverse_retrace_handoff')
        self.assertTrue(decision.should_stop)
        self.assertEqual(base.goal_reached_calls, 0)
        self.assertEqual(base.mission_phase, 'exploring')
        self.assertIsNone(explorer._selected_id)
        self.assertEqual(explorer._pending()[0]['id'], 'remaining_left')

    def test_wrapper_retrace_handoff_without_remaining_work_stays_wrapper_owned(self):
        explorer, base = self.wrapper_owned_dead_end()
        branch = BranchTarget((.45, 0.), (.45, .8), 1.05)
        with patch('navi_intent_core.exploration.continuous_mission.choose_branch',
                   return_value=branch):
            self.confirm_wrapper_reverse(explorer, Pose2D(1.5, 0., 0.))
        decision = explorer._complete_reverse_retrace()
        self.assertEqual(decision.reason, 'continuous_reverse_retrace_handoff')
        self.assertTrue(decision.should_stop)
        self.assertEqual(base.goal_reached_calls, 0)
        self.assertEqual(base.mission_phase, 'exploring')

    def test_curve_follows_frozen_trail_with_monotonic_cursor_then_handoff(self):
        trail = curved_trail()
        explorer, base = self.make(goal=trail[0])
        explorer._actual_trail = list(trail)
        decision = explorer._start_reverse_retrace(
            Pose2D(*trail[-1], forward_yaw(trail, len(trail)-1)))
        frozen = explorer._reverse_retrace['path_xy']
        self.assertEqual(tuple(trail), frozen)
        cursors, targets, modes = [], [], []
        for index in range(len(trail)-1, -1, -1):
            if explorer._reverse_retrace is None:
                break
            # New live samples must not extend the frozen retrace path.
            explorer._actual_trail.append((trail[index][0]+.001, trail[index][1]+.001))
            decision = explorer._reverse_retrace_decision(
                Pose2D(*trail[index], forward_yaw(trail, index)))
            modes.append(decision.motion_mode)
            state = explorer._reverse_retrace
            if state is not None:
                cursors.append(state['cursor'])
                targets.append(state.get('target_index'))
                self.assertEqual(frozen, state['path_xy'])
                self.assertTrue(decision.should_stop or decision.motion_mode == 'back_up')
                self.assertNotEqual(decision.motion_mode, 'turn_in_place')
        self.assertTrue(all(a >= b for a, b in zip(cursors, cursors[1:])), cursors)
        finite_targets = [value for value in targets if value is not None]
        self.assertTrue(all(a >= b for a, b in zip(finite_targets, finite_targets[1:])),
                        finite_targets)
        self.assertIsNone(explorer._reverse_retrace)
        self.assertEqual(base.goal_reached_calls, 1)
        self.assertEqual(base.mission_phase, 'exploring_branch')
        self.assertEqual(base._return_goal_kind, 'branch_frontier')
        self.assertIn('back_up', modes)

    def test_retrace_geometry_error_stops_and_never_aligns_in_place(self):
        explorer, _ = self.make()
        explorer._actual_trail = [(0., 0.), (.25, 0.), (.5, 0.)]
        explorer._start_reverse_retrace(Pose2D(.5, 0., 0.))
        # Rotate the reported body without moving it. The frozen target is now
        # in front/side; the planner owns a zero command instead of a turn.
        decision = explorer._reverse_retrace_decision(Pose2D(.5, 0., math.pi))
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason, 'continuous_reverse_retrace_geometry_unavailable')
        self.assertIsNotNone(explorer._reverse_retrace)

    def test_active_reverse_stops_after_no_progress_but_pause_time_does_not_count(self):
        explorer, _ = self.make()
        explorer._actual_trail = [(x, 0.) for x in np.linspace(0., 1., 21)]
        pose = Pose2D(1., 0., 0.)
        self.assertEqual(explorer._start_reverse_retrace(pose).motion_mode, 'back_up')
        explorer._time += explorer.continuous_config.stuck_s+.1
        stalled = explorer._reverse_retrace_decision(pose)
        self.assertTrue(stalled.should_stop)
        self.assertEqual(stalled.reason, 'continuous_reverse_retrace_stalled')

        explorer.control_active = False
        explorer._time += 20.
        paused = explorer._reverse_retrace_decision(pose)
        self.assertEqual(paused.motion_mode, 'back_up')
        explorer.control_active = True
        explorer._time += .1
        resumed = explorer._reverse_retrace_decision(pose)
        self.assertEqual(resumed.motion_mode, 'back_up')

    def test_reverse_rectangle_sweep_stops_for_known_obstacle(self):
        value = snapshot()
        cell = value.world_to_cell((.65, .10))
        value.classification[cell] = OCCUPIED
        value.observed[cell] = True
        explorer, _ = self.make(value)
        explorer._actual_trail = [(x, 0.) for x in np.linspace(0., 1., 21)]
        pose = Pose2D(1., 0., 0.)
        decision = explorer._start_reverse_retrace(pose)
        explorer._footprint_context = (pose, value,
            (value.classification == FREE) & value.observed)
        rejected = explorer._finish(decision)
        self.assertTrue(rejected.should_stop)
        self.assertEqual(rejected.reason, 'continuous_rectangle_sweep_blocked')
        self.assertIsNotNone(explorer._reverse_retrace)

    def test_generic_back_up_remains_unusable(self):
        explorer, _ = self.make()
        pose = Pose2D(.5, 0., 0.)
        value = snapshot()
        generic = explorer._motion(pose, 'unrelated_recovery', (.25, 0.),
                                   mode='back_up')
        self.assertFalse(explorer._usable(generic, pose, value, value.observed))
        explorer._footprint_context = (pose, value, value.observed)
        self.assertTrue(explorer._finish(generic).should_stop)


if __name__ == '__main__':
    unittest.main()
