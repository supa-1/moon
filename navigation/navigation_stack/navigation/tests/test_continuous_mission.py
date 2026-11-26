"""Interruptions, map integration, branch memory and bounded recovery tests."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.types import (
    FREE, UNKNOWN, OCCUPIED, ExplorerConfig, OccupancyMapConfig, PlannerConfig,
    TraversabilityConfig, GridMapSnapshot, ExplorationDecision, ExplorationState,
    LaserScan2D)
from navi_intent_core.exploration import Pose2D


def frame(stamp=100.):
    return LaserScan2D(np.ones(30), np.linspace(-math.pi, math.pi, 30), 8., stamp)


def snapshot(cells=None):
    if cells is None:
        cells = np.full((70, 90), FREE, dtype=np.int8)
    return GridMapSnapshot(np.where(cells == FREE, .1, np.where(cells == OCCUPIED, .9, .5)),
        cells != UNKNOWN, cells, .1, (-1., -3.5))


class MapInput:
    def __init__(self, value):
        self.value = value
        self.scan_count = 0
        self.stamps = []

    def update_scan(self, pose, scan):
        self.scan_count += 1
        self.stamps.append(scan.stamp_s)

    def snapshot(self):
        return self.value

    @property
    def known_fraction(self):
        return self.value.known_fraction


class Clock:
    def __init__(self):
        self.t = 0.

    def __call__(self):
        return self.t


class Base:
    """Substitute only the legacy planner, keeping real geometry algorithms."""
    def __init__(self, value=None):
        self.config = ExplorerConfig(
            map=OccupancyMapConfig(resolution_m=.1),
            traversability=TraversabilityConfig(.10, .01),
            planner=PlannerConfig(waypoint_lookahead_m=.35, minimum_waypoint_distance_m=.10),
            return_home_enabled=True, exit_detection_enabled=False)
        self.grid = MapInput(value or snapshot())
        self.mission_phase = 'exploring'
        self._completion_reason = None
        self.output = ExplorationDecision(ExplorationState.FAILED, None, np.empty((0, 2)),
            0, 1., True, 'frontiers_have_no_known_free_path', 0.)

    def _planning_snapshot(self):
        return self.grid.snapshot()

    def update(self, pose, scan, upper_open_fraction=None):
        self.grid.update_scan(pose, scan)
        return self.output

    def mission_metadata(self):
        return {'mission_phase': self.mission_phase}

    def request_stop(self, reason):
        self.mission_phase = 'stopped'
        self._completion_reason = reason


def branch_map():
    cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
    cells[30:40, 5:80] = FREE
    cells[35:60, 50:60] = FREE
    cells[30:40, 80:84] = UNKNOWN
    cells[60:64, 50:60] = UNKNOWN
    return snapshot(cells)


class ContinuousRecoveryTests(unittest.TestCase):
    def make(self, value=None, **kwargs):
        clock = Clock()
        base = Base(value)
        kwargs.setdefault('known_unvisited_routes_enabled', False)
        kwargs.setdefault('startup_gate_enabled', False)
        explorer = ContinuousExplorer(base, ContinuousConfig(**kwargs), clock)
        return explorer, base, clock

    def test_each_scan_integrated_once_even_after_sensor_clock_reset(self):
        ex, base, clock = self.make()
        for t, stamp in enumerate((100., 100.1, .1, .2, .3)):
            clock.t = float(t)
            ex.update(Pose2D(0., 0., 0.), frame(stamp))
        self.assertEqual(base.grid.scan_count, 5)
        self.assertTrue(all(b > a for a, b in zip(base.grid.stamps, base.grid.stamps[1:])))
        self.assertEqual(ex.mission_metadata()['sensor_clock_reset_count'], 1)

    def test_recovery_selects_observed_forward_route_in_current_heading(self):
        ex, base, clock = self.make()
        result = ex.update(Pose2D(1., .05, math.pi/2), frame())
        self.assertEqual(result.reason, 'continuous_forward_recovery')
        self.assertEqual(result.motion_mode, 'track')
        self.assertGreater(ex._recovery_target[1], .05)
        self.assertLess(abs(ex._recovery_target[0]-1.), .1)
        target, since = ex._recovery_target, ex._phase_since
        # An already clear forward arc advances on every fresh frame without
        # inserting alignment or settle pulses. Real displacement preserves
        # this recovery episode rather than repeatedly selecting a new goal.
        for t in (.1, .3, 1., 2.):
            clock.t = t
            current = Pose2D(1., .05+.03*t, math.pi/2)
            result = ex.update(current, frame(100.+t))
            self.assertEqual(result.motion_mode, 'track')
            self.assertFalse(result.should_stop)
            self.assertGreater(result.waypoint_xy[1], current.y)
            self.assertLess(abs(result.waypoint_xy[0]-1.), .1)
            self.assertIsNone(result.target_yaw_rad)
            self.assertEqual(ex._recovery_target, target)
            self.assertEqual(ex._phase_since, since)
            self.assertTrue(ex.mission_metadata(False)['route_revalidated'])
            self.assertEqual(ex.mission_metadata(False)['revalidation_stamp_s'], 100.+t)

    def test_all_unknown_waits_without_turning_or_inventing_free_path(self):
        cells = np.full((70, 90), UNKNOWN, dtype=np.int8)
        ex, base, clock = self.make(snapshot(cells))
        for t in (0., 1., 16., 50., 100.):
            clock.t = t
            result = ex.update(Pose2D(0., 0., 0.), frame(100.+t))
            self.assertTrue(result.should_stop)
            self.assertEqual(result.reason, 'continuous_no_observed_forward_route')
            self.assertIsNone(result.target_yaw_rad)
        self.assertTrue(np.all(base.grid.snapshot().classification == UNKNOWN))

    def test_unknown_rear_does_not_prevent_an_observed_forward_route(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        cells[:, :10] = UNKNOWN
        ex, base, clock = self.make(snapshot(cells))
        result = ex.update(Pose2D(.05, .05, 0.), frame())
        self.assertFalse(result.should_stop)
        self.assertGreater(result.waypoint_xy[0], .05)
        self.assertEqual(result.motion_mode, 'track')
        self.assertIsNone(result.target_yaw_rad)

    def test_occupied_rear_never_selects_reverse_or_fixed_scan(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        cells[34:37, 6:9] = OCCUPIED
        ex, base, clock = self.make(snapshot(cells))
        result = ex.update(Pose2D(.05, .05, 0.), frame())
        self.assertEqual(result.motion_mode, 'track')
        self.assertGreater(result.waypoint_xy[0], .05)
        self.assertEqual(base.config.traversability.robot_radius_m, .10)

    def test_inflated_start_does_not_shrink_robot_or_reverse(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        cells[:, 23] = OCCUPIED
        ex, base, clock = self.make(snapshot(cells))
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .03))
        result = ex.update(Pose2D(1.05, .05, 0.), frame())
        self.assertTrue(result.should_stop)
        self.assertEqual(base.config.traversability.robot_radius_m, .25)
        self.assertIsNone(result.target_yaw_rad)
        self.assertFalse(ex.mission_metadata()['recovery_exiting_inflation'])

    def test_recovery_target_is_stable_and_new_obstacle_is_revalidated(self):
        ex, base, clock = self.make()
        ex.update(Pose2D(0., 0., 0.), frame())
        target = ex._recovery_target
        clock.t = .1
        ex.update(Pose2D(0., 0., .02), frame(100.1))
        self.assertEqual(ex._recovery_target, target)
        cells = base.grid.value.classification.copy()
        cells[base.grid.value.world_to_cell(target)] = OCCUPIED
        base.grid.value = snapshot(cells)
        clock.t = .2
        changed = ex.update(Pose2D(0., 0., .02), frame(100.2))
        self.assertNotEqual(ex._recovery_target, target)
        self.assertEqual(ex._recovery_failure_count, 1)
        self.assertTrue(changed.should_stop or changed.motion_mode in ('track', 'turn_in_place'))
        if not changed.should_stop:
            self.assertFalse(ex._recovery_point_failed(ex._recovery_target))
            cell = base.grid.value.world_to_cell(ex._recovery_target)
            self.assertEqual(base.grid.value.classification[cell], FREE)

    def test_stalled_target_is_quarantined_using_monotonic_time(self):
        ex, base, clock = self.make()
        # Cell-centred heading isolates translation from bounded alignment.
        ex.update(Pose2D(.05, .05, 0.), frame(1000.))
        target = ex._recovery_target
        clock.t = 4.1
        result = ex.update(Pose2D(.05, .05, 0.), frame(.1))
        self.assertNotEqual(ex._recovery_target, target)
        self.assertTrue(any(item['xy'] == target for item in ex._recovery_failed_targets))
        self.assertEqual(ex._recovery_failure_count, 1)
        self.assertTrue(result.should_stop or result.motion_mode in ('track', 'turn_in_place'))

    def test_stationary_recovery_enters_wait_instead_of_endless_yaw_targets(self):
        ex, base, clock = self.make(turn_timeout_s=5.)
        waiting, targets = 0, set()
        for i in range(1000):
            clock.t = i*.1
            result = ex.update(Pose2D(0., 0., 0.), frame(100.+clock.t))
            self.assertIn(result.motion_mode, ('track', 'turn_in_place'))
            if result.motion_mode == 'turn_in_place':
                self.assertEqual(result.reason, 'continuous_forward_route_align')
                self.assertIsNotNone(ex._recovery_target)
            waiting += result.should_stop
            if ex._recovery_target is not None:
                targets.add(ex._recovery_target)
        self.assertGreater(waiting, 300)
        self.assertLessEqual(len(targets), 6)
        self.assertEqual(ex._actual_trail, [(0., 0.)])

    def test_inactive_known_forward_route_is_executable_preview_without_failure_debt(self):
        ex, base, clock = self.make()
        ex.set_control_active(False)
        for t in (0., 10., 50.):
            clock.t = t
            result = ex.update(Pose2D(0., 0., 0.), frame(100.+t))
            self.assertFalse(result.should_stop)
            self.assertIn(result.reason, ('continuous_forward_recovery', 'continuous_forward_route_align'))
            self.assertEqual(ex._recovery_failure_count, 0)
        self.assertEqual(base.grid.scan_count, 3)

    def test_inactive_unknown_route_waits_without_turn_suggestion(self):
        ex, base, clock = self.make(snapshot(np.full((70, 90), UNKNOWN, dtype=np.int8)))
        ex.set_control_active(False)
        result = ex.update(Pose2D(0., 0., 0.), frame())
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_takeover_waiting_for_route')
        self.assertIsNone(result.target_yaw_rad)

    def test_external_displacement_discards_old_target(self):
        ex, base, clock = self.make()
        first = ex.update(Pose2D(1., .05, 0.), frame())
        old_target = ex._recovery_target
        clock.t = .2
        next_frame = ex.update(Pose2D(1., .65, math.pi/2), frame(101.))
        self.assertNotEqual(first.waypoint_xy, next_frame.waypoint_xy)
        self.assertNotEqual(ex._recovery_target, old_target)
        self.assertGreater(ex._recovery_target[1], .65)
        self.assertEqual(next_frame.reason, 'continuous_forward_recovery')
        self.assertEqual(next_frame.motion_mode, 'track')
        new_target = ex._recovery_target
        for t, stamp in ((.3, 101.1), (.5, 101.3)):
            clock.t = t
            current = Pose2D(1., .65+.03*(t-.2), math.pi/2)
            advancing = ex.update(current, frame(stamp))
            self.assertEqual(advancing.motion_mode, 'track')
            self.assertIsNone(advancing.target_yaw_rad)
            self.assertGreater(advancing.waypoint_xy[1], current.y)
            self.assertEqual(ex._recovery_target, new_target)
            self.assertEqual(ex.mission_metadata(False)['revalidation_stamp_s'], stamp)

    def test_slow_real_translation_is_not_mistaken_for_stuck(self):
        ex, base, clock = self.make(stuck_s=4.)
        for i in range(12):
            clock.t = float(i)
            point = (1.+i*.03, .05)
            base.output = ExplorationDecision(ExplorationState.TRACK,
                (point[0]+.35, point[1]), np.asarray([point, (point[0]+.35, point[1])]),
                0, 1., False, 'tracking', 0.)
            decision = ex.update(Pose2D(*point, 0.), frame(100.+i))
            self.assertEqual(decision.reason, 'tracking')

    def test_route_alignment_has_one_bounded_grace_without_translation(self):
        ex, base, clock = self.make(alignment_grace_s=5.)
        decision = ex._motion(Pose2D(0., 0., 0.), 'tracking', (0., 1.))
        stalled = []
        for i in range(20):
            ex._time = float(i)
            stalled.append(ex._stalled(Pose2D(0., 0., .15 if i % 2 else -.15), decision))
        self.assertFalse(any(stalled[:9]))
        self.assertTrue(stalled[9])

    def test_small_yaw_oscillation_cannot_pay_translation_progress(self):
        ex, base, clock = self.make()
        decision = ex._motion(Pose2D(0., 0., 0.), 'tracking', (1., 0.))
        for i in range(5):
            ex._time = float(i)
            result = ex._stalled(Pose2D(0., 0., math.radians(6 if i % 2 else 0)), decision)
        self.assertTrue(result)

    def test_mission_directed_fixed_turn_has_absolute_timeout(self):
        ex, base, clock = self.make(turn_timeout_s=4.)
        base.output = ExplorationDecision(ExplorationState.TRACK, (1., .05),
            np.empty((0, 2)), 0, 1., False, 'turnaround_fixed_180', 0.,
            'turn_in_place', math.pi, math.radians(3.), 1)
        ex.update(Pose2D(1., .05, 0.), frame())
        clock.t = 4.1
        after = ex.update(Pose2D(1., .05, .3), frame(104.1))
        self.assertNotEqual(after.reason, 'turnaround_fixed_180')

    def test_explicit_stop_keeps_mapping_but_returns_zero_advice(self):
        ex, base, clock = self.make()
        ex.request_stop('operator_abort')
        result = ex.update(Pose2D(0., 0., 0.), frame())
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'operator_abort')
        self.assertEqual(base.grid.scan_count, 1)

    def test_forward_route_is_selected_before_near_rear_shadow_task(self):
        ex, base, clock = self.make()
        ex._add_branch('rear_shadow', (.55, .05), 'frontier')
        ex._add_branch('inward', (2.05, .05), 'observed_unvisited_route')
        value = base.grid.value
        result = ex._choose_pending(Pose2D(1.05, .05, 0.), value,
                                    np.ones(value.shape, dtype=bool))
        self.assertEqual(ex._selected_id, 'inward')
        self.assertGreater(result.waypoint_xy[0], 1.05)
        self.assertEqual(ex._ledger[0]['status'], 'pending')

    def test_u_shaped_route_uses_first_segment_not_endpoint_heading(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[33:38, 15:37] = FREE
        cells[33:55, 32:37] = FREE
        cells[50:55, 8:37] = FREE
        ex, base, clock = self.make(snapshot(cells))
        ex._add_branch('near_rear', (.55, .05), 'frontier')
        ex._add_branch('curved_inward', (.05, 1.75), 'frontier')
        value, mask = ex._layers()
        result = ex._choose_pending(Pose2D(1.05, .05, 0.), value, mask)
        self.assertIsNotNone(result)
        self.assertEqual(ex._selected_id, 'curved_inward')
        self.assertGreater(result.waypoint_xy[0], 1.05)
        self.assertEqual(ex._ledger[0]['status'], 'pending')

    def _first_branch_route(self, ex, pose, point, *args, **kwargs):
        waypoint = ((.90, .05) if point[0] < 0. and point[1] > .50 else
                    ((-.20, .05) if point[0] < 0. else
                     ((.55, .60) if point[1] > .50 else (.90, .05))))
        return ex._motion(pose, 'continuous_revisit_pending_branch', waypoint)

    def prepare_first_branch_selection(self, ex):
        ex._home = (0., .05)
        ex._initial_yaw = 0.
        ex._ever_departed = False
        ex._selected_id = None
        ex._branch_commitment = None

    def test_first_branch_rear_fallback_waits_instead_of_turning_out(self):
        ex, _, _ = self.make()
        self.prepare_first_branch_selection(ex)
        ex._add_branch('rear', (-.50, .05), 'observed_frontier')
        pose = Pose2D(.55, .05, 0.)
        value, mask = ex._layers()
        with patch.object(ex, '_route_search', return_value=object()), \
                patch.object(ex, '_route', side_effect=lambda point_pose, point, *a, **kw:
                    self._first_branch_route(ex, point_pose, point)) as route:
            result = ex._choose_pending(pose, value, mask)
            calls = route.call_count
            cached_wait = ex._choose_pending(pose, value, mask)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_initial_forward_route_pending')
        self.assertEqual(cached_wait.reason, result.reason)
        self.assertEqual(route.call_count, calls)
        self.assertIsNone(ex._selected_id)
        self.assertTrue(ex._tracking_diagnostics['initial_rear_fallback_rejected'])

    def test_first_branch_rear_wait_cannot_start_generic_recovery(self):
        ex, _, _ = self.make()
        wait = ex._wait('continuous_initial_forward_route_pending')
        with patch.object(ex, '_choose_pending', return_value=wait), \
                patch.object(ex, '_start_recovery', wraps=ex._start_recovery) as recovery:
            result = ex.update(Pose2D(.55, .05, 0.), frame())
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_initial_forward_route_pending')
        self.assertIsNone(ex._phase)
        recovery.assert_not_called()

    def test_first_branch_selects_forward_candidate_after_rejecting_rear(self):
        ex, _, _ = self.make()
        self.prepare_first_branch_selection(ex)
        ex._add_branch('rear', (-.20, .05), 'observed_frontier')
        ex._add_branch('inward', (1.50, .05), 'observed_frontier')
        pose = Pose2D(.55, .05, 0.)
        value, mask = ex._layers()
        with patch.object(ex, '_route_search', return_value=object()), \
                patch.object(ex, '_route', side_effect=lambda point_pose, point, *a, **kw:
                    self._first_branch_route(ex, point_pose, point)):
            result = ex._choose_pending(pose, value, mask)
        self.assertFalse(result.should_stop)
        self.assertEqual(ex._selected_id, 'inward')
        self.assertGreater(result.waypoint_xy[0], pose.x)

    def test_first_branch_allows_side_turn_and_forward_first_u_route(self):
        for target, expected in (((0., 1.0), 'side'), ((-.50, 1.0), 'u_route')):
            with self.subTest(expected):
                ex, _, _ = self.make()
                self.prepare_first_branch_selection(ex)
                ex._add_branch(expected, target, 'observed_frontier')
                pose = Pose2D(.55, .05, 0.)
                value, mask = ex._layers()
                with patch.object(ex, '_route_search', return_value=object()), \
                        patch.object(ex, '_route', side_effect=lambda point_pose, point, *a, **kw:
                            self._first_branch_route(ex, point_pose, point)):
                    result = ex._choose_pending(pose, value, mask)
                self.assertFalse(result.should_stop)
                self.assertEqual(ex._selected_id, expected)

    def test_rear_route_is_available_after_real_departure(self):
        ex, _, _ = self.make()
        self.prepare_first_branch_selection(ex)
        ex._ever_departed = True
        ex._add_branch('rear', (-.50, .05), 'observed_frontier')
        pose = Pose2D(.55, .05, 0.)
        value, mask = ex._layers()
        with patch.object(ex, '_route_search', return_value=object()), \
                patch.object(ex, '_route', side_effect=lambda point_pose, point, *a, **kw:
                    self._first_branch_route(ex, point_pose, point)):
            result = ex._choose_pending(pose, value, mask)
        self.assertFalse(result.should_stop)
        self.assertEqual(ex._selected_id, 'rear')


class ContinuousCoverageTests(unittest.TestCase):
    def make(self):
        clock = Clock()
        base = Base(branch_map())
        base.output = replace(base.output, state=ExplorationState.COMPLETE,
                              reason='coverage_complete_no_reachable_frontier')
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        return ex, base, clock

    def test_local_coverage_complete_does_not_end_reachable_global_branches(self):
        ex, base, clock = self.make()
        decision = ex.update(Pose2D(1.05, .05, 0.), frame())
        self.assertGreaterEqual(ex.mission_metadata()['pending_count'], 2)
        self.assertFalse(decision.should_stop)
        self.assertEqual(decision.reason, 'continuous_revisit_pending_branch')

    def test_disappearing_frontier_is_retained_until_actual_arrival(self):
        ex, base, clock = self.make()
        ex.update(Pose2D(1.05, .05, 0.), frame())
        original = ex.mission_metadata()['branch_ledger']
        cells = base.grid.value.classification.copy()
        cells[cells == UNKNOWN] = FREE
        base.grid.value = snapshot(cells)
        clock.t = 2.
        ex.update(Pose2D(1.05, .05, 0.), frame(102.))
        self.assertEqual(ex.mission_metadata()['visited_count'], 0)
        self.assertTrue({item['id'] for item in original}.issubset(
            {item['id'] for item in ex.mission_metadata()['branch_ledger']}))
        target = original[0]['target_xy']
        clock.t = 3.
        ex.update(Pose2D(*target, 0.), frame(103.))
        self.assertGreaterEqual(ex.mission_metadata()['visited_count'], 1)
        self.assertGreaterEqual(ex.mission_metadata()['pending_count'], 1)

    def test_request_home_uses_actual_current_pose_and_preserves_pending(self):
        ex, base, clock = self.make()
        ex.update(Pose2D(1.05, .05, 0.), frame())
        clock.t = 1.
        ex.update(Pose2D(4.05, .05, 0.), frame(101.))
        count = ex.mission_metadata()['pending_count']
        ex.request_return_home()
        clock.t = 2.
        decision = ex.update(Pose2D(4.05, .05, 0.), frame(102.))
        self.assertEqual(decision.reason, 'continuous_route_corner_align')
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertGreater(abs(decision.target_yaw_rad), math.pi/2.)
        self.assertLess(ex._route_cache['goal'][0], 4.05)
        self.assertEqual(ex.mission_metadata()['pending_count'], count)
        clock.t = 3.
        arrived = ex.update(Pose2D(1.05, .05, 0.), frame(103.))
        self.assertTrue(arrived.should_stop)
        self.assertEqual(ex.mission_metadata()['mission_result'], 'returned_with_unresolved_branches')

    def test_temporary_blockage_is_deferred_never_marked_visited(self):
        ex, base, clock = self.make()
        ex.update(Pose2D(1.05, .05, 0.), frame())
        selected = ex.mission_metadata()['selected_branch_id']
        ex._defer_selected()
        record = next(item for item in ex.mission_metadata()['branch_ledger'] if item['id'] == selected)
        self.assertEqual(record['status'], 'deferred')
        self.assertIsNone(record['visited_s'])
        clock.t = 21.
        ex.update(Pose2D(1.05, .05, 0.), frame(121.))
        record = next(item for item in ex.mission_metadata()['branch_ledger'] if item['id'] == selected)
        self.assertEqual(record['status'], 'pending')

    def test_initial_empty_frontier_does_not_claim_all_branches_complete(self):
        base, clock = Base(), Clock()
        base.output = replace(base.output, reason='coverage_complete_no_reachable_frontier')
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        decision = ex.update(Pose2D(1., .05, 0.), frame())
        self.assertFalse(decision.should_stop)
        self.assertIsNone(ex.mission_metadata()['mission_result'])

    def test_fully_observed_closed_branches_still_get_actual_traversal_targets(self):
        value = branch_map()
        cells = value.classification.copy()
        cells[cells == UNKNOWN] = OCCUPIED
        base, clock = Base(snapshot(cells)), Clock()
        base.output = replace(base.output, reason='coverage_complete_no_reachable_frontier')
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        decision = ex.update(Pose2D(1.05, .05, 0.), frame())
        ledger = ex.mission_metadata()['branch_ledger']
        self.assertTrue(ledger)
        self.assertTrue(all(item['kind'] == 'observed_unvisited_route' for item in ledger))
        self.assertFalse(decision.should_stop)
        # Actually walk the horizontal arm; the fully seen vertical arm must
        # remain a new mission target even though the grid has no UNKNOWN cell.
        for index, x in enumerate(np.arange(1.05, 6.86, .15)):
            clock.t = index*.2+.2
            ex.update(Pose2D(float(x), .05, 0.), frame(101.+index*.2))
        # A finer actual-travel tube may leave a wall-side strip connected to
        # the side arm. Its next target can precede the arm itself. Verify the
        # physical mission outcome instead of requiring one refresh to assign
        # a particular representative to that connected region.
        x, y, yaw = float(x), .05, 0.
        maximum_y = y
        after_manual = clock.t
        for step in range(650):
            clock.t = after_manual+(step+1)*.2
            decision = ex.update(Pose2D(x, y, yaw), frame(100.+clock.t))
            maximum_y = max(maximum_y, y)
            if decision.state in (ExplorationState.COMPLETE, ExplorationState.FAILED):
                break
            if decision.should_stop:
                continue
            if decision.motion_mode == 'turn_in_place':
                yaw = decision.target_yaw_rad
                continue
            dx, dy = decision.waypoint_xy[0]-x, decision.waypoint_xy[1]-y
            distance = math.hypot(dx, dy)
            if distance:
                length = min(.10, distance)
                x += length*dx/distance
                y += length*dy/distance
                yaw = math.atan2(dy, dx)
        self.assertGreater(maximum_y, 2.)
        self.assertTrue(decision.should_stop, ex.mission_metadata())
        self.assertLessEqual(math.dist((x, y), (1.05, .05)), .25)
        self.assertEqual(ex.mission_metadata()['mission_result'], 'all_known_branches_visited')

    def test_closed_two_branch_loop_visits_both_arms_then_returns_to_start(self):
        value = branch_map()
        cells = value.classification.copy()
        cells[cells == UNKNOWN] = OCCUPIED
        base, clock = Base(snapshot(cells)), Clock()
        base.output = replace(base.output, reason='coverage_complete_no_reachable_frontier')
        ex = ContinuousExplorer(base, ContinuousConfig(
            startup_gate_enabled=False,
            failsafe_return_enabled=True,
            mission_timeout_s=600.,
            return_reserve_s=180.), clock=clock)
        ex.set_control_active(False)
        ex.set_control_active(True)
        x, y, yaw = 1.05, .05, 0.
        reached_horizontal = reached_vertical = False
        for index in range(400):
            clock.t = index*.2
            decision = ex.update(Pose2D(x, y, yaw), frame(100.+clock.t))
            reached_horizontal |= x > 6.6
            reached_vertical |= y > 2.
            if decision.state in (ExplorationState.COMPLETE, ExplorationState.FAILED):
                break
            if decision.should_stop:
                continue
            if decision.motion_mode == 'turn_in_place':
                yaw = decision.target_yaw_rad
                continue
            dx, dy = decision.waypoint_xy[0]-x, decision.waypoint_xy[1]-y
            distance = math.hypot(dx, dy)
            if distance:
                length = min(.10, distance)
                x += length*dx/distance
                y += length*dy/distance
                yaw = math.atan2(dy, dx)
        self.assertTrue(decision.should_stop, ex.mission_metadata())
        self.assertTrue(reached_horizontal)
        self.assertTrue(reached_vertical)
        self.assertLessEqual(math.dist((x, y), (1.05, .05)), .25)
        self.assertEqual(ex.mission_metadata()['pending_count'], 0)
        self.assertEqual(ex.mission_metadata()['deferred_count'], 0)
        self.assertEqual(ex.mission_metadata()['mission_result'], 'all_known_branches_visited')
        self.assertTrue(ex._activation_session_started)
        self.assertFalse(ex._failsafe_return_latched)
        self.assertLess(ex.mission_metadata()['mission_elapsed_s'], 420.)

    def test_a_passage_curving_behind_p0_is_not_filtered_as_the_entrance(self):
        cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
        cells[30:40, 10:40] = FREE
        cells[35:60, 30:40] = FREE
        cells[50:60, 1:40] = FREE
        base, clock = Base(snapshot(cells)), Clock()
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        ex.update(Pose2D(.25, .05, 0.), frame())
        ledger = ex.mission_metadata()['branch_ledger']
        self.assertTrue(any(item['target_xy'][0] < -.5 for item in ledger), ledger)


class ContinuousCourseTests(unittest.TestCase):
    def test_course_keeps_real_radius_and_intercepts_blind_fallback(self):
        from test_adaptive_recovery import course, observed_course
        base = course(observed_course(known_to=0.), fallback_motion=True,
            adaptive_radius_enabled=True, recover_enabled=True, reduced_robot_radius_m=.05)
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=Clock())
        decision = ex.update(Pose2D(0., 0., 0.), frame())
        self.assertFalse(base.course_config.adaptive_radius_enabled)
        self.assertFalse(base.course_config.recover_enabled)
        self.assertEqual(base.config.traversability.robot_radius_m, .25)
        self.assertFalse(decision.reason.startswith('course_fallback_'))
        self.assertEqual(base.grid.scan_count, 1)

    def test_course_stage_transition_keeps_scan_count_and_fixed_turn(self):
        from test_adaptive_recovery import course
        clock = Clock()
        base = course(fallback_motion=True, require_observed_turn_space=False)
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        ex.update(Pose2D(0., 0., 0.), frame())
        clock.t = 1.
        ex.update(Pose2D(1.6, -1.3, 0.), frame(101.))
        clock.t = 2.
        decision = ex.update(Pose2D(3.5, -2.5, 0.), frame(102.))
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(abs(decision.target_yaw_rad), math.pi)
        self.assertEqual(base.grid.scan_count, 3)
        self.assertEqual(ex.mission_metadata()['visited_count'], 1)

    def test_last_terminal_retains_fixed_half_turn_before_home(self):
        from test_adaptive_recovery import course
        clock = Clock()
        base = course(fallback_motion=True, require_observed_turn_space=False)
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        poses = [(0., 0., 0.), (1.6, -1.3, 0.), (3.5, -2.5, 0.),
                 (3.5, -2.5, math.pi), (1.6, -1.3, math.pi), (3.4, 1., 0.)]
        for index, pose in enumerate(poses):
            clock.t = index
            decision = ex.update(Pose2D(*pose), frame(100.+index))
        self.assertEqual(ex.mission_metadata()['visited_count'], 2)
        self.assertFalse(ex.mission_metadata()['continuous_returning_home'])
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(abs(decision.target_yaw_rad), math.pi)

    def test_stationary_takeover_preserves_latched_endpoint_turn_target(self):
        from test_adaptive_recovery import course
        clock = Clock()
        base = course(fallback_motion=True, require_observed_turn_space=False)
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False), clock=clock)
        for index, pose in enumerate(((0., 0., 0.), (1.6, -1.3, 0.), (3.5, -2.5, 0.))):
            clock.t = index
            first = ex.update(Pose2D(*pose), frame(100.+index))
        ex.set_control_active(False)
        clock.t = 10.
        during = ex.update(Pose2D(3.5, -2.5, .2), frame(110.))
        self.assertEqual(during.motion_mode, 'turn_in_place')
        self.assertEqual(during.target_yaw_rad, first.target_yaw_rad)
        ex.set_control_active(True)
        clock.t = 11.
        after = ex.update(Pose2D(3.5, -2.5, .2), frame(111.))
        self.assertEqual(after.target_yaw_rad, first.target_yaw_rad)
        self.assertEqual(after.motion_mode, 'turn_in_place')


if __name__ == '__main__':
    unittest.main()
