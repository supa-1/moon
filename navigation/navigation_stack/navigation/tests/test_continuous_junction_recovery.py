"""Mission recovery at observed side junctions; uses real grid route geometry.

The fixed grids isolate decision/state transitions. They do not claim that a
physical side opening is necessarily observed by the live sensor pipeline.
"""
import math
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock, frame
from test_continuous_forward_escape import ingest
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot, TraversabilityConfig
from navi_intent_ros.intent_core import IntentConfig, IntentEngine


def side_corridor():
    cells = np.full((81, 81), OCCUPIED, dtype=np.int8)
    cells[:, 33:48] = FREE  # x[-.375,.375], only a thin centre strip after inflation.
    return GridMapSnapshot(np.where(cells == FREE, .1, .9), np.ones(cells.shape, bool),
                           cells, .05, (-2.025, -2.025))


class JunctionRecoveryTests(unittest.TestCase):
    def make(self, value=None, entry=0.):
        value = side_corridor() if value is None else value
        base, clock = Base(value), Clock()
        base.config = replace(base.config, entry_distance_m=entry,
            map=replace(base.config.map, resolution_m=value.resolution_m),
            traversability=TraversabilityConfig(.25, .01))
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False), clock)
        pose = Pose2D(0., 0., 0.)
        ex._remember_pose(pose)
        ex._startup_complete = True
        ex._tick(100.)
        return ex, base, clock, pose

    def test_waiting_reselects_real_side_branch_before_local_recovery(self):
        ex, base, clock, pose = self.make()
        snapshot, mask = ex._layers()
        ex._add_branch('right', (0., -1.1), 'frontier')
        ex._phase = 'waiting'
        ex._phase_origin = (pose.x, pose.y, pose.yaw)
        with patch.object(ex, '_select_forward_recovery', wraps=ex._select_forward_recovery) as fallback:
            decision = ex._recover(pose, snapshot, mask)
        self.assertEqual(decision.reason, 'continuous_junction_route_align')
        self.assertEqual(ex._selected_id, 'right')
        self.assertLess(decision.target_yaw_rad, -math.pi/3)
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertIsNone(ex._phase)
        self.assertEqual(fallback.call_count, 0)
        self.assertEqual(ex.mission_metadata()['recovery_alternative_result'], 'mission_route_selected')

    def test_update_waiting_can_pick_new_side_branch_while_control_is_inactive(self):
        ex, base, clock, pose = self.make()
        ex.set_control_active(False)
        ex._phase = 'waiting'
        ex._phase_origin = (0., 0., 0.)
        ex._add_branch('right', (0., -1.1), 'frontier')
        # Isolate mission decisions from frontier extraction on this fixed map.
        with patch.object(ex, '_refresh_ledger'):
            decision = ex.update(pose, frame())
        self.assertFalse(decision.should_stop)
        self.assertEqual(ex._selected_id, 'right')
        self.assertEqual(ex._recovery_failure_count, 0)
        self.assertGreater(ex._planning_metrics['global_searches'], 0)

    def test_inactive_blocked_forward_recovery_releases_target_for_next_scan(self):
        ex, base, clock, pose = self.make()
        snapshot, mask = ex._layers()
        ex.set_control_active(False)
        ex._phase = 'forward'
        ex._phase_origin = (pose.x, pose.y, pose.yaw)
        ex._phase_since = ex._time
        ex._recovery_target = (0., 1.)
        ex._recovery_side_route = True
        ex._add_branch('other_side', (0., -1.1), 'frontier')
        candidate = ex._motion(pose, 'continuous_observed_side_recovery', (0., .8))
        blocked = ex._wait('continuous_turn_footprint_blocked')
        with patch.object(ex, '_reuse_route', return_value=candidate), \
                patch.object(ex, '_align_junction_route', return_value=blocked):
            first = ex._recover(pose, snapshot, mask)
        self.assertEqual(first.reason, 'continuous_turn_footprint_blocked')
        self.assertEqual(ex._phase, 'waiting')
        self.assertIsNone(ex._recovery_target)
        self.assertIsNone(ex._tracking_action)
        self.assertTrue(ex._recovery_point_failed((0., 1.)))
        self.assertEqual(ex._recovery_failure_count, 0)

        ex._last_sensor_stamp += .1
        second = ex._recover(pose, snapshot, mask)
        self.assertFalse(second.should_stop)
        self.assertEqual(ex._selected_id, 'other_side')
        self.assertIsNone(ex._phase)

    def test_inactive_recovery_keeps_transient_turn_recheck_transaction(self):
        ex, base, clock, pose = self.make()
        snapshot, mask = ex._layers()
        ex.set_control_active(False)
        ex._phase = 'forward'
        ex._phase_origin = (pose.x, pose.y, pose.yaw)
        ex._phase_since = ex._time
        ex._recovery_target = (0., 1.)
        ex._recovery_side_route = True
        candidate = ex._motion(pose, 'continuous_observed_side_recovery', (0., .8))
        rechecking = ex._wait('continuous_turn_footprint_rechecking')
        with patch.object(ex, '_reuse_route', return_value=candidate), \
                patch.object(ex, '_align_junction_route', return_value=rechecking):
            result = ex._recover(pose, snapshot, mask)
        self.assertEqual(result.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual(ex._phase, 'forward')
        self.assertEqual(ex._recovery_target, (0., 1.))
        self.assertFalse(ex._recovery_point_failed((0., 1.)))

    def test_mission_alignment_survives_handoff_and_thirty_degree_controller_threshold(self):
        ex, base, clock, pose = self.make()
        ex._phase, ex._phase_origin = 'waiting', (0., 0., 0.)
        ex._add_branch('right', (0., -1.1), 'frontier')
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
        with patch.object(ex, '_refresh_ledger'):
            pinned = None
            for index, yaw in enumerate((0., -1., -1.2, -math.pi/2)):
                clock.t = index*.1
                current = Pose2D(0., 0., yaw)
                stamp = 100.+clock.t
                decision = ex.update(current, frame(stamp))
                advice = ingest(engine, ex, decision, current, stamp, clock.t)
                self.assertTrue(advice['valid'])
                if index < 2:  # 90 and 32.7 degrees still require alignment.
                    self.assertEqual(decision.reason, 'continuous_junction_route_align')
                    self.assertEqual(advice['vx_mps'], 0.)
                    self.assertLess(advice['wz_rps'], 0.)
                else:  # A clear arc below 30 degrees advances immediately.
                    self.assertEqual(decision.motion_mode, 'track')
                    self.assertGreater(advice['vx_mps'], 0.)
                action = ex._tracking_action
                self.assertIsNotNone(action)
                if pinned is None:
                    pinned = action['waypoint']
                self.assertEqual(action['waypoint'], pinned)
                self.assertTrue(ex.mission_metadata()['route_revalidated'])
                self.assertEqual(ex.mission_metadata()['revalidation_stamp_s'], stamp)
                self.assertEqual(ex._selected_id, 'right')
        self.assertEqual(decision.reason, 'continuous_revisit_pending_branch')
        self.assertFalse(ex.mission_metadata()['junction_alignment_active'])
        self.assertEqual(ex._selected_id, 'right')

    def test_no_forward_target_still_selects_connected_side_route(self):
        ex, base, clock, pose = self.make()
        snapshot, mask = ex._layers()
        ex._phase_origin = (0., 0., 0.)
        ex._phase = 'waiting'
        decision = ex._recover(pose, snapshot, mask)
        self.assertEqual(decision.reason, 'continuous_observed_side_align')
        self.assertEqual(ex.mission_metadata()['recovery_route_kind'], 'observed_side_route')
        target = ex._recovery_target
        self.assertGreater(abs(target[1]), .3)
        self.assertGreaterEqual(target[0], -1.e-9)
        # Turning toward the selected real path keeps its target stable.
        yaw = math.copysign(.2, target[1])
        ex._time += .1
        decision = ex._recover(Pose2D(0., 0., yaw), snapshot, mask)
        self.assertEqual(ex._recovery_target, target)
        self.assertFalse(decision.should_stop)

    def test_side_route_is_fresh_and_controller_aligns_before_advancing(self):
        ex, base, clock, pose = self.make()
        ex._phase, ex._phase_origin = 'waiting', (0., 0., 0.)
        ex.set_control_active(False)
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
        with patch.object(ex, '_refresh_ledger'):
            for i in range(22):
                clock.t = float(i)
                decision = ex.update(pose, frame(100.+i))
                advice = ingest(engine, ex, decision, pose, 100.+i, float(i))
                self.assertTrue(advice['valid'])
                self.assertEqual(advice['vx_mps'], 0.)
                self.assertNotEqual(advice['wz_rps'], 0.)
                self.assertEqual(ex.mission_metadata()['global_plan_stamp_s'], 100.+i)

    def test_failed_branch_waypoint_is_quarantined_before_confirmed_other_side_switch(self):
        ex, base, clock, pose = self.make()
        snapshot, mask = ex._layers()
        ex._add_branch('right', (0., -1.1), 'frontier')
        ex._add_branch('left', (0., 1.1), 'frontier')
        first = ex._choose_pending(pose, snapshot, mask)
        failed_id = ex._selected_id
        ex._start_recovery(pose, snapshot, mask, False, first)
        result = ex._recover(pose, snapshot, mask)
        self.assertEqual(ex._selected_id, failed_id)
        self.assertTrue(ex._recovery_point_failed(first.waypoint_xy))
        if not result.should_stop:
            self.assertEqual(ex._phase, 'forward')
            self.assertFalse(ex._recovery_point_failed(ex._recovery_target))
        self.assertTrue(all(item['status'] == 'pending' for item in ex._ledger))
        # A real observed barrier leaves no same-side footprint-valid short
        # advance. The opposite passage remains reachable, but only a sustained
        # multi-scan blockage may release the selected branch obligation.
        cells = snapshot.classification.copy()
        blocked_y = -.35 if first.waypoint_xy[1] < 0. else .35
        cells[snapshot.world_to_cell((0., blocked_y))[0], :] = OCCUPIED
        base.grid.value = GridMapSnapshot(np.where(cells == FREE, .1, .9),
            np.ones(cells.shape, bool), cells, snapshot.resolution_m, snapshot.origin_xy)
        ex._cancel_recovery()
        snapshot, mask = ex._layers()
        for elapsed in (.1, 1., 3.3):
            ex._time = 1.+elapsed
            ex._last_sensor_stamp = 100.+elapsed
            result = ex._choose_pending(pose, snapshot, mask, avoid_failed=True)
        self.assertNotEqual(ex._selected_id, failed_id)
        self.assertLess(first.waypoint_xy[1]*result.waypoint_xy[1], 0.)
        failed = next(item for item in ex._ledger if item['id'] == failed_id)
        self.assertEqual(failed['status'], 'deferred')
        self.assertIsNone(failed['visited_s'])
        self.assertTrue(ex._recovery_point_failed(first.waypoint_xy))

    def test_entry_still_prevents_side_branch_and_side_recovery(self):
        ex, base, clock, pose = self.make(entry=.5)
        snapshot, mask = ex._layers()
        ex._add_branch('right', (0., -1.1), 'frontier')
        ex._phase, ex._phase_origin = 'waiting', (0., 0., 0.)
        decision = ex._recover(pose, snapshot, mask)
        self.assertTrue(decision.should_stop)
        self.assertIsNone(ex._selected_id)
        self.assertEqual(ex._recovery_alternative_result, 'entry_commitment_active')

    def test_explicit_return_keeps_home_priority_over_side_branch(self):
        ex, base, clock, pose = self.make()
        snapshot, mask = ex._layers()
        ex._home = (0., 1.1)
        ex._explicit_return = True
        ex._add_branch('right', (0., -1.1), 'frontier')
        ex._phase, ex._phase_origin = 'waiting', (0., 0., 0.)
        decision = ex._recover(pose, snapshot, mask)
        self.assertEqual(decision.reason, 'continuous_junction_route_align')
        self.assertGreater(decision.target_yaw_rad, math.pi/3)
        self.assertEqual(ex._route_cache['goal'], ex._home)
        self.assertIsNone(ex._selected_id)
        self.assertTrue(ex._explicit_return)

    def test_waiting_checks_mission_routes_at_bounded_cadence(self):
        ex, base, clock, pose = self.make(entry=.5)
        snapshot, mask = ex._layers()
        ex._phase, ex._phase_origin = 'waiting', (0., 0., 0.)
        for time in (1., 1.1, 1.2, 1.3, 1.4):
            ex._time = time
            self.assertTrue(ex._recover(pose, snapshot, mask).should_stop)
        self.assertEqual(ex._recovery_alternative_attempts, 1)
        ex._time = 1.5
        ex._recover(pose, snapshot, mask)
        self.assertEqual(ex._recovery_alternative_attempts, 2)

    def test_blocked_start_diagnostics_measure_square_distance_and_real_radius(self):
        ex, base, clock, pose = self.make()
        pose = Pose2D(.16, 0., math.pi/2)
        snapshot, mask, inflated = ex._layers(include_inflation=True)
        ex._observe_inputs(pose, frame(), snapshot, mask, base.output, inflated=inflated)
        diag = ex.mission_metadata()['input_diagnostics']
        self.assertFalse(diag['start_traversable'])
        self.assertAlmostEqual(diag['robot_radius_m'], .25)
        self.assertAlmostEqual(diag['safety_margin_m'], .01)
        self.assertAlmostEqual(diag['grid_inflation_radius_m'], .26+.05/math.sqrt(2.))
        self.assertAlmostEqual(diag['nearest_occupied_square_distance_m'], .375-.16)
        self.assertAlmostEqual(diag['nearest_occupied_world_xy'][0], .40)
        self.assertAlmostEqual(diag['nearest_occupied_body_xy'][1], -.24)
        self.assertEqual(diag['footprint_frame'], 'base_link')

    def test_same_course_half_turn_cannot_restart_after_its_absolute_timeout(self):
        from test_adaptive_recovery import course
        clock = Clock()
        base = course(fallback_motion=True, require_observed_turn_space=False)
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            turn_timeout_s=4.), clock)
        for i, point in enumerate(((0., 0., 0.), (1.6, -1.3, 0.), (3.5, -2.5, 0.))):
            clock.t = float(i)
            decision = ex.update(Pose2D(*point), frame(100.+i))
        self.assertEqual(decision.reason, 'turnaround_fixed_180')
        for t in (3., 6.2):
            clock.t = t
            ex.update(Pose2D(3.5, -2.5, 0.), frame(100.+t))
        for t in (7., 11.5, 12., 17., 22., 42., 62.):
            clock.t = t
            decision = ex.update(Pose2D(3.5, -2.5, 0.), frame(100.+t))
            self.assertTrue(decision.should_stop)
            self.assertEqual(ex.mission_metadata()['recovery_alternative_result'],
                'mission_action_already_failed_without_translation')
            self.assertAlmostEqual(abs(ex._failed_turn_yaw), math.pi)
        # Real translation can establish a new opportunity; yaw/time alone cannot.
        ex._remember_pose(Pose2D(3.41, -2.5, .3))
        self.assertIsNone(ex._failed_turn_yaw)


if __name__ == '__main__':
    unittest.main()
