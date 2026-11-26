"""The November 5 return-to-junction failure, without assuming unseen map data.

Synthetic maps exercise the observed state-machine failure. They are not a
replay of the field occupancy grid, which was not included in debug.jsonl.
"""
import math
import unittest
from dataclasses import replace

import numpy as np

from test_continuous_mission import (Base, Clock, ContinuousConfig, ContinuousExplorer,
    FREE, OCCUPIED, Pose2D, LaserScan2D, snapshot)
from test_continuous_forward_escape import ingest
from navi_intent_ros.intent_core import IntentConfig, IntentEngine


class JunctionReturnRegressionTests(unittest.TestCase):
    def make(self):
        cells = np.full((70, 90), FREE, dtype=np.int8)
        base, clock = Base(snapshot(cells)), Clock()
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False, route_replan_s=.5), clock)
        ex._entry_gate.released = True
        ex._last_refresh = 1.e6
        ex._last_sensor_stamp = 100.
        return ex, base, clock, cells

    def step(self, ex, clock, pose, t):
        clock.t = t
        scan = LaserScan2D(np.full(30, np.nan), np.linspace(-math.pi, math.pi, 30), 8., 100.+t)
        return ex.update(pose, scan)

    def test_clear_ordinary_bend_tracks_continuously_without_extra_alignment(self):
        ex, base, clock, cells = self.make()
        pose = Pose2D(1.05, .05, 0.)
        target = (pose.x+.4*math.cos(math.radians(35.)),
                  pose.y+.4*math.sin(math.radians(35.)))
        ex._route_cache = dict(goal=(3., 2.), reason='continuous_revisit_pending_branch',
                              source_stamp=100.)
        value, mask = ex._layers()
        raw = ex._motion(pose, 'continuous_revisit_pending_branch', waypoint=target)
        result = ex._finish(ex._guard_tracking_route(pose, raw, value, mask))
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
        intent = ingest(engine, ex, result, pose, 100., 0.)
        self.assertTrue(intent['valid'])
        self.assertGreater(intent['vx_mps'], 0.)
        self.assertGreater(intent['wz_rps'], 0.)
        self.assertEqual(result.reason, 'continuous_revisit_pending_branch')
        self.assertEqual(result.motion_mode, 'track')
        self.assertIsNone(ex._tracking_action)

        # This prescribed pose sequence isolates the command handoff; it is
        # not a simulated physical robot. Every clear frame keeps translating,
        # including the old five-degree and 0.2-second settle boundaries.
        for t, yaw in ((.1, 25.), (.2, 32.), (.4, 35.)):
            current = replace(pose, yaw=math.radians(yaw))
            ex._last_sensor_stamp = 100.+t
            result = ex._finish(ex._guard_tracking_route(current, raw, value, mask))
            intent = ingest(engine, ex, result, current, 100.+t, t)
            self.assertTrue(intent['valid'])
            self.assertEqual(result.motion_mode, 'track')
            self.assertGreater(intent['vx_mps'], 0.)
            self.assertIsNone(result.target_yaw_rad)
            self.assertEqual(ex.mission_metadata(False)['revalidation_stamp_s'], 100.+t)
            self.assertIsNone(ex._tracking_action)

    def test_rear_route_is_explicit_turn_and_no_fixed_left_right_sweep(self):
        ex, base, clock, cells = self.make()
        pose = Pose2D(1.05, .05, 0.)
        target = (.75, -.10)
        value, mask = ex._layers()
        raw = ex._motion(pose, 'continuous_returning_home', waypoint=target)
        result = ex._guard_tracking_route(pose, raw, value, mask)
        self.assertEqual(result.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(result.target_yaw_rad, math.atan2(-.15, -.30))
        self.assertIsNone(ex._phase)

    def test_current_occupied_pose_cannot_be_reclassified_by_alignment(self):
        ex, base, clock, cells = self.make()
        pose = Pose2D(1.05, .05, 0.)
        cell = base.grid.value.world_to_cell((pose.x, pose.y))
        cells[cell] = OCCUPIED
        base.grid.value = snapshot(cells)
        value, mask = ex._layers()
        raw = ex._motion(pose, 'continuous_revisit_pending_branch', waypoint=(1.1, .4))
        result = ex._guard_tracking_route(pose, raw, value, mask)
        self.assertTrue(result.should_stop)
        self.assertEqual(base.grid.value.classification[cell], OCCUPIED)

    def test_waiting_at_blocked_start_advances_evidence_then_releases_commitment(self):
        ex, base, clock, cells = self.make()
        pose = Pose2D(1.05, .05, 0.)
        ex._add_branch('right_remaining', (3.05, .05), 'observed_unvisited_route')
        ex._add_branch('left_branch', (1.05, 2.05), 'observed_unvisited_route')
        ex._selected_id = 'right_remaining'
        self.step(ex, clock, pose, 0.)
        self.assertEqual(ex._branch_commitment['id'], 'right_remaining')
        # The branch route is now blocked at the actual start. This used to
        # leave blocked_scans=1 for the entire waiting episode.
        cells[:, 30] = OCCUPIED
        start = base.grid.value.world_to_cell((pose.x, pose.y))
        cells[start] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._phase = 'waiting'
        ex._phase_origin = (pose.x, pose.y, pose.yaw)
        ex.set_control_active(False)
        for t, count in ((.1, 1), (1., 2), (2., 3)):
            result = self.step(ex, clock, pose, t)
            self.assertTrue(result.should_stop)
            self.assertEqual(ex._branch_commitment['blocked_scans'], count)
            self.assertEqual(ex._ledger[0]['status'], 'pending')
        result = self.step(ex, clock, pose, 3.2)
        self.assertTrue(result.should_stop)  # occupancy is not bypassed
        self.assertIsNone(ex._branch_commitment)
        old = ex._ledger[0]
        self.assertEqual(old['status'], 'deferred')
        self.assertTrue(old['blocked_branch_obligation'])
        self.assertIsNone(old['visited_s'])
        self.assertIn(old, ex._unresolved())
        self.assertEqual(ex.mission_metadata()['branch_switch']['switch_reason'],
                         'confirmed_blockage_deferred')

        # Only after a current observation makes the start traversable may
        # planning select the reachable other branch; the wall remains.
        cells[start] = FREE
        base.grid.value = snapshot(cells)
        result = self.step(ex, clock, pose, 4.)
        self.assertFalse(result.should_stop)
        self.assertEqual(ex._selected_id, 'left_branch')
        self.assertEqual(result.motion_mode, 'turn_in_place')
        self.assertGreater(result.target_yaw_rad, 0.)
        self.assertIsNone(old['visited_s'])

    def test_waiting_replays_or_backward_stamps_cannot_confirm_blockage(self):
        ex, base, clock, cells = self.make()
        pose = Pose2D(1.05, .05, 0.)
        ex._add_branch('right_remaining', (3.05, .05), 'observed_unvisited_route')
        self.step(ex, clock, pose, 0.)
        cells[base.grid.value.world_to_cell((pose.x, pose.y))] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex._phase = 'waiting'
        value, mask = ex._layers()
        ex._observe_blocked_recovery_start(pose, value, mask)
        for stamp in (100., 99., 100.):
            ex._last_sensor_stamp, ex._time = stamp, ex._time+10.
            ex._observe_blocked_recovery_start(pose, value, mask)
        self.assertEqual(ex._branch_commitment['blocked_scans'], 1)
        self.assertEqual(ex._ledger[0]['status'], 'pending')

    def test_clear_start_does_not_defer_a_branch_just_because_execution_is_paused(self):
        ex, base, clock, cells = self.make()
        pose = Pose2D(1.05, .05, 0.)
        ex._add_branch('right_remaining', (3.05, .05), 'observed_unvisited_route')
        self.step(ex, clock, pose, 0.)
        ex._phase = 'waiting'
        value, mask = ex._layers()
        for t in range(5):
            ex._time, ex._last_sensor_stamp = 10.+t, 110.+t
            ex._observe_blocked_recovery_start(pose, value, mask)
        self.assertIsNone(ex._branch_commitment['blocked_since_s'])
        self.assertEqual(ex._ledger[0]['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
