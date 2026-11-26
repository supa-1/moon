"""Mission integration with real graph planning and intent computation.

Only sensor/map input and ROS transport are substituted. No robot is driven.
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration import (
    FREE, OCCUPIED, UNKNOWN, ExplorerConfig, GridMapSnapshot, OccupancyMapConfig,
    PlannerConfig, TraversabilityConfig, Pose2D, LaserScan2D)
from navi_intent_core.exploration.turn_return import TurnReturnExplorer
from navi_intent_core.exploration.planning import traversable_line_of_sight
from navi_intent_core.exploration.traversability import traversable_mask
from navi_intent_ros.intent_core import IntentEngine, Pose


def corridor(blocked=False, side_branch=False, rotation_unknown=False):
    cells = np.full((50, 140), OCCUPIED, dtype=np.int8)
    cells[20:30, 10:125] = FREE
    cells[20:30, :10] = UNKNOWN
    if blocked:
        cells[20:30, 75] = OCCUPIED
    if side_branch:
        cells[25:46, 111:121] = FREE
        cells[46:, 111:121] = UNKNOWN
    if rotation_unknown:
        cells[27, 117] = UNKNOWN
    return GridMapSnapshot(probability=np.where(cells == FREE, .1,
        np.where(cells == OCCUPIED, .9, .5)), observed=cells != UNKNOWN,
        classification=cells, resolution_m=.1, origin_xy=(-2., -2.5))


class InputMap:
    def __init__(self, snapshot):
        self.value = snapshot
        self.scan_count = 0

    def update_scan(self, pose, scan):
        self.scan_count += 1

    def snapshot(self):
        return self.value

    @property
    def known_fraction(self):
        return self.value.known_fraction


def scan(stamp, value=.8):
    # Dense finite front-wall observations. Static occupancy input is supplied
    # independently to isolate mission decisions from raycast convergence.
    return LaserScan2D(np.full(360, value),
        np.linspace(-math.pi, math.pi, 360, endpoint=False), 8., stamp)


def mission(snapshot=None, **kwargs):
    cfg = ExplorerConfig(
        map=OccupancyMapConfig(resolution_m=.1),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        planning_window_size_m=6., exit_detection_enabled=False,
        return_home_enabled=True, **kwargs)
    explorer = TurnReturnExplorer(cfg)
    explorer.grid = InputMap(snapshot if snapshot is not None else corridor())
    return explorer


def outbound(explorer):
    stamp = 100.
    for x in (0.05, 2.05, 4.05, 6.05, 8.05, 9.75):
        # Fixtures sample a pre-existing trip, not motion commanded by a test.
        explorer.update(Pose2D(x, .05, 0.), scan(stamp))
        stamp += 10.
    return stamp-10.


def confirm(explorer, stamp):
    for i in range(1, 33):
        decision = explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+i*.1))
        if explorer.mission_phase in ('turnaround', 'return_blocked'):
            return decision, stamp+i*.1
    raise AssertionError('did not enter turnaround')


def payload(explorer, decision, stamp):
    return dict(state=decision.state.value, reason=decision.reason,
        should_stop=decision.should_stop, waypoint_xy=decision.waypoint_xy,
        scan_stamp_s=stamp, global_frame='odom', base_frame='base_link',
        motion_mode=decision.motion_mode, target_yaw_rad=decision.target_yaw_rad,
        target_yaw_tolerance_rad=decision.target_yaw_tolerance_rad,
        turn_direction=decision.turn_direction, **explorer.mission_metadata())


class TurnReturnTests(unittest.TestCase):
    def test_confirm_turn_return_and_stop_at_home_closed_loop(self):
        explorer = mission()
        stamp = outbound(explorer)
        self.assertEqual(explorer.mission_phase, 'confirming_end')
        decision, stamp = confirm(explorer, stamp)
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertFalse(decision.should_stop)
        # Home lies well outside the old 6m planning window.
        self.assertAlmostEqual(decision.path_xy[-1, 0], .05)
        engine = IntentEngine()
        x, y, yaw = 9.75, .05, 0.
        phases = set()
        for step in range(1600):
            phases.add(explorer.mission_phase)
            engine.ingest(payload(explorer, decision, stamp), stamp)
            output = engine.sample(stamp, stamp, Pose(x, y, yaw, stamp))
            if explorer.mission_phase == 'home_reached':
                self.assertFalse(output['valid'])
                self.assertEqual(output['vx_mps'], 0.)
                self.assertEqual(output['wz_rps'], 0.)
                break
            self.assertTrue(output['valid'], output['planner_reason'])
            if explorer.mission_phase == 'turnaround':
                self.assertEqual(output['vx_mps'], 0.)
                self.assertEqual(output['motion_mode'], 'turn_in_place')
            v, w, dt = output['vx_mps'], output['wz_rps'], .1
            if abs(w) > 1e-12:
                x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
                y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
            else:
                x += v*dt*math.cos(yaw)
                y += v*dt*math.sin(yaw)
            yaw += w*dt
            stamp += dt
            decision = explorer.update(Pose2D(x, y, yaw), scan(stamp))
        else:
            self.fail('home not reached in the bounded closed-loop test')
        self.assertTrue({'turnaround', 'returning', 'home_reached'} <= phases)
        self.assertLessEqual(math.hypot(x-.05, y-.05), .25)
        before = explorer.grid.scan_count
        explorer.update(Pose2D(x, y, yaw), scan(stamp+.1))
        self.assertEqual(explorer.grid.scan_count, before+1)

    def test_single_blocked_frame_unknown_scan_and_gap_do_not_confirm(self):
        explorer = mission()
        stamp = outbound(explorer)
        self.assertEqual(explorer.mission_phase, 'confirming_end')
        explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+.1, float('nan')))
        self.assertEqual(explorer.mission_phase, 'exploring')
        for i in range(1, 21):
            explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+.1+i*.1))
        self.assertEqual(explorer.mission_phase, 'confirming_end')
        # A 1s data outage resets the 3s confirmation clock.
        explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+3.2))
        self.assertEqual(explorer.mission_metadata()['dead_end_evidence_s'], 0.)
        duplicate = explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+3.2))
        self.assertTrue(duplicate.should_stop)
        self.assertEqual(duplicate.reason, 'mission_scan_time_not_advancing')

    def test_side_bend_is_explored_not_classified_as_dead_end(self):
        explorer = mission(corridor(side_branch=True))
        stamp = outbound(explorer)
        for i in range(1, 41):
            decision = explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+i*.1))
        self.assertEqual(explorer.mission_phase, 'exploring')
        self.assertFalse(decision.should_stop)
        self.assertGreater(decision.waypoint_xy[1], .05)

    def test_blocked_return_route_stops_then_recovers_without_map_reset(self):
        explorer = mission()
        stamp = outbound(explorer)
        _, stamp = confirm(explorer, stamp)
        # Simulate having completed the turn using measured localization.
        explorer.update(Pose2D(9.75, .05, math.pi), scan(stamp+.1))
        self.assertEqual(explorer.mission_phase, 'returning')
        original_grid = explorer.grid
        explorer.grid.value = corridor(blocked=True)
        decision = explorer.update(Pose2D(9.75, .05, math.pi), scan(stamp+.2))
        self.assertEqual(explorer.mission_phase, 'return_blocked')
        self.assertTrue(decision.should_stop)
        self.assertIsNone(decision.waypoint_xy)
        explorer.grid.value = corridor()
        decision = explorer.update(Pose2D(9.75, .05, math.pi), scan(stamp+.3))
        self.assertEqual(explorer.mission_phase, 'returning')
        self.assertFalse(decision.should_stop)
        self.assertIs(explorer.grid, original_grid)

    def test_unknown_rotation_clearance_does_not_request_a_turn(self):
        explorer = mission()
        stamp = outbound(explorer)
        explorer.grid.value = corridor(rotation_unknown=True)
        decision, _ = confirm(explorer, stamp)
        self.assertEqual(explorer.mission_phase, 'return_blocked')
        self.assertEqual(decision.reason, 'turnaround_space_not_known_free')
        self.assertTrue(decision.should_stop)

    def test_external_stop_overrides_turnaround_and_keeps_mapping(self):
        explorer = mission()
        stamp = outbound(explorer)
        _, stamp = confirm(explorer, stamp)
        explorer.request_stop('operator_stop')
        before = explorer.grid.scan_count
        result = explorer.update(Pose2D(9.75, .05, 0.), scan(stamp+.1))
        self.assertEqual(explorer.mission_phase, 'stopped')
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'external_stop:operator_stop')
        self.assertEqual(explorer.grid.scan_count, before+1)

    def test_return_turn_uses_first_leg_of_bent_route_not_home_bearing(self):
        cells = np.full((55, 50), OCCUPIED, dtype=np.int8)
        cells[5:15, 5:40] = FREE
        cells[5:45, 30:40] = FREE
        snapshot = GridMapSnapshot(probability=np.where(cells == FREE, .1, .9),
            observed=np.ones(cells.shape, dtype=bool), classification=cells,
            resolution_m=.1, origin_xy=(0., 0.))
        explorer = mission(snapshot)
        for stamp, pose in ((100., Pose2D(1.05, 1.05, 0.)),
                            (110., Pose2D(3.55, 1.05, 0.)),
                            (120., Pose2D(3.55, 4.05, math.pi/2))):
            explorer.update(pose, scan(stamp))
        for i in range(1, 32):
            result = explorer.update(pose, scan(120.+i*.1))
        self.assertEqual(result.motion_mode, 'turn_in_place')
        mask = traversable_mask(snapshot, explorer.config.traversability)
        start = snapshot.world_to_cell((pose.x, pose.y))
        self.assertFalse(traversable_line_of_sight(mask, start,
                         snapshot.world_to_cell(explorer.home_xy)))
        self.assertTrue(traversable_line_of_sight(mask, start,
                        snapshot.world_to_cell(result.waypoint_xy)))
        self.assertAlmostEqual(result.target_yaw_rad, math.atan2(
            result.waypoint_xy[1]-pose.y, result.waypoint_xy[0]-pose.x))
        home_bearing = math.atan2(explorer.home_xy[1]-pose.y, explorer.home_xy[0]-pose.x)
        self.assertGreater(abs(result.target_yaw_rad-home_bearing), .02)
        self.assertGreater(len(result.path_xy), 30)
        self.assertLess(result.waypoint_xy[1], pose.y)
        self.assertAlmostEqual(result.path_xy[-1, 0], 1.05)

    def test_collection_displacement_replans_from_latest_position(self):
        explorer = mission()
        stamp = outbound(explorer)
        _, stamp = confirm(explorer, stamp)
        # External collection has moved the robot down the same known corridor.
        result = explorer.update(Pose2D(5.05, .15, math.pi), scan(stamp+10.))
        self.assertFalse(result.should_stop)
        self.assertLess(result.waypoint_xy[0], 5.05)
        self.assertLess(math.hypot(result.waypoint_xy[0]-5.05,
                                   result.waypoint_xy[1]-.15), .65)
        self.assertEqual(explorer.home_xy, (.05, .05))

    def test_short_cave_can_return_before_entry_distance_is_reached(self):
        explorer = mission(entry_distance_m=20.)
        stamp = outbound(explorer)
        decision, _ = confirm(explorer, stamp)
        self.assertEqual(decision.motion_mode, 'turn_in_place')
        self.assertFalse(explorer.entry_gate.active)

    def test_pause_and_yaw_change_alone_do_not_set_a_dead_end_at_home(self):
        explorer = mission()
        for i in range(50):
            explorer.update(Pose2D(.05, .05, i*.05), scan(100.+i*.1))
        self.assertEqual(explorer.home_xy, (.05, .05))
        self.assertEqual(explorer.mission_phase, 'exploring')
        self.assertEqual(len(explorer._trail), 1)


class TurnIntentTests(unittest.TestCase):
    def setUp(self):
        self.engine = IntentEngine()
        self.data = dict(state='track', reason='turnaround_to_return_path',
            should_stop=False, waypoint_xy=[-1., 0.], scan_stamp_s=100.,
            global_frame='odom', base_frame='base_link', motion_mode='turn_in_place',
            target_yaw_rad=math.pi, target_yaw_tolerance_rad=math.radians(15.),
            turn_direction=1, mission_phase='turnaround')

    def output(self, yaw=0., now=100.1):
        self.engine.ingest(self.data, now)
        return self.engine.sample(now, now, Pose(0., 0., yaw, now))

    def test_pure_rotation_until_planner_switches_to_tracking(self):
        for yaw in (0., .001, -.001, math.pi-.1, math.pi):
            out = self.output(yaw)
            self.assertTrue(out['valid'])
            self.assertEqual(out['vx_mps'], 0.)
            self.assertEqual(out['vy_mps'], 0.)
            if abs(yaw) < .01:
                self.assertGreater(out['wz_rps'], 0.)
        self.assertEqual(out['wz_rps'], 0.)
        self.assertEqual(out['reason'], 'turnaround_aligned')

    def test_invalid_stale_or_paused_turn_always_outputs_zero(self):
        for key, value in (('target_yaw_rad', float('nan')),
                           ('target_yaw_tolerance_rad', -1), ('turn_direction', True),
                           ('motion_mode', 'unexpected')):
            original = dict(self.data)
            self.data[key] = value
            out = self.output()
            self.assertFalse(out['valid'])
            self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))
            json.dumps(out, allow_nan=False)
            self.data = original
        self.assertFalse(self.output(now=103.)['valid'])
        self.engine.paused = True
        self.data['scan_stamp_s'] = 104.
        out = self.output(now=104.)
        self.assertFalse(out['valid'])
        self.assertEqual(out['wz_rps'], 0.)


if __name__ == '__main__':
    unittest.main()
