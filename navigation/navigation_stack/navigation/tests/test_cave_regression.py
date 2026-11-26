"""Entry mission and closed-loop guidance regressions, without hardware/ROS."""
import math
import ast
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
sys.path.insert(0, str(ROOT / 'tools'))
from compare_tracking import simulate
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose
from navi_intent_core.exploration import (
    FREE, OCCUPIED, UNKNOWN, ExplorerConfig, FrontierExplorer, GridMapSnapshot,
    OccupancyMapConfig, PlannerConfig, TraversabilityConfig, Pose2D, LaserScan2D,
)
from navi_intent_core.exploration.entry_gate import EntryGate
from navi_intent_core.exploration.turn_return import TurnReturnExplorer


class TrackingRegressionTests(unittest.TestCase):
    def test_nearby_curved_target_does_not_need_meter_scale_turn(self):
        for angle in (45, -45, 70, -70, 120, -120, 180):
            with self.subTest(angle=angle):
                result = simulate(angle)
                self.assertIsNotNone(result['capture_011m_s'])
                self.assertLess(result['capture_011m_s'], 45.)
                self.assertLessEqual(result['max_distance_to_goal_m'], .451)
                self.assertLess(result['travel_m'], .65)

    def test_close_45_degree_target_uses_requested_turn_radius(self):
        result = simulate(45)
        v, w = result['initial']['vx_mps'], result['initial']['wz_rps']
        self.assertAlmostEqual(v/w, .45/(2*math.sin(math.pi/4)))
        self.assertLess(v, .04)
        self.assertEqual(w, .1)

    def test_alignment_hysteresis_and_invalid_zero(self):
        engine = IntentEngine()
        for step, (degrees, rotate) in enumerate(((70, True), (59, True),
                                                  (31, True), (29, False), (40, False))):
            now = 100.+step*.1
            angle = math.radians(degrees)
            engine.ingest(dict(state='track', should_stop=False, scan_stamp_s=now,
                               global_frame='odom', base_frame='base_link',
                               waypoint_xy=[math.cos(angle), math.sin(angle)]), now)
            out = engine.sample(now, now, Pose(0., 0., 0., now))
            self.assertEqual(out['vx_mps'] == 0., rotate)
        engine.reject('malformed')
        out = engine.sample(101., 101., Pose(0., 0., 0., 101.))
        self.assertFalse(out['valid'])
        self.assertEqual((out['vx_mps'], out['wz_rps']), (0., 0.))

    def test_turn_threshold_validation(self):
        # Enter thresholds up to (but excluding) 180° are valid since the
        # near-perpendicular stall fix; 180 itself is not.
        for kwargs in ({'turn_in_place_enter_deg': 180}, {'turn_in_place_exit_deg': 60},
                       {'turn_in_place_exit_deg': float('nan')}):
            with self.assertRaises(ValueError):
                IntentConfig(**kwargs)


def cave_map(blocked=False):
    """Wide outside apron on the left, 1m wide cave on the right."""
    cells = np.full((70, 90), OCCUPIED, dtype=np.int8)
    cells[5:65, 5:35] = FREE
    cells[5:65, :5] = UNKNOWN
    cells[30:40, 35:78] = FREE
    cells[30:40, 78:] = UNKNOWN
    if blocked:
        cells[30:40, 43:46] = OCCUPIED
    return GridMapSnapshot(
        probability=np.where(cells == FREE, .1, np.where(cells == OCCUPIED, .9, .5)),
        observed=cells != UNKNOWN, classification=cells,
        resolution_m=.1, origin_xy=(-3.5, -3.5))


class SnapshotGrid:
    """Supply deterministic mapped geometry; planner itself is not mocked."""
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


def explorer_for(snapshot, entry_distance=2.):
    explorer = FrontierExplorer(ExplorerConfig(
        map=OccupancyMapConfig(resolution_m=.1),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
                              minimum_waypoint_distance_m=.25, replan_interval_updates=1),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        exit_detection_enabled=False, entry_distance_m=entry_distance,
    ))
    explorer.grid = SnapshotGrid(snapshot)
    return explorer


class EntryRegressionTests(unittest.TestCase):
    def test_open_apron_does_not_beat_forward_cave(self):
        explorer = explorer_for(cave_map())
        decision = explorer.update(Pose2D(.05, .05, 0.), None)
        self.assertFalse(decision.should_stop)
        self.assertGreater(decision.waypoint_xy[0], .25)
        self.assertGreater(decision.path_xy[-1, 0], 4.)
        self.assertTrue(np.all(decision.path_xy[:, 0] >= -.1))
        # Turning in place (or collection controlling orientation) cannot
        # turn the entrance preference around to face the outside apron.
        decision = explorer.update(Pose2D(.05, .05, math.pi), None)
        self.assertGreater(decision.path_xy[-1, 0], 4.)
        self.assertAlmostEqual(explorer.entry_gate.yaw, 0.)

    def test_blocked_cave_waits_then_recovers_without_exploring_outside(self):
        explorer = explorer_for(cave_map(blocked=True))
        decision = explorer.update(Pose2D(.05, .05, 0.), None)
        self.assertTrue(decision.should_stop)
        self.assertEqual(decision.reason, 'entry_waiting_for_forward_frontier')
        self.assertIsNone(decision.waypoint_xy)
        explorer.grid.value = cave_map()
        decision = explorer.update(Pose2D(.05, .05, 0.), None)
        self.assertFalse(decision.should_stop)
        self.assertGreater(decision.path_xy[-1, 0], 4.)
        self.assertEqual(explorer.grid.scan_count, 2)

    def test_gate_clips_a_connected_frontier_before_clustering(self):
        # A single rectangular free/unknown boundary surrounds the start.
        # Filtering a cluster representative alone could drop the entire ring.
        cells = np.full((40, 40), UNKNOWN, dtype=np.int8)
        cells[5:35, 5:35] = FREE
        snap = GridMapSnapshot(probability=np.where(cells == FREE, .1, .5),
            observed=cells != UNKNOWN, classification=cells, resolution_m=.1,
            origin_xy=(-2., -2.))
        explorer = explorer_for(snap)
        decision = explorer.update(Pose2D(.05, .05, 0.), None)
        self.assertFalse(decision.should_stop)
        self.assertGreater(decision.path_xy[-1, 0], 1.)

    def test_progress_is_localized_displacement_and_release_is_latched(self):
        gate = EntryGate(2., 60.)
        gate.update(Pose2D(5., 3., math.pi/2))
        for _ in range(50):
            gate.update(Pose2D(5., 3., -math.pi/2))
        self.assertTrue(gate.active)
        self.assertAlmostEqual(gate.progress_m, 0.)
        gate.update(Pose2D(7., 3., 0.))  # sideways does not count as entry
        self.assertTrue(gate.active)
        gate.update(Pose2D(5., 5.1, 0.))
        self.assertFalse(gate.active)
        self.assertTrue(gate.released)
        gate.update(Pose2D(5., 3., 0.))
        self.assertFalse(gate.active)
        gate.reset()
        gate.update(Pose2D(0., 0., 0.))
        self.assertTrue(gate.active)

    def test_rotated_initial_heading_selects_same_cave_in_world_axes(self):
        original = cave_map()
        # Coordinate rotation +90 degrees: old columns become new rows.
        cells = np.rot90(original.classification, k=-1)
        snap = GridMapSnapshot(probability=np.where(cells == FREE, .1,
                    np.where(cells == OCCUPIED, .9, .5)),
            observed=cells != UNKNOWN, classification=cells, resolution_m=.1,
            origin_xy=(-3.5, -3.5))
        explorer = explorer_for(snap)
        decision = explorer.update(Pose2D(-.05, .05, math.pi/2), None)
        self.assertFalse(decision.should_stop)
        self.assertGreater(decision.path_xy[-1, 1], 4.)

    def test_completion_stops_navigation_but_scan_mapping_continues(self):
        explorer = FrontierExplorer(ExplorerConfig(exit_detection_enabled=False))
        angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
        scan = LaserScan2D(np.full(360, 2.), angles, 4., stamp_s=100.)
        explorer.request_stop('test')
        before = explorer.grid.scan_count
        decision = explorer.update(Pose2D(0., 0., 0.), scan)
        self.assertEqual(explorer.grid.scan_count, before+1)
        self.assertGreater(explorer.grid.known_fraction, 0.)
        self.assertTrue(decision.should_stop)
        self.assertIsNone(decision.waypoint_xy)

    def test_release_allows_a_bend_and_reset_relatches_heading(self):
        explorer = explorer_for(cave_map())
        explorer.update(Pose2D(.05, .05, 0.), None)
        explorer.update(Pose2D(2.1, .05, 0.), None)
        self.assertTrue(explorer.entry_gate.released)
        travel, target = explorer.entry_gate.masks(cave_map(), Pose2D(2.1, .05, 0.))
        self.assertTrue(np.all(travel))
        self.assertTrue(np.all(target))
        # Exercise the public explorer reset with a real map.
        real = FrontierExplorer(ExplorerConfig(entry_distance_m=2.))
        real.reset(Pose2D(1., 2., math.pi/2))
        self.assertTrue(real.entry_gate.active)
        self.assertAlmostEqual(real.entry_gate.yaw, math.pi/2)


class ParameterWiringTests(unittest.TestCase):
    def test_declared_ros_parameters_reach_real_explorer(self):
        # Execute the shipped adapter's actual methods with parameter storage
        # substituted for ROS. Catch a declared-but-never-forwarded parameter.
        source = ROOT / 'src/navi_intent_ros/navi_intent_ros/exploration_node.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        names = {'_declare_parameters', '_load_parameters', '_reset_core'}
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
        namespace = dict(math=math, Any=Any, replace=replace)
        exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), 'exec'), namespace)
        params = {}
        adapter = SimpleNamespace(
            declare_parameter=lambda key, value: params.setdefault(key, value),
            get_parameter=lambda key: SimpleNamespace(value=params[key]),
            _explorer_config_type=ExplorerConfig, _explorer_type=TurnReturnExplorer)
        namespace['_declare_parameters'](adapter)
        for key, value in dict(entry_distance_m=2., entry_half_angle_deg=55.,
                               entry_heading_weight=1.8, return_home_enabled=True,
                               planner_prefer_forward_routes=True, planner_forward_route_slack_deg=15.,
                               dead_end_confirmation_s=4., turnaround_tolerance_deg=12.,
                               turnaround_fixed_180=True, resume_unexplored_branches=True,
                               branch_junction_tolerance_m=.35).items():
            self.assertIn(key, params)
            params[key] = value
        namespace['_load_parameters'](adapter)
        namespace['_reset_core'](adapter)
        cfg = adapter._explorer.config
        self.assertEqual((cfg.entry_distance_m, cfg.entry_half_angle_deg,
                          cfg.entry_heading_weight), (2., 55., 1.8))
        self.assertTrue(adapter._explorer.config.return_home_enabled)
        self.assertEqual(cfg.dead_end_confirmation_s, 4.)
        self.assertEqual(cfg.turnaround_tolerance_deg, 12.)
        self.assertEqual(cfg.return_replan_period_s, adapter._planning_period_s)
        self.assertTrue(cfg.turnaround_fixed_180)
        self.assertTrue(cfg.resume_unexplored_branches)
        self.assertEqual(cfg.branch_junction_tolerance_m, .35)
        self.assertTrue(cfg.planner.prefer_forward_routes)
        self.assertEqual(cfg.planner.forward_route_slack_deg, 15.)
        params['entry_half_angle_deg'] = 90.
        namespace['_load_parameters'](adapter)
        with self.assertRaises(ValueError):
            namespace['_reset_core'](adapter)


if __name__ == '__main__':
    unittest.main()
