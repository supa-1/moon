"""Current obstacle validation, complete mission memory and bounded hot path."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Clock
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.occupancy import OccupancyGridMap
from navi_intent_core.exploration.turn_return import TurnReturnExplorer
from navi_intent_core.exploration.types import ExplorerConfig, OccupancyMapConfig, LaserScan2D


def fixture(size=40.):
    config = ExplorerConfig(map=OccupancyMapConfig(size_x_m=size, size_y_m=size,
        resolution_m=.1, auto_expand=False), return_home_enabled=True,
        exit_detection_enabled=False)
    base = TurnReturnExplorer(config)
    grid = base.grid
    grid._log_odds.fill(4.)
    grid._observed.fill(True)
    row = grid.world_to_cell((0., 0.))[0]
    grid._log_odds[row-6:row+7, 2:-2] = -4.
    clock = Clock()
    explorer = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
        known_unvisited_routes_enabled=False, route_replan_s=10.,
        local_validation_size_m=4.), clock)
    explorer._last_refresh = 1.e6
    explorer._add_branch('far', (size/2.-1., .05), 'observed_frontier')
    explorer._selected_id = 'far'
    return explorer, clock


def scan(stamp):
    # Invalid rays add no occupancy evidence; a prefilled fixture isolates the
    # route cache while the production mapper still consumes exactly one scan.
    return LaserScan2D(np.full(12, np.nan), np.linspace(-math.pi, math.pi, 12), 4., stamp)


class PlanReuseTests(unittest.TestCase):
    def test_default_retry_cadence_does_not_expire_current_clear_route(self):
        explorer, clock = fixture()
        explorer.continuous_config = replace(explorer.continuous_config, route_replan_s=.5)
        explorer.update(Pose2D(0., .05, 0.), scan(100.))
        count = explorer._planning_metrics['global_searches']
        source = explorer.mission_metadata()['global_plan_stamp_s']
        for t in (.6, 1.2, 2., 4., 8., 9.9):
            clock.t = t
            result = explorer.update(Pose2D(.02*t, .05, 0.), scan(100.+t))
            self.assertEqual(result.motion_mode, 'track')
            self.assertEqual(explorer._planning_metrics['global_searches'], count)
            self.assertEqual(explorer.mission_metadata()['global_plan_stamp_s'], source)
            self.assertEqual(explorer.mission_metadata()['revalidation_stamp_s'], 100.+t)
        clock.t = 10.1
        explorer.update(Pose2D(.202, .05, 0.), scan(110.1))
        self.assertGreater(explorer._planning_metrics['global_searches'], count)
        self.assertEqual(explorer._planning_metrics['last_invalidation'], 'global_route_refresh')

    def test_reuse_has_original_source_and_current_obstacle_validation(self):
        explorer, clock = fixture()
        first = explorer.update(Pose2D(0., .05, 0.), scan(100.))
        self.assertEqual(first.motion_mode, 'track')
        source = explorer.mission_metadata()['global_plan_stamp_s']
        count = explorer._planning_metrics['global_searches']
        clock.t = .1
        second = explorer.update(Pose2D(.03, .05, 0.), scan(100.1))
        self.assertEqual(second.motion_mode, 'track')
        self.assertEqual(explorer._planning_metrics['global_searches'], count)
        self.assertEqual(explorer.mission_metadata()['global_plan_stamp_s'], source)
        self.assertEqual(explorer.mission_metadata()['revalidation_stamp_s'], 100.1)
        grid = explorer.grid
        wall = grid.world_to_cell((.6, .05))[1]
        grid._log_odds[:, wall] = 4.
        clock.t = .2
        blocked = explorer.update(Pose2D(.03, .05, 0.), scan(100.2))
        self.assertNotEqual(blocked.reason, 'continuous_revisit_pending_branch')
        self.assertGreater(explorer._planning_metrics['global_searches'], count)
        self.assertEqual(explorer._planning_metrics['last_invalidation'], 'current_local_obstacle')

    def test_fast_scan_path_does_not_snapshot_global_map(self):
        explorer, clock = fixture(80.)
        explorer.update(Pose2D(0., .05, 0.), scan(100.))
        with patch.object(explorer.grid, 'snapshot', side_effect=AssertionError('global snapshot')):
            for step in range(1, 5):
                clock.t = step*.1
                result = explorer.update(Pose2D(step*.02, .05, 0.), scan(100.+step*.1))
                self.assertEqual(result.motion_mode, 'track')
        self.assertEqual(explorer.grid.scan_count, 5)
        self.assertLess(explorer._planning_metrics['local_cells'], 5000)
        self.assertEqual(explorer._planning_metrics['global_layer_builds'], 1)
        self.assertEqual(len(explorer._ledger), 1)
        self.assertGreater(explorer._ledger[0]['target_xy'][0], 30.)

    def test_changed_goal_and_reset_never_reuse_previous_route(self):
        explorer, clock = fixture()
        explorer.update(Pose2D(0., .05, 0.), scan(100.))
        count = explorer._planning_metrics['global_searches']
        explorer._ledger[0]['target_xy'] = (-4., .05)
        clock.t = .1
        changed = explorer.update(Pose2D(0., .05, 0.), scan(100.1))
        self.assertEqual(changed.motion_mode, 'turn_in_place')
        self.assertGreater(abs(changed.target_yaw_rad), math.pi/2.)
        self.assertLess(explorer._route_cache['goal'][0], 0.)
        self.assertGreater(explorer._planning_metrics['global_searches'], count)
        self.assertEqual(explorer._planning_metrics['last_invalidation'], 'goal_changed')
        explorer.request_return_home()
        self.assertIsNone(explorer._route_cache)
        explorer.reset(Pose2D(1., 2., 0.))
        self.assertIsNone(explorer._route_cache)
        self.assertIsNone(explorer.mission_metadata()['global_plan_stamp_s'])
        self.assertEqual(explorer._ledger, [])

    def test_failed_global_route_retries_at_cadence_without_old_command(self):
        explorer, clock = fixture()
        explorer.grid._log_odds[:, explorer.grid.world_to_cell((1., 0.))[1]] = 4.
        explorer.update(Pose2D(0., .05, 0.), scan(100.))
        count = explorer._planning_metrics['global_searches']
        for i in range(1, 4):
            clock.t = i*.1
            result = explorer.update(Pose2D(0., .05, 0.), scan(100.+i*.1))
            self.assertNotEqual(result.reason, 'continuous_revisit_pending_branch')
        self.assertEqual(explorer._planning_metrics['global_searches'], count)
        # The safe local recovery owns its cache while the global route is blocked.
        self.assertGreaterEqual(explorer._planning_metrics['route_cache_hits'], 3)

    def test_summary_omits_ledger_but_checkpoint_metadata_retains_it(self):
        explorer, _ = fixture()
        summary, full = explorer.mission_metadata(False), explorer.mission_metadata()
        self.assertNotIn('branch_ledger', summary)
        self.assertEqual(summary['pending_count'], 1)
        self.assertEqual(full['branch_ledger'][0]['id'], 'far')
        full['branch_ledger'][0]['status'] = 'visited'
        self.assertEqual(explorer._ledger[0]['status'], 'pending')


class SnapshotScopeTests(unittest.TestCase):
    def test_same_scope_reuses_immutable_snapshot_and_scan_reset_invalidate(self):
        grid = OccupancyGridMap(OccupancyMapConfig(resolution_m=.1))
        with grid.snapshot_scope():
            first = grid.snapshot()
            self.assertIs(first, grid.snapshot())
            self.assertFalse(first.classification.flags.writeable)
            grid.update_scan(Pose2D(0., 0., 0.), scan(100.))
            self.assertIsNot(first, grid.snapshot())
        self.assertIsNot(grid.snapshot(), grid.snapshot())
        with grid.snapshot_scope():
            first = grid.snapshot()
            grid.reset()
            self.assertIsNot(first, grid.snapshot())

    def test_window_values_equal_full_snapshot_with_world_coordinates(self):
        grid = OccupancyGridMap(OccupancyMapConfig(size_x_m=40., size_y_m=40., resolution_m=.1))
        grid.update_scan(Pose2D(2., 1., .4), LaserScan2D(np.ones(20), np.linspace(-1., 1., 20), 5., 1.))
        full, local = grid.snapshot(), grid.snapshot_window((2., 1.), 4.)
        for row, column in ((0, 0), (10, 20), (39, 39)):
            point = local.cell_to_world((row, column))
            original = full.world_to_cell(point)
            self.assertEqual(local.classification[row, column], full.classification[original])
            self.assertEqual(local.probability[row, column], full.probability[original])


if __name__ == '__main__':
    unittest.main()
