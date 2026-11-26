"""One-search entrance evidence retains all old nonrear branch obligations."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock
from navi_intent_core.exploration import continuous_mission as cm
from navi_intent_core.exploration.planning import astar_path, dijkstra_grid
from navi_intent_core.exploration.entrance_departure import (
    shortest_path_departure_flags, REAR_DEPARTURE)
from navi_intent_core.exploration.types import FREE, OCCUPIED, GridMapSnapshot


def reference(explorer, point, snapshot, mask):
    """Frozen old definition; no component proof or shared shortest-path tree."""
    home, yaw = explorer._home, explorer._initial_yaw
    if ((point[0]-home[0])*math.cos(yaw)+(point[1]-home[1])*math.sin(yaw)) >= -.5:
        return False
    start = snapshot.world_to_cell(explorer.last_pose_xy_yaw[:2])
    goal = snapshot.world_to_cell(point)
    if start is None or goal is None or not mask[start] or not mask[goal]:
        return False
    path = astar_path(mask, start, goal, snapshot.resolution_m)
    if not len(path):
        return False
    points = cm.path_to_world(snapshot, path)
    nearby = np.flatnonzero(np.linalg.norm(points-np.asarray(home), axis=1) <= .5)
    if not len(nearby) or nearby[-1]+1 >= len(points):
        return False
    departure = points[nearby[-1]+1]-np.asarray(home)
    return abs(cm.angle_error(math.atan2(departure[1], departure[0]), yaw)) >= math.radians(120.)


def setup(mask, start, home=(0., 0.), yaw=0., resolution=.1, origin=None):
    if origin is None:
        origin = (-mask.shape[1]*resolution/2, -mask.shape[0]*resolution/2)
    cells = np.where(mask, FREE, OCCUPIED).astype(np.int8)
    snapshot = GridMapSnapshot(np.where(mask, .1, .9), np.ones(mask.shape, bool),
        cells, resolution, origin)
    explorer = cm.ContinuousExplorer(Base(snapshot), clock=Clock())
    explorer._home, explorer._initial_yaw = home, yaw
    explorer.last_pose_xy_yaw = (*snapshot.cell_to_world(start), 0.)
    explorer._planning_metrics.update(ledger_entrance_queries=0, ledger_entrance_s=0.,
        ledger_entrance_build_s=0., ledger_entrance_proofs=0,
        ledger_entrance_astar_calls=0, ledger_entrance_component_cells=0)
    distances, _ = dijkstra_grid(mask, start, resolution)
    context = dict(snapshot=snapshot, mask=mask, start=start, home=tuple(home),
        initial_yaw=yaw, pose=tuple(explorer.last_pose_xy_yaw),
        distances=distances, departure_flags=None, results={})
    return explorer, snapshot, context


class EntranceDepartureIntegrationTests(unittest.TestCase):
    def compare_goals(self, mask, start, **kwargs):
        ex, snapshot, context = setup(mask, start, **kwargs)
        for goal in np.ndindex(mask.shape):
            point = snapshot.cell_to_world(goal)
            actual = ex._leaves_home_backwards(point, snapshot, mask, context=context)
            # Combining equal shortest paths may retain an ambiguous branch;
            # it must never newly exclude a route the old A* kept eligible.
            if actual:
                self.assertTrue(reference(ex, point, snapshot, mask), (start, goal, kwargs))
        return ex, snapshot, context

    def test_exhaustive_goals_on_random_disconnected_and_loop_maps(self):
        rng = np.random.default_rng(20261103)
        for density in (.35, .7, 1.):
            for yaw in (0., .7, math.pi):
                mask = rng.random((15, 21)) < density
                for start in ((7, 10), (7, 18), (1, 1)):
                    mask[start] = True
                    self.compare_goals(mask, start, yaw=yaw)

    def test_rear_component_proves_all_rear_goals_without_astar(self):
        mask = np.zeros((15, 25), bool)
        mask[7, :] = True
        ex, snapshot, ctx = setup(mask, (7, 22))
        point = snapshot.cell_to_world((7, 1))
        self.assertTrue(reference(ex, point, snapshot, mask))
        with patch.object(cm, 'dijkstra_grid', side_effect=AssertionError('reuse ledger distances')):
            self.assertTrue(ex._leaves_home_backwards(point, snapshot, mask, context=ctx))
            self.assertTrue(ex._leaves_home_backwards(point, snapshot, mask, context=ctx))
        self.assertEqual(ex._planning_metrics['ledger_entrance_astar_calls'], 0)
        self.assertEqual(ex._planning_metrics['ledger_entrance_proofs'], 1)

    def test_many_goals_share_one_summary_without_per_goal_search(self):
        for full in (False, True):
            mask = np.ones((15, 25), bool) if full else np.zeros((15, 25), bool)
            mask[7, :] = True
            ex, snapshot, ctx = setup(mask, (7, 1))
            with patch.object(cm, 'shortest_path_departure_flags', wraps=shortest_path_departure_flags) as build:
                with patch.object(cm, 'dijkstra_grid', side_effect=AssertionError('reuse ledger distances')):
                    for column in range(7):
                        point = snapshot.cell_to_world((7, column))
                        actual = ex._leaves_home_backwards(point, snapshot, mask, context=ctx)
                        if actual:
                            self.assertTrue(reference(ex, point, snapshot, mask))
                self.assertEqual(build.call_count, 1)
            self.assertEqual(ex._planning_metrics['ledger_entrance_astar_calls'], 0)

    def test_near_home_and_unreachable_goal_cannot_be_rear(self):
        mask = np.zeros((15, 25), bool)
        mask[7, :] = True
        mask[7, 11] = False
        ex, snapshot, ctx = setup(mask, (7, 22))
        with patch.object(cm, 'dijkstra_grid', side_effect=AssertionError('reuse ledger distances')):
            self.assertFalse(ex._leaves_home_backwards(snapshot.cell_to_world((7, 1)), snapshot, mask, context=ctx))
            self.assertFalse(ex._leaves_home_backwards((0., 0.), snapshot, mask, context=ctx))

    def test_diagonal_supports_use_original_mask_and_do_not_cut_corners(self):
        # Sample every goal around home while narrow paths cross the circle
        # diagonally. Removing home nodes must not remove cardinal supports.
        mask = np.zeros((17, 23), bool)
        for i in range(13):
            mask[2+i:4+i, 3+i:5+i] = True
        mask[8, 2:21] = True
        self.compare_goals(mask, (8, 20), home=(.02, -.01), yaw=.4)
        mask[8, 9] = False
        self.compare_goals(mask, (8, 20), home=(.02, -.01), yaw=.4)

    def test_half_metre_boundary_uses_original_world_distance_expression(self):
        mask = np.ones((13, 19), bool)
        mask[1:12, 10] = False
        mask[6, 10] = True
        for home in ((0., 0.), (np.nextafter(0., 1.), 0.), (.03, -.07)):
            self.compare_goals(mask, (6, 17), home=home, origin=(-.95, -.65))

    def test_context_cannot_reuse_changed_pose_home_yaw_or_snapshot(self):
        mask = np.zeros((15, 25), bool)
        mask[7, :] = True
        for attribute, value in (('_home', (.01, 0.)), ('_initial_yaw', .01),
                                 ('last_pose_xy_yaw', (1., 0., .01))):
            ex, snapshot, ctx = setup(mask, (7, 22))
            point = snapshot.cell_to_world((7, 1))
            ex._leaves_home_backwards(point, snapshot, mask, context=ctx)
            setattr(ex, attribute, value)
            with patch.object(cm, 'dijkstra_grid', wraps=cm.dijkstra_grid) as search:
                actual = ex._leaves_home_backwards(point, snapshot, mask, context=ctx)
                self.assertEqual(search.call_count, 1)
            if actual:
                self.assertTrue(reference(ex, point, snapshot, mask))
        # New scan owns a new mask/context: an obstacle cutting the corridor
        # must invalidate yesterday's rear-route proof, not reuse it.
        mask[7, 11] = False
        ex, snapshot, ctx = setup(mask, (7, 22))
        self.assertFalse(ex._leaves_home_backwards(snapshot.cell_to_world((7, 1)), snapshot, mask, context=ctx))


if __name__ == '__main__':
    unittest.main()
