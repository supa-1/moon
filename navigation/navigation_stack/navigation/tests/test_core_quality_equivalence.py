"""Core CPU simplification regressions; no ROS or motion commands."""
import math
from unittest.mock import patch
import unittest

import numpy as np

from test_continuous_mission import snapshot
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration import planning
from navi_intent_core.exploration.entry_gate import EntryGate
from navi_intent_core.exploration.occupancy import OccupancyGridMap
from navi_intent_core.exploration.types import OccupancyMapConfig, LaserScan2D


def old_neighbors(grid, row, column):
    """Frozen ordering and corner rule, independent of cardinal reuse."""
    for dy, dx, step in planning._NEIGHBORS:
        ny, nx = row+dy, column+dx
        if not (0 <= ny < grid.shape[0] and 0 <= nx < grid.shape[1] and grid[ny, nx]):
            continue
        if dx and dy and not (grid[row+dy, column] and grid[row, column+dx]):
            continue
        yield ny, nx, step


class NeighborEquivalenceTests(unittest.TestCase):
    def test_order_and_corner_constraints_for_every_cell(self):
        rng = np.random.default_rng(20261029)
        for shape in ((1,1), (1,8), (7,1), (8,11), (19,23)):
            for density in (.0, .25, .9, 1.):
                grid = rng.random(shape) < density
                for cell in np.ndindex(shape):
                    self.assertEqual(list(planning._valid_neighbors(grid,*cell)),
                                     list(old_neighbors(grid,*cell)))

    def test_dijkstra_predecessors_and_astar_routes_retain_exact_ties(self):
        rng = np.random.default_rng(29)
        for density in (.2,.8,1.):
            grid = rng.random((21,24)) < density
            grid[10,12] = True
            weights = 1.+rng.random(grid.shape)
            for costs in (None, weights):
                result = planning.dijkstra_grid(grid, (10,12), .05, costs)
                with patch.object(planning, '_valid_neighbors', old_neighbors):
                    expected = planning.dijkstra_grid(grid, (10,12), .05, costs)
                for a,b in zip(result,expected):
                    self.assertTrue(np.array_equal(a,b))
            for goal in ((0,0),(10,12),(20,23),(4,17)):
                result = planning.astar_path(grid,(10,12),goal,.05)
                with patch.object(planning, '_valid_neighbors', old_neighbors):
                    expected = planning.astar_path(grid,(10,12),goal,.05)
                self.assertTrue(np.array_equal(result,expected))


class EntryMaskEquivalenceTests(unittest.TestCase):
    def test_broadcasts_reproduce_dense_cell_centers_exactly(self):
        value = snapshot()
        for yaw in (0.,math.pi/2.,-.43,math.pi):
            for angle in (15.,60.,85.):
                gate = EntryGate(2.,angle)
                gate.update(Pose2D(.023,.017,yaw))
                for pose in (Pose2D(.023,.017,yaw),Pose2D(.20,-.13,yaw+.4)):
                    rows,cols=np.indices(value.shape)
                    x=value.origin_xy[0]+(cols+.5)*value.resolution_m
                    y=value.origin_xy[1]+(rows+.5)*value.resolution_m
                    c,s=math.cos(gate.yaw),math.sin(gate.yaw)
                    travel=(x-gate.origin[0])*c+(y-gate.origin[1])*s>=-.15
                    forward=(x-pose.x)*c+(y-pose.y)*s
                    lateral=-(x-pose.x)*s+(y-pose.y)*c
                    targets=(forward>0)&(np.abs(lateral)<=forward*math.tan(math.radians(angle)))
                    actual=gate.masks(value,pose)
                    self.assertTrue(np.array_equal(actual[0],travel))
                    self.assertTrue(np.array_equal(actual[1],targets))


class RayPreparationTests(unittest.TestCase):
    def test_invalid_beams_cannot_change_ray_evidence_or_expansion(self):
        config=OccupancyMapConfig(resolution_m=.05,size_x_m=2.,size_y_m=2.)
        pose=Pose2D(.8,-.2,.37)
        ranges=np.asarray([np.nan,-np.inf,-2.,0.,np.inf,2.,1.2,1.2])
        angles=np.asarray([-.4,.5,-1.,0.,1.2,.15,-.2,-.2])
        full,filtered=OccupancyGridMap(config),OccupancyGridMap(config)
        full.update_scan(pose,LaserScan2D(ranges,angles,2.,100.))
        filtered.update_scan(pose,LaserScan2D(ranges[4:],angles[4:],2.,100.))
        self.assertEqual(full.origin_xy,filtered.origin_xy)
        self.assertTrue(np.array_equal(full.log_odds,filtered.log_odds))
        self.assertTrue(np.array_equal(full.snapshot().classification,filtered.snapshot().classification))


if __name__ == '__main__':
    unittest.main()
