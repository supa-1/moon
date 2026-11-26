"""Physical segment/AABB checks independent of mapper grid traversal."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.occupancy import OccupancyGridMap, _append_world_ray_flat
from navi_intent_core.exploration.types import (
    OccupancyMapConfig, LaserScan2D, UNKNOWN, FREE, OCCUPIED)


def segment_cells(grid, first, last):
    """Independent slab intersection: positive length inside half-open cells.

    Explicit start/end membership follows world_to_cell; a corner-only side
    cell is not a ray observation. No grid traversal algorithm is used here.
    """
    start, end = grid.world_to_cell(first), grid.world_to_cell(last)
    result = {start, end}
    r0, r1 = sorted((start[0], end[0]))
    c0, c1 = sorted((start[1], end[1]))
    delta = (last[0]-first[0], last[1]-first[1])
    for row in range(max(0,r0-1), min(grid.height,r1+2)):
        for column in range(max(0,c0-1), min(grid.width,c1+2)):
            lower = (grid.origin_xy[0]+column*grid.config.resolution_m,
                     grid.origin_xy[1]+row*grid.config.resolution_m)
            entry, leave = 0., 1.
            for axis in (0, 1):
                upper = lower[axis]+grid.config.resolution_m
                if delta[axis] == 0.:
                    if not lower[axis] <= first[axis] < upper:
                        entry, leave = 1., 0.
                        break
                else:
                    a = (lower[axis]-first[axis])/delta[axis]
                    b = (upper-first[axis])/delta[axis]
                    entry, leave = max(entry,min(a,b)), min(leave,max(a,b))
            if leave-entry > 1.e-11:
                midpoint = tuple(first[a]+delta[a]*(entry+leave)*.5 for a in (0,1))
                if grid.world_to_cell(midpoint) == (row,column):
                    result.add((row,column))
    return result


def traced_cells(grid, first, last):
    values = []
    _append_world_ray_flat(first,last,grid.world_to_cell(first),grid.world_to_cell(last),
        grid.origin_xy,grid.config.resolution_m,grid.width,values)
    return [divmod(value,grid.width) for value in values]


class PhysicalRayGeometryTests(unittest.TestCase):
    def make_grid(self, resolution=.05, size=12.):
        return OccupancyGridMap(OccupancyMapConfig(resolution_m=resolution,
            size_x_m=size,size_y_m=size))

    def test_recorded_oblique_ray_does_not_clear_nonintersecting_wall(self):
        grid = self.make_grid()
        pose = Pose2D(2.207425071754376,-.2869735352897817,-2.04419061932717)
        angle, distance = -.9424777960769379, 1.4000000000000006
        end = (pose.x+math.cos(pose.yaw+angle)*distance,
               pose.y+math.sin(pose.yaw+angle)*distance)
        wall = grid.world_to_cell((.925,-.525))
        expected = segment_cells(grid,(pose.x,pose.y),end)
        self.assertNotIn(wall,expected)
        self.assertEqual(set(traced_cells(grid,(pose.x,pose.y),end)),expected)
        grid._observed[wall] = True
        grid._log_odds[wall] = 4.
        for index in range(16):
            grid.update_scan(pose,LaserScan2D(np.asarray([distance]),np.asarray([angle]),8.,100.+index))
        self.assertEqual(float(grid.log_odds[wall]),4.)
        self.assertEqual(grid.snapshot().classification[wall],OCCUPIED)

    def test_all_octants_and_subcell_positions_match_independent_aabb(self):
        grid = self.make_grid(resolution=.1,size=8.)
        rng = np.random.default_rng(20261103)
        for _ in range(150):
            first, last = rng.uniform(-3.8,3.8,(2,2))
            actual = traced_cells(grid,first,last)
            self.assertEqual(set(actual),segment_cells(grid,first,last))
            self.assertEqual(len(actual),len(set(actual)))
            self.assertEqual(actual[0],grid.world_to_cell(first))
            self.assertEqual(actual[-1],grid.world_to_cell(last))

    def test_axis_grid_boundaries_and_exact_corners_do_not_clear_side_cells(self):
        grid = self.make_grid(resolution=.25,size=4.)
        pairs = [((0.,0.),(1.,1.)),((1.,1.),(0.,0.)),
                 ((0.,0.),(-1.,1.)),((0.,0.),(1.,-1.)),((0.,0.),(-1.,-1.)),
                 ((0.,0.),(1.,0.)),((1.,0.),(-1.,0.)),
                 ((0.,1.),(0.,-1.)),((.125,.125),(.375,.375)),
                 ((.01,.01),(.02,.02))]
        for first,last in pairs:
            with self.subTest(first=first,last=last):
                self.assertEqual(set(traced_cells(grid,first,last)),segment_cells(grid,first,last))
        diagonal = set(traced_cells(grid,(.125,.125),(1.125,1.125)))
        self.assertNotIn(grid.world_to_cell((.375,.125)),diagonal)
        self.assertNotIn(grid.world_to_cell((.125,.375)),diagonal)

    def test_hit_endpoint_is_not_free_and_max_range_endpoint_is_not_hit(self):
        pose = Pose2D(.125,.125,0.)
        for measured, maximum, expect_hit in ((.875,2.,True),(1.,1.,False),(np.inf,1.,False)):
            with self.subTest(measured=measured):
                grid = self.make_grid(resolution=.25,size=4.)
                grid.update_scan(pose,LaserScan2D(np.asarray([measured]),np.asarray([0.]),maximum,100.))
                distance = min(measured,maximum)
                end = (pose.x+distance,pose.y)
                endpoint = grid.world_to_cell(end)
                expected = segment_cells(grid,(pose.x,pose.y),end)
                self.assertEqual(set(map(tuple,np.argwhere(grid.snapshot().observed))),expected)
                for cell in expected:
                    increment = grid.config.hit_log_odds if expect_hit and cell == endpoint else grid.config.miss_log_odds
                    self.assertEqual(float(grid.log_odds[cell]),float(np.float32(increment)))

    def test_same_scan_hit_wins_but_nonconflicting_duplicate_weights_remain(self):
        grid = self.make_grid(resolution=.1,size=6.)
        pose = Pose2D(.05,.05,0.)
        scan = LaserScan2D(np.asarray([2.,2.,.9,2.,2.]),
            np.asarray([-.02,-.01,0.,.01,.02]),3.,100.)
        grid.update_scan(pose,scan)
        wall = grid.world_to_cell((.95,.05))
        self.assertEqual(float(grid.log_odds[wall]),float(np.float32(.85)))
        self.assertEqual(grid.snapshot().classification[wall],OCCUPIED)
        near = grid.world_to_cell((.25,.05))
        expected = np.float32(0.)
        for _ in range(5):
            expected = np.float32(expected+np.float32(-.4))
        self.assertEqual(float(grid.log_odds[near]),float(expected))
        doubled = self.make_grid(resolution=.1,size=6.)
        doubled.update_scan(pose,LaserScan2D(np.asarray([.9,.9]),np.asarray([0.,0.]),3.,100.))
        self.assertEqual(float(doubled.log_odds[wall]),float(np.float32(.85)+np.float32(.85)))

    def test_later_true_pass_throughs_can_remove_a_dynamic_obstacle(self):
        grid = self.make_grid(resolution=.1,size=6.)
        pose = Pose2D(.05,.05,0.)
        wall = grid.world_to_cell((.95,.05))
        grid.update_scan(pose,LaserScan2D(np.asarray([.9]),np.asarray([0.]),3.,100.))
        self.assertEqual(grid.snapshot().classification[wall],OCCUPIED)
        for index in range(4):
            grid.update_scan(pose,LaserScan2D(np.asarray([2.]),np.asarray([0.]),3.,101.+index))
        self.assertEqual(grid.snapshot().classification[wall],FREE)
        self.assertTrue(grid.snapshot().observed[wall])

    def test_invalid_beams_preserve_unknown_and_real_expansion_uses_new_origin(self):
        grid = self.make_grid(size=12.)
        before = grid.checkpoint_arrays()
        pose = Pose2D(.8,.7,.3)
        grid.update_scan(pose,LaserScan2D(np.asarray([np.nan,-np.inf,0.,-1.]),
            np.asarray([0.,1.,2.,3.]),8.,100.))
        self.assertTrue(np.array_equal(before['log_odds'],grid.log_odds))
        self.assertTrue(np.all(grid.snapshot().classification == UNKNOWN))
        grid = self.make_grid(size=2.)
        distance, angle = 3.,1.1
        end = (pose.x+distance*math.cos(pose.yaw+angle),pose.y+distance*math.sin(pose.yaw+angle))
        grid.update_scan(pose,LaserScan2D(np.asarray([distance]),np.asarray([angle]),8.,101.))
        expected = segment_cells(grid,(pose.x,pose.y),end)
        self.assertEqual(set(map(tuple,np.argwhere(grid.snapshot().observed))),expected)


if __name__ == '__main__':
    unittest.main()
