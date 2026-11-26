"""All-observation work windows retain distant branches and exact grid cells."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.occupancy import OccupancyGridMap
from navi_intent_core.exploration.planning import dijkstra_grid
from navi_intent_core.exploration.frontier import extract_frontier_clusters
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_core.exploration.types import OccupancyMapConfig, TraversabilityConfig, FrontierConfig, LaserScan2D, FREE


def make_map():
    grid=OccupancyGridMap(OccupancyMapConfig(resolution_m=.05,size_x_m=24.,size_y_m=24.))
    grid._observed[220:240,210:270]=True
    grid._log_odds[220:240,210:270]=-3.
    grid._observed[220:222,245:255]=True
    grid._log_odds[220:222,245:255]=3.
    return grid


class ObservedSnapshotTests(unittest.TestCase):
    def test_preserves_every_observation_and_full_map_coverage(self):
        grid=make_map()
        grid._observed[410,390]=True  # A remote known branch must survive.
        grid._log_odds[410,390]=-2.
        before=grid.checkpoint_arrays()
        full=grid.snapshot();small=grid.snapshot_observed(2.)
        r,c=small.source_offset_rc;h,w=small.shape
        self.assertLess(h*w,full.observed.size)
        self.assertEqual(np.count_nonzero(small.observed),np.count_nonzero(full.observed))
        self.assertEqual(small.known_fraction,full.known_fraction)
        for name in ('observed','probability','classification'):
            self.assertTrue(np.array_equal(getattr(small,name),getattr(full,name)[r:r+h,c:c+w]))
            self.assertFalse(getattr(small,name).flags.writeable)
        after=grid.checkpoint_arrays()
        self.assertTrue(np.array_equal(before['log_odds'],after['log_odds']))
        self.assertEqual(before['log_odds'].shape,(480,480))

    def test_world_mapping_uses_original_arithmetic_even_next_to_grid_boundaries(self):
        grid=make_map();full=grid.snapshot();small=grid.snapshot_observed(.5)
        dr,dc=small.source_offset_rc
        for row in (0,small.shape[0]//2,small.shape[0]-1):
            for column in (0,small.shape[1]//2,small.shape[1]-1):
                self.assertEqual(small.cell_to_world((row,column)),full.cell_to_world((row+dr,column+dc)))
                x=full.origin_xy[0]+(column+dc)*full.resolution_m
                y=full.origin_xy[1]+(row+dr)*full.resolution_m
                for px in (np.nextafter(x,-np.inf),x,np.nextafter(x,np.inf)):
                    for py in (np.nextafter(y,-np.inf),y,np.nextafter(y,np.inf)):
                        cell=full.world_to_cell((px,py));expected=None
                        if cell is not None and 0<=cell[0]-dr<small.shape[0] and 0<=cell[1]-dc<small.shape[1]:
                            expected=(cell[0]-dr,cell[1]-dc)
                        self.assertEqual(small.world_to_cell((px,py)),expected)

    def test_task_points_expand_work_window_but_cannot_expand_stored_map(self):
        grid=make_map();point=grid.cell_to_world((40,420))
        small=grid.snapshot_observed(.5,[point,(-100.,100.)])
        self.assertIsNotNone(small.world_to_cell(point))
        self.assertIsNone(small.world_to_cell((-100.,100.)))
        self.assertLessEqual(small.shape[0],grid.height)
        self.assertLessEqual(small.shape[1],grid.width)
        self.assertEqual(grid._observed.shape,(480,480))

    def test_halo_keeps_inflation_and_search_identical(self):
        grid=make_map();full=grid.snapshot();small=grid.snapshot_observed(2.)
        cfg=TraversabilityConfig(.25,.01)
        old_inflated=inflate_occupied(full,cfg);new_inflated=inflate_occupied(small,cfg)
        r,c=small.source_offset_rc;h,w=small.shape
        self.assertTrue(np.array_equal(new_inflated,old_inflated[r:r+h,c:c+w]))
        a=(full.classification==FREE)&~old_inflated
        b=(small.classification==FREE)&~new_inflated
        start=(230,220);local=(start[0]-r,start[1]-c)
        da,pa=dijkstra_grid(a,start,.05);db,pb=dijkstra_grid(b,local,.05)
        self.assertTrue(np.array_equal(db,da[r:r+h,c:c+w]))
        translated=pb.copy();valid=translated[:,:,0]>=0
        translated[valid]+=np.asarray((r,c))
        self.assertTrue(np.array_equal(translated,pa[r:r+h,c:c+w]))
        fa=extract_frontier_clusters(full,np.isfinite(da),a,FrontierConfig(min_cluster_cells=1))
        fb=extract_frontier_clusters(small,np.isfinite(db),b,FrontierConfig(min_cluster_cells=1))
        self.assertEqual(len(fa),len(fb))
        for x,y in zip(fa,fb):
            self.assertEqual(x.identifier,y.identifier)
            self.assertTrue(np.array_equal(x.cells,y.cells+np.asarray((r,c))))
            self.assertEqual(x.representative_cell,(y.representative_cell[0]+r,y.representative_cell[1]+c))
            self.assertEqual(x.centroid_xy,y.centroid_xy)
            self.assertEqual(x.information_gain_cells,y.information_gain_cells)
            self.assertEqual(x.span_m,y.span_m)

    def test_cache_is_scoped_and_invalidates_on_scan_and_expansion(self):
        grid=make_map()
        with grid.snapshot_scope():
            a=grid.snapshot_observed(1.)
            self.assertIs(a,grid.snapshot_observed(1.))
            scan=LaserScan2D(np.asarray([1.]),np.asarray([0.]),2.,100.)
            grid.update_scan(Pose2D(0.,0.,0.),scan)
            b=grid.snapshot_observed(1.)
            self.assertIsNot(a,b)
            grid.ensure_contains([(15.,0.)])
            self.assertIsNot(b,grid.snapshot_observed(1.))
        self.assertFalse(grid._scoped_observed_snapshots)
        with grid.snapshot_scope():
            self.assertIsNot(a,grid.snapshot_observed(1.))
        grid.reset()
        self.assertEqual(grid.snapshot_observed(1.).known_fraction,0.)

    def test_sparse_dilation_matches_independent_disk_union_at_map_edges(self):
        rng=np.random.default_rng(3)
        for shape in ((12,15),(25,29)):
            grid=OccupancyGridMap(OccupancyMapConfig(resolution_m=.1,size_x_m=shape[1]*.1,size_y_m=shape[0]*.1))
            grid._observed[:]=True;grid._log_odds[:]=-3.
            obstacles=rng.random(grid._observed.shape)<.04
            obstacles[0,0]=obstacles[-1,-1]=True;grid._log_odds[obstacles]=3.
            cfg=TraversabilityConfig(.25,.03);radius=.25+.03+.1/math.sqrt(2.)
            rows,cols=np.indices(grid._observed.shape);expected=np.zeros_like(obstacles)
            for row,col in np.argwhere(obstacles):
                expected|=np.hypot(rows-row,cols-col)*.1<=radius+1.e-12
            self.assertTrue(np.array_equal(inflate_occupied(grid.snapshot(),cfg),expected))


if __name__=='__main__':unittest.main()
