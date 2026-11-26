"""Direction priority on real graph paths, including narrow oblique branches."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_core.exploration import (FREE, OCCUPIED, UNKNOWN, GridMapSnapshot,
    PlannerConfig, ExplorerConfig, TraversabilityConfig, Pose2D)
from navi_intent_core.exploration.types import FrontierCluster, FrontierConfig
from navi_intent_core.exploration.planning import select_frontier, traversable_lookahead_waypoint
from navi_intent_core.exploration.traversability import traversable_mask, reachable_mask
from navi_intent_core.exploration.frontier import extract_frontier_clusters
from navi_intent_core.exploration.branch_memory import choose_branch


def snapshot(cells, resolution=.1, origin=(-4.05, -4.05)):
    return GridMapSnapshot(probability=np.where(cells == FREE, .1, np.where(cells == OCCUPIED, .9, .5)),
        observed=cells != UNKNOWN, classification=cells, resolution_m=resolution, origin_xy=origin)


class ForwardPreferenceTests(unittest.TestCase):
    def setUp(self):
        self.s = snapshot(np.full((81, 81), FREE, dtype=np.int8))
        self.mask = self.s.classification == FREE
        self.pose = Pose2D(0., 0., 0.)
        self.start = self.s.world_to_cell((0., 0.))
        self.cfg = PlannerConfig(prefer_forward_routes=True, forward_route_slack_deg=20.,
            waypoint_lookahead_m=.45, minimum_waypoint_distance_m=.25,
            heading_weight=1.5, path_clearance_weight=.75, active_frontier_match_radius_m=.3)

    def cluster(self, ident, xy, information=1):
        cell = self.s.world_to_cell(xy)
        return FrontierCluster(ident, np.array([cell]), cell, self.s.cell_to_world(cell), information, .1)

    def plan(self, candidates, preferred=None, config=None):
        return select_frontier(self.s, self.mask, self.pose, self.start, candidates,
            config or self.cfg, preferred_frontier_xy=preferred)

    def test_forward_beats_large_rear_unknown_area(self):
        front, rear = self.cluster(0, (2., 0.)), self.cluster(1, (-2., 0.), 1000000)
        self.assertEqual(self.plan([front, rear]).cluster.identifier, 0)
        self.assertEqual(self.plan([front, rear], config=replace(self.cfg,
            prefer_forward_routes=False, heading_weight=.1)).cluster.identifier, 1)

    def test_small_turn_beats_large_turn_information_score(self):
        small, large = self.cluster(0, (2., .4)), self.cluster(1, (.3, 2.), 1000000)
        self.assertEqual(self.plan([small, large]).cluster.identifier, 0)

    def test_forward_branch_is_retained_despite_information_changes(self):
        incumbent, challenger = self.cluster(0, (2., 1.)), self.cluster(1, (2., -1.), 1000000)
        for gain in (1, 100, 1000000):
            selected = self.plan([incumbent, replace(challenger, information_gain_cells=gain)], incumbent.centroid_xy)
            self.assertEqual(selected.cluster.identifier, 0)

    def test_rear_incumbent_cannot_override_forward_route(self):
        front, rear = self.cluster(0, (2., 0.)), self.cluster(1, (-2., 0.), 1000000)
        self.assertEqual(self.plan([front, rear], rear.centroid_xy).cluster.identifier, 0)

    def test_blocked_front_does_not_force_a_path_through_wall(self):
        front, rear = self.cluster(0, (2., 0.), 1000000), self.cluster(1, (-2., 0.))
        self.mask[:, 45] = False
        chosen = self.plan([front, rear])
        self.assertEqual(chosen.cluster.identifier, 1)
        self.assertTrue(np.all(self.mask[chosen.path_cells[:, 0], chosen.path_cells[:, 1]]))

    def test_hairpin_uses_local_route_not_endpoint_bearing(self):
        cells = np.full((81, 81), OCCUPIED, dtype=np.int8)
        cells[37:44, 10:65] = FREE
        cells[40:64, 58:65] = FREE
        cells[57:64, 20:65] = FREE
        self.s = snapshot(cells)
        self.mask = cells == FREE
        behind_via_front = self.cluster(0, (-1., 2.))
        behind_direct = self.cluster(1, (-2., 0.), 1000000)
        chosen = self.plan([behind_via_front, behind_direct])
        self.assertEqual(chosen.cluster.identifier, 0)
        waypoint = traversable_lookahead_waypoint(self.s, self.mask, chosen.path_cells,
            .45, robot_xy=(0., 0.), minimum_distance_m=.25)
        self.assertGreater(waypoint[0], 0.)

    def test_90cm_y_branches_remain_reachable_and_other_arm_is_selected(self):
        res, origin = .05, (-1., -6.)
        yy, xx = np.indices((240, 240))
        x, y = origin[0] + (xx + .5)*res, origin[1] + (yy + .5)*res
        home, junction = (.8, 0.), (3., 0.)
        cfg = ExplorerConfig(planner=self.cfg, frontier=FrontierConfig(min_cluster_cells=1),
            traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03))
        for degrees in (15, 30, 45, 60):
            with self.subTest(degrees=degrees):
                angle = math.radians(degrees)
                def build(explored=False):
                    free = (x >= 0)&(x <= 3)&(abs(y) <= .45)
                    unknown = np.zeros_like(free)
                    for sign in (1, -1):
                        along = (x-3)*math.cos(angle) + y*sign*math.sin(angle)
                        across = -(x-3)*sign*math.sin(angle) + y*math.cos(angle)
                        pipe = (along >= 0)&(along < 5)&(abs(across) <= .45)
                        end = 5 if explored and sign == 1 else 4
                        free |= pipe&(along < end)
                        unknown |= pipe&(along >= end)
                    cells = np.full(free.shape, OCCUPIED, dtype=np.int8)
                    cells[unknown], cells[free] = UNKNOWN, FREE
                    return snapshot(cells, res, origin)
                s = build()
                mask = traversable_mask(s, cfg.traversability)
                start = s.world_to_cell(home)
                fronts = extract_frontier_clusters(s, reachable_mask(mask, start), mask, cfg.frontier)
                self.assertEqual(len(fronts), 2)
                for frontier in fronts:
                    self.assertIsNotNone(select_frontier(s, mask, Pose2D(*home, 0.), start, [frontier], cfg.planner))
                s = build(True)
                mask = traversable_mask(s, cfg.traversability)
                current = (3+4.5*math.cos(angle), 4.5*math.sin(angle))
                branch = choose_branch(s, mask, Pose2D(*current, angle), [home, junction, current], home, 0., cfg)
                self.assertIsNotNone(branch)
                self.assertLess(branch.frontier_xy[1], 0.)

    def test_preference_parameters_are_validated(self):
        for value in (-1., 91., math.nan, math.inf):
            with self.assertRaises(ValueError):
                replace(self.cfg, forward_route_slack_deg=value)
        with self.assertRaises(ValueError):
            replace(self.cfg, prefer_forward_routes='true')


if __name__ == '__main__':
    unittest.main()
