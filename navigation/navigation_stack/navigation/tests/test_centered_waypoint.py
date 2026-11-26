"""Centre-of-lane waypoint steering against drawing/anchor offsets."""
import math
import unittest
from dataclasses import replace as dc_replace

import numpy as np

from test_turn_return import (InputMap, scan, Pose2D, FREE, OCCUPIED,
    GridMapSnapshot, ExplorerConfig, OccupancyMapConfig, PlannerConfig,
    TraversabilityConfig)
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer


def observed_course(occupied_cells=()):
    cells = np.full((150, 140), FREE, dtype=np.int8)
    probability = np.full(cells.shape, .1, dtype=np.float32)
    for row, column in occupied_cells:
        cells[row, column] = OCCUPIED
        probability[row, column] = .9
    return GridMapSnapshot(probability=probability,
        observed=np.ones(cells.shape, dtype=bool), classification=cells,
        resolution_m=.05, origin_xy=(-1., -4.))


def course(snapshot=None, **course_kwargs):
    cfg = ExplorerConfig(map=OccupancyMapConfig(resolution_m=.05),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5,
            path_clearance_weight=.75),
        bootstrap_scans=1, return_home_enabled=True, turnaround_fixed_180=True,
        turnaround_tolerance_deg=3., resume_unexplored_branches=True)
    ex = CourseExplorer(cfg, CourseConfig(**course_kwargs))
    ex.grid = InputMap(snapshot if snapshot is not None else observed_course())
    ex.update(Pose2D(0., 0., 0.), scan(100.))  # anchor the drawn course
    return ex


OFFSET_WALLS = tuple((85, column) for column in range(20, 46)) \
             + tuple((69, column) for column in range(20, 46))


class CenteredWaypointTests(unittest.TestCase):
    def test_waypoint_snaps_to_free_lane_midline(self):
        # Walls at y=0.275 and y=-0.525: the robot sits above the real lane
        # centre (-0.125), so the transect midpoint pulls the waypoint down.
        ex = course(observed_course(OFFSET_WALLS), center_waypoints=True)
        reduced = dc_replace(ex.config.traversability,
                             robot_radius_m=.18, safety_margin_m=.01)
        snapshot, mask = ex._course_layers(reduced)
        centered = ex._centered_waypoint(snapshot, mask, Pose2D(0., 0., 0.), (.45, 0.))
        self.assertAlmostEqual(centered[1], -.125, delta=.03)
        self.assertAlmostEqual(centered[0], .45, delta=.01)

    def test_already_centred_waypoint_is_untouched(self):
        ex = course(center_waypoints=True)
        snapshot, mask = ex._course_layers()
        original = (.45, 0.)
        centered = ex._centered_waypoint(snapshot, mask, Pose2D(0., 0., 0.), original)
        self.assertEqual(centered, original)

    def test_offset_corridor_tracks_real_midline(self):
        # Same geometry through the full planner: adaptive radius reopens the
        # lane and centring steers the tracked waypoint to the real midline.
        ex = course(observed_course(OFFSET_WALLS), fallback_motion=True,
            adaptive_radius_enabled=True, center_waypoints=True)
        decision = ex.update(Pose2D(0., 0., 0.), scan(101.))
        self.assertFalse(decision.should_stop)
        self.assertEqual(decision.reason, 'course_tracking_to_junction')
        self.assertLess(decision.waypoint_xy[1], -.03)
        self.assertGreater(decision.waypoint_xy[1], -.25)


if __name__ == '__main__':
    unittest.main()
