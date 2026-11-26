"""Independent corner geometry tests; no ROS, SDK, or hardware access."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.planning import traversable_line_of_sight
from navi_intent_core.exploration.route_alignment import (
    current_pose_traversable, nominal_tracking_arc_clear,
    straight_heading_waypoint)
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot, TraversabilityConfig


def scene(resolution=.02, origin=(-1.01, -1.01), size=101):
    cells = np.full((size, size), FREE, dtype=np.int8)
    return GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool),
                           cells, resolution, origin)


def obstacle(snapshot, point, value=OCCUPIED):
    cell = snapshot.world_to_cell(point)
    snapshot.classification[cell] = value
    snapshot.observed[cell] = value != UNKNOWN


class RouteAlignmentTests(unittest.TestCase):
    def test_straight_line_can_be_clear_while_nominal_arc_cuts_inside_corner(self):
        for sign in (-1., 1.):
            with self.subTest(sign=sign):
                value = scene()
                obstacle(value, (.22, -sign*.22))
                config = TraversabilityConfig(.25, .01)
                mask = (value.classification == FREE) & ~inflate_occupied(value, config)
                before_cells, before_mask = value.classification.copy(), mask.copy()
                pose, goal = Pose2D(0., 0., 0.), (.4, sign*.3)
                self.assertTrue(current_pose_traversable(value, mask, pose))
                self.assertTrue(traversable_line_of_sight(mask,
                    value.world_to_cell((0., 0.)), value.world_to_cell(goal)))
                self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, goal))
                # Once separately aligned, the same unchanged footprint/route
                # passes; no centering or obstacle erasure was introduced.
                aligned = Pose2D(0., 0., math.atan2(goal[1], goal[0]))
                self.assertTrue(nominal_tracking_arc_clear(value, mask, aligned, goal))
                np.testing.assert_array_equal(value.classification, before_cells)
                np.testing.assert_array_equal(mask, before_mask)
                self.assertEqual(config.robot_radius_m, .25)

    def test_arc_corner_touch_is_rejected_between_dense_samples(self):
        value = scene(.05, (-1., -1.), 41)
        # Circle center (0,.5), radius .5, from (0,0) to (.4,.2), touches
        # only this forbidden square's lower-right corner (.3,.1).
        obstacle(value, (.275, .125))
        mask = value.classification == FREE
        self.assertFalse(nominal_tracking_arc_clear(value, mask,
                                                   Pose2D(0., 0., 0.), (.4, .2)))

    def test_unknown_is_rejected_even_with_a_permissive_supplied_mask(self):
        value = scene()
        obstacle(value, (.2, 0.), UNKNOWN)
        self.assertFalse(nominal_tracking_arc_clear(value, np.ones(value.shape, bool),
                                                   Pose2D(0., 0., 0.), (.4, 0.)))

    def test_departing_observed_start_may_touch_rear_unknown_only_at_start(self):
        value = scene(.05, (-1., -1.), 41)
        value.classification[:, :20] = UNKNOWN
        value.observed[:, :20] = False
        mask = value.classification == FREE
        for yaw, target in ((0., (.4, 0.)), (math.pi/3., (.2, .35)),
                            (-math.pi/3., (.2, -.35))):
            with self.subTest(yaw=yaw):
                self.assertTrue(nominal_tracking_arc_clear(value, mask,
                                                          Pose2D(0., 0., yaw), target))
        # Parallel travel along an unknown boundary has no strictly outward
        # departure proof, and entering that unknown remains forbidden.
        self.assertFalse(nominal_tracking_arc_clear(value, mask,
                                                   Pose2D(0., 0., math.pi/2.), (0., .4)))
        self.assertFalse(nominal_tracking_arc_clear(value, mask,
                                                   Pose2D(0., 0., 2.), (-.2, .4)))
        value.classification[:, :20] = OCCUPIED
        value.observed[:, :20] = True
        self.assertFalse(nominal_tracking_arc_clear(value, mask,
                                                   Pose2D(0., 0., 0.), (.4, 0.)))

    def test_default_two_meter_lookahead_cell_center_is_not_an_artificial_limit(self):
        value = scene(.1, (-3., -3.), 61)
        mask = np.ones(value.shape, bool)
        self.assertTrue(nominal_tracking_arc_clear(value, mask,
            Pose2D(0., .05, 0.), (2.0500000000000007, .05000000000000071)))

    def test_current_blocked_pose_cannot_authorize_turn_or_heading_ray(self):
        value = scene()
        mask = np.ones(value.shape, bool)
        mask[value.world_to_cell((0., 0.))] = False
        pose = Pose2D(0., 0., 0.)
        self.assertFalse(current_pose_traversable(value, mask, pose))
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, (.4, .3)))
        self.assertIsNone(straight_heading_waypoint(value, mask, pose, .25))

    def test_heading_ray_has_zero_curvature_and_no_silent_shortening(self):
        value = scene()
        mask = np.ones(value.shape, bool)
        pose = Pose2D(0., 0., .3)
        target = straight_heading_waypoint(value, mask, pose, .25)
        self.assertIsNotNone(target)
        self.assertAlmostEqual(math.dist((pose.x, pose.y), target), .25)
        self.assertAlmostEqual(math.atan2(target[1], target[0]), pose.yaw)
        obstacle(value, target)
        self.assertIsNone(straight_heading_waypoint(value, mask, pose, .25))

    def test_bounds_and_invalid_geometry_fail_closed(self):
        value = scene()
        mask = np.ones(value.shape, bool)
        pose = Pose2D(0., 0., 0.)
        for goal in ((-.1, .2), (3., 0.), (float('nan'), 0.), (0., float('inf'))):
            with self.subTest(goal=goal):
                self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, goal))
        tiny = scene(.0001, (-.00505, -.00505), 101)
        self.assertFalse(nominal_tracking_arc_clear(tiny, np.ones(tiny.shape, bool), pose, (.1, 0.)))
        self.assertFalse(nominal_tracking_arc_clear(value, np.ones((2, 2), bool), pose, (.1, 0.)))
        self.assertFalse(current_pose_traversable(value, mask, None))

    def test_subcell_wall_clearance_supplements_the_existing_inflated_mask(self):
        value = scene(.05, (-1., -1.), 41)
        value.classification[:10, :] = OCCUPIED  # Closed wall edge at y=-.50.
        mask = ((value.classification == FREE)
                & ~inflate_occupied(value, TraversabilityConfig(.25, .01)))
        pose = Pose2D(0., -.2401298, 0.)
        goal = (.2, pose.y)
        self.assertTrue(current_pose_traversable(value, mask, pose))
        self.assertTrue(nominal_tracking_arc_clear(value, mask, pose, goal))
        # The actual disk overlaps its .26 m reserve despite a free center cell.
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, goal,
                                                   physical_radius_m=.26))
        self.assertIsNone(straight_heading_waypoint(value, mask, pose, .2,
                                                    physical_radius_m=.26))
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, (pose.x, pose.y),
                                                   physical_radius_m=.26))
        safe = Pose2D(0., -.2399, 0.)
        self.assertIsNotNone(straight_heading_waypoint(value, mask, safe, .2,
                                                       physical_radius_m=.26))

    def test_swept_disk_corner_contact_between_arc_samples_is_rejected(self):
        value = scene(.02, (-1., -1.), 101)
        obstacle(value, (.37, .01))  # Square [.36,.38] x [0,.02].
        mask = value.classification == FREE
        pose, goal = Pose2D(0., 0., 0.), (.4, .2)
        # Center arc: circle (0,.5), R=.5. At (.3,.1), its .1 m disk
        # touches the occupied corner (.36,.02), strictly between samples.
        self.assertTrue(nominal_tracking_arc_clear(value, mask, pose, goal))
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, goal,
                                                   physical_radius_m=.1))
        self.assertTrue(nominal_tracking_arc_clear(value, mask, pose, goal,
                                                  physical_radius_m=.0999))

    def test_physical_radius_keeps_unknown_checks_and_finite_work_bounds(self):
        value = scene()
        pose, goal, mask = Pose2D(0., 0., 0.), (.4, 0.), np.ones(value.shape, bool)
        obstacle(value, (.2, 0.), UNKNOWN)
        self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, goal,
                                                   physical_radius_m=.26))
        value = scene()
        for radius in (-.1, True, None, '0.26', float('nan'), float('inf'), 10**1000, 10.):
            with self.subTest(radius=str(radius)[:30]):
                self.assertFalse(nominal_tracking_arc_clear(value, mask, pose, goal,
                                                           physical_radius_m=radius))
                self.assertIsNone(straight_heading_waypoint(value, mask, pose, .2,
                                                            physical_radius_m=radius))


if __name__ == '__main__':
    unittest.main()
