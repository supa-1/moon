"""Rectangular-footprint geometry contracts; synthetic scenes, no hardware."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration import oriented_footprint as geometry
from navi_intent_core.exploration.oriented_footprint import (
    footprint_pose_clear, footprint_turn_clear, footprint_arc_clear,
    footprint_reverse_arc_clear)
from navi_intent_core.exploration.route_alignment import nominal_tracking_arc_clear
from navi_intent_core.exploration.types import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot


BODY = dict(length_m=.4, width_m=.3, margin_m=.01)


def scene(resolution=.02, origin=(-2.01, -2.01), size=201):
    cells = np.full((size, size), FREE, dtype=np.int8)
    return GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool),
                           cells, resolution, origin)


def obstacle(value, xy, classification=OCCUPIED):
    cell = value.world_to_cell(xy)
    assert cell is not None
    value.classification[cell] = classification
    value.observed[cell] = classification != UNKNOWN


class OrientedFootprintTests(unittest.TestCase):
    def test_recorded_square_gap_is_not_a_rectangular_body_collision(self):
        # One recorded pose/square pair, not a reconstruction of the field map.
        value = scene(.05, (0., -2.), 120)
        obstacle(value, (3.425, .375))
        pose = Pose2D(3.1743406952697018, .22333803569913918, 1.6745173623863996)
        gap = math.hypot(3.4-pose.x, .35-pose.y)
        self.assertAlmostEqual(gap, .25877668946780086)
        self.assertFalse(nominal_tracking_arc_clear(value, value.observed, pose,
            (pose.x, pose.y), physical_radius_m=.26))
        self.assertTrue(footprint_pose_clear(value, pose, **BODY))
        target_yaw = math.atan2(.275-pose.y, 3.025-pose.x)
        self.assertTrue(footprint_turn_clear(value, pose, target_yaw,
                                             turn_direction=1, **BODY))

    def test_actual_rectangular_body_hit_is_rejected_at_rotated_pose(self):
        value = scene()
        pose = Pose2D(0., 0., math.pi/4.)
        obstacle(value, (.12, .12))
        self.assertFalse(footprint_pose_clear(value, pose, **BODY))

    def test_closed_square_edge_and_corner_contacts_are_collisions(self):
        value = scene(.02, (-1.01, -1.01), 101)
        pose = Pose2D(0., 0., 0.)
        obstacle(value, (.22, 0.))  # Lower edge x=.21, touches length+.01 margin.
        self.assertFalse(footprint_pose_clear(value, pose, **BODY))
        self.assertTrue(footprint_pose_clear(value, replace(pose, x=-1.e-6), **BODY))
        value = scene(.02, (-1.01, -1.), 101)
        obstacle(value, (.22, .17))  # Lower-left corner (.21,.16).
        self.assertFalse(footprint_pose_clear(value, pose, **BODY))

    def test_margin_is_reserved_on_each_body_axis(self):
        value = scene(.01, (-1., -1.), 201)
        obstacle(value, (.205, .005))
        pose = Pose2D(-.005, 0., 0.)
        self.assertTrue(footprint_pose_clear(value, pose, **{**BODY, 'margin_m': 0.}))
        self.assertFalse(footprint_pose_clear(value, pose, **BODY))

    def test_turn_endpoints_clear_but_intermediate_corner_hits(self):
        value = scene(.01, (-1., -1.005), 201)
        obstacle(value, (.265, 0.))
        pose = Pose2D(0., 0., 0.)
        target = math.pi/2.
        critical = math.atan2(.16, .21)
        self.assertTrue(footprint_pose_clear(value, pose, **BODY))
        self.assertTrue(footprint_pose_clear(value, replace(pose, yaw=target), **BODY))
        self.assertTrue(footprint_pose_clear(value, replace(pose, yaw=target/2.), **BODY))
        self.assertFalse(footprint_pose_clear(value, replace(pose, yaw=critical), **BODY))
        self.assertFalse(footprint_turn_clear(value, pose, target, **BODY))
        # Force one large interval: start/end/midpoint samples are all clear.
        # Its continuous enclosure must still reject the off-midpoint contact.
        with patch.object(geometry, 'MAX_ANGULAR_STEP_RAD', math.pi/2.):
            self.assertFalse(footprint_turn_clear(value, pose, target, **BODY))

    def test_clear_turn_and_zero_turn(self):
        value = scene()
        pose = Pose2D(0., 0., .2)
        for yaw in (.2, .2+2.*math.pi, math.pi, -math.pi):
            self.assertTrue(footprint_turn_clear(value, pose, yaw, **BODY))
        obstacle(value, (.1, .1))
        self.assertFalse(footprint_turn_clear(value, pose, pose.yaw, **BODY))

    def test_explicit_180_degree_direction_and_long_way_are_respected(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        original = geometry._rectangle_clear
        for direction in (-1, 1):
            with self.subTest(direction=direction), patch.object(geometry,
                    '_rectangle_clear', wraps=original) as checker:
                self.assertTrue(footprint_turn_clear(value, pose, math.pi,
                    turn_direction=direction, **BODY))
                yaws = [call.args[3] for call in checker.call_args_list]
                self.assertTrue(all(yaw*direction > 0. for yaw in yaws))
                self.assertAlmostEqual(yaws[0]+yaws[-1], direction*math.pi)
        with patch.object(geometry, '_rectangle_clear', wraps=original) as checker:
            self.assertTrue(footprint_turn_clear(value, pose, math.pi/2.,
                                                turn_direction=-1, **BODY))
            yaws = [call.args[3] for call in checker.call_args_list]
            self.assertAlmostEqual(yaws[0]+yaws[-1], -3.*math.pi/2.)

    def test_arc_body_hit_between_clear_endpoints_with_clear_center_arc(self):
        value = scene()
        obstacle(value, (.53, .07))
        pose, target = Pose2D(0., 0., 0.), (.6, .6)
        self.assertTrue(footprint_pose_clear(value, pose, **BODY))
        self.assertTrue(footprint_pose_clear(value, Pose2D(*target, math.pi/2.), **BODY))
        self.assertTrue(nominal_tracking_arc_clear(value, value.observed, pose, target))
        self.assertFalse(footprint_arc_clear(value, value.observed, pose, target, **BODY))

    def test_wraparound_short_turn_is_clear_but_forced_long_turn_hits(self):
        value = scene()
        obstacle(value, (0., .24))
        pose, target = Pose2D(0., 0., math.radians(170.)), math.radians(-170.)
        self.assertTrue(footprint_turn_clear(value, pose, target, **BODY))
        self.assertTrue(footprint_turn_clear(value, pose, target, turn_direction=1, **BODY))
        self.assertFalse(footprint_turn_clear(value, pose, target, turn_direction=-1, **BODY))

    def test_arc_enclosure_rejects_collision_between_coarse_midpoint_checks(self):
        value = scene()
        obstacle(value, (.29, -.09))
        pose, target = Pose2D(0., 0., 0.), (.6, .6)
        mid = Pose2D(.6*math.sin(math.pi/4.), .6*(1.-math.cos(math.pi/4.)), math.pi/4.)
        self.assertTrue(footprint_pose_clear(value, pose, **BODY))
        self.assertTrue(footprint_pose_clear(value, mid, **BODY))
        self.assertTrue(footprint_pose_clear(value, Pose2D(*target, math.pi/2.), **BODY))
        self.assertTrue(nominal_tracking_arc_clear(value, value.observed, pose, target))
        with patch.object(geometry, 'MAX_LINEAR_STEP_M', 10.), \
             patch.object(geometry, 'MAX_ANGULAR_STEP_RAD', math.pi):
            self.assertFalse(footprint_arc_clear(value, value.observed, pose, target, **BODY))

    def test_clear_straight_near_straight_and_mirrored_arcs(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        before = value.classification.copy()
        for target in ((0., 0.), (.5, 0.), (.5, 1.e-12), (.6, .6), (.6, -.6)):
            with self.subTest(target=target):
                self.assertTrue(footprint_arc_clear(value, value.observed, pose, target, **BODY))
        np.testing.assert_array_equal(value.classification, before)

    def test_reverse_arc_reuses_exact_rectangle_sweep_without_allowing_a_turn(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        for target in ((-.5, 0.), (-.45, .18), (-.45, -.18)):
            with self.subTest(target=target):
                self.assertTrue(footprint_reverse_arc_clear(
                    value, value.observed, pose, target, **BODY))
        # A front/side target would make the existing back-up controller rotate
        # first; retrace geometry must reject it instead.
        for target in ((.3, 0.), (-.1, .3), (-.1, -.3)):
            with self.subTest(target=target):
                self.assertFalse(footprint_reverse_arc_clear(
                    value, value.observed, pose, target, **BODY))

    def test_reverse_arc_stops_for_rear_obstacle_or_unknown_center(self):
        pose = Pose2D(0., 0., 0.)
        value = scene()
        obstacle(value, (-.35, .10))
        self.assertFalse(footprint_reverse_arc_clear(
            value, value.observed, pose, (-.6, 0.), **BODY))
        value = scene()
        obstacle(value, (-.25, 0.), UNKNOWN)
        self.assertFalse(footprint_reverse_arc_clear(
            value, value.observed, pose, (-.6, 0.), **BODY))

    def test_unknown_periphery_retains_policy_but_center_cannot_enter_unknown(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        obstacle(value, (.05, .11), UNKNOWN)
        mask = np.ones(value.shape, bool)
        self.assertTrue(footprint_pose_clear(value, pose, **BODY))
        self.assertTrue(footprint_turn_clear(value, pose, math.pi/2., **BODY))
        self.assertTrue(footprint_arc_clear(value, mask, pose, (.5, 0.), **BODY))
        obstacle(value, (.25, 0.), UNKNOWN)
        self.assertFalse(footprint_arc_clear(value, mask, pose, (.5, 0.), **BODY))
        obstacle(value, (0., 0.), UNKNOWN)
        self.assertFalse(footprint_pose_clear(value, pose, **BODY))
        self.assertFalse(footprint_turn_clear(value, pose, math.pi, **BODY))

    def test_unobserved_free_center_and_proposal_mask_are_not_overridden(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        value.observed[value.world_to_cell((0., 0.))] = False
        self.assertFalse(footprint_pose_clear(value, pose, **BODY))
        value.observed[:] = True
        mask = np.ones(value.shape, bool)
        mask[value.world_to_cell((.25, 0.))] = False
        self.assertFalse(footprint_arc_clear(value, mask, pose, (.5, 0.), **BODY))

    def test_body_outside_or_touching_map_boundary_fails_closed(self):
        value = scene(.02, (0., 0.), 101)
        for pose in (Pose2D(.20, 1., 0.), Pose2D(.21, 1., 0.), Pose2D(1., .16, 0.)):
            self.assertFalse(footprint_pose_clear(value, pose, **BODY))
        pose = Pose2D(.22, 1., 0.)
        self.assertTrue(footprint_pose_clear(value, pose, **BODY))
        self.assertFalse(footprint_turn_clear(value, pose, math.pi/2., **BODY))
        self.assertFalse(footprint_arc_clear(value, value.observed,
            Pose2D(1., 1., 0.), (1.95, 1.), **BODY))

    def test_invalid_dimensions_headings_targets_and_masks_fail_closed(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        for key, bad in (('length_m', 0.), ('width_m', -1.), ('margin_m', -.01),
                         ('length_m', True), ('width_m', float('nan')),
                         ('margin_m', float('inf')), ('length_m', None),
                         ('length_m', 1.e308), ('width_m', 1.e308)):
            options = {**BODY, key: bad}
            with self.subTest(key=key, bad=bad):
                self.assertFalse(footprint_pose_clear(value, pose, **options))
                self.assertFalse(footprint_turn_clear(value, pose, math.pi, **options))
                self.assertFalse(footprint_arc_clear(value, value.observed, pose, (.5, 0.), **options))
        for target in (float('nan'), float('inf'), None, True):
            self.assertFalse(footprint_turn_clear(value, pose, target, **BODY))
        for direction in (2, -2, True, 'left', None):
            self.assertFalse(footprint_turn_clear(value, pose, math.pi,
                                                turn_direction=direction, **BODY))
        for target in ((-.5, 0.), (0., .5), (5., 0.), (float('nan'), 0.), None):
            self.assertFalse(footprint_arc_clear(value, value.observed, pose, target, **BODY))
        self.assertFalse(footprint_arc_clear(value, np.ones((2, 2), bool), pose, (.5, 0.), **BODY))
        self.assertFalse(footprint_pose_clear(value, None, **BODY))
        self.assertFalse(footprint_pose_clear(value, replace(pose, yaw=float('nan')), **BODY))

    def test_work_limits_reject_without_mutating_map(self):
        value, pose = scene(), Pose2D(0., 0., 0.)
        before = value.classification.copy()
        with patch.object(geometry, 'MAX_SWEEP_STEPS', 1):
            self.assertFalse(footprint_turn_clear(value, pose, math.pi, **BODY))
            self.assertFalse(footprint_arc_clear(value, value.observed, pose, (.5, 0.), **BODY))
        with patch.object(geometry, 'MAX_SWEEP_CELL_TESTS', 1):
            self.assertFalse(footprint_pose_clear(value, pose, **BODY))
        with patch.object(geometry, 'MAX_LOCAL_CELLS', 1):
            self.assertFalse(footprint_turn_clear(value, pose, 0., **BODY))
        np.testing.assert_array_equal(value.classification, before)


if __name__ == '__main__':
    unittest.main()
