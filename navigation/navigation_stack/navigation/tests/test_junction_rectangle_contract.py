"""Known single-square incident geometry, plus the common output gate.

These are synthetic fixtures. The current run's full occupancy map is absent.
"""
from dataclasses import replace
import math
from pathlib import Path
import unittest

import numpy as np
from test_continuous_mission import Base, snapshot
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.types import FREE, OCCUPIED, TraversabilityConfig, GridMapSnapshot
from navi_intent_core.exploration.traversability import inflate_occupied
from navi_intent_core.exploration.oriented_footprint import (
    footprint_pose_clear, footprint_turn_clear, footprint_arc_clear)


def incident_scene():
    cells = np.full((160, 160), FREE, dtype=np.int8)
    value = GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool), cells, .05, (-1., -2.))
    value.classification[value.world_to_cell((3.425, .375))] = OCCUPIED
    return value


def explorer(value, enabled=True):
    base = Base(value)
    base.config = replace(base.config, traversability=TraversabilityConfig(.20, .01))
    core = ContinuousExplorer(base, ContinuousConfig(oriented_footprint_enabled=enabled))
    core._last_sensor_stamp = 100.
    return core


class JunctionRectangleContractTests(unittest.TestCase):
    def test_recorded_start_no_longer_rejected_only_by_circumcircle(self):
        value = incident_scene()
        pose = Pose2D(3.1743406953, .2233380357, 1.6745173624)
        old = (value.classification == FREE) & ~inflate_occupied(value, TraversabilityConfig(.25, .01))
        new = (value.classification == FREE) & ~inflate_occupied(value, TraversabilityConfig(.20, .01))
        self.assertFalse(old[value.world_to_cell((pose.x, pose.y))])
        self.assertTrue(new[value.world_to_cell((pose.x, pose.y))])
        core = explorer(value)
        self.assertTrue(footprint_pose_clear(value, pose, **core._footprint_options()))
        self.assertTrue(core._turn_clear(value, new, pose,
            math.atan2(.275-pose.y, 3.025-pose.x)))
        goal = (2.775, 1.425)
        decision = core._route(pose, goal, value, new, 'continuous_revisit_pending_branch')
        self.assertIsNotNone(decision)
        self.assertFalse(decision.should_stop)

    def test_common_exit_validates_entry_and_recovery_turns(self):
        value = snapshot()
        # This square is outside the body at yaw 0, but inside its side at pi/2.
        value.classification[value.world_to_cell((0., .22))] = OCCUPIED
        for reason in ('continuous_entry_tracking', 'continuous_forward_route_align', 'course_turnaround'):
            with self.subTest(reason=reason):
                core = explorer(value)
                mask = value.classification == FREE
                pose = Pose2D(0., 0., 0.)
                core._footprint_context = (pose, value, mask)
                decision = core._motion(pose, reason, mode='turn_in_place', yaw=math.pi/2.)
                result = core._finish(decision)
                self.assertTrue(result.should_stop)
                self.assertEqual(result.reason, 'continuous_rectangle_sweep_blocked')

    def test_entry_behind_robot_aligns_before_testing_translation(self):
        core = explorer(snapshot())
        pose = Pose2D(0., 0., 0.)
        value, mask = core._layers()
        core._footprint_context = (pose, value, mask)
        result = core._finish(core._motion(pose, 'continuous_entry_tracking', (-.4, .2)))
        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'turn_in_place')

    def test_final_gate_rejects_rectangle_hit_despite_small_proposal_mask(self):
        value = snapshot()
        core = explorer(value)
        pose = Pose2D(0., 0., 0.)
        value.classification[value.world_to_cell((.18, .12))] = OCCUPIED
        mask = value.classification == FREE
        core._footprint_context = (pose, value, mask)
        result = core._finish(core._motion(pose, 'test', (.4, 0.), mode='forward_straight'))
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_rectangle_sweep_blocked')

    def test_absent_context_and_reverse_do_not_bypass_gate(self):
        core = explorer(snapshot())
        pose = Pose2D(0., 0., 0.)
        self.assertTrue(core._finish(core._motion(pose, 'test', (.4, 0.))).should_stop)
        value, mask = core._layers()
        core._footprint_context = (pose, value, mask)
        self.assertTrue(core._finish(core._motion(pose, 'test', (-.3, 0.), mode='back_up')).should_stop)

    def test_rectangle_halo_does_not_shrink_with_proposal_radius(self):
        core = explorer(snapshot())
        self.assertEqual(core._geometry_radius(), .25)
        self.assertEqual(core.config.traversability.robot_radius_m, .20)

    def test_profiles_enable_rectangle_when_reducing_proposal_radius(self):
        nav = Path(__file__).resolve().parents[1]
        for profiles in (nav.parent/'profiles', nav/'src/navi_intent_ros/config'):
            for name in ('continuous_explore.yaml', 'continuous_course.yaml'):
                text = (profiles/name).read_text(encoding='utf8')
                for line in ('    continuous_oriented_footprint_enabled: true',
                             '    continuous_footprint_length_m: 0.40',
                             '    continuous_footprint_width_m: 0.30',
                             '    robot_radius_m: 0.20', '    safety_margin_m: 0.01',
                             '    turn_in_place_exit_deg: 30.0'):
                    self.assertIn(line, text)

    def test_reached_waypoint_does_not_invent_a_turn_to_atan2_zero(self):
        core = explorer(snapshot())
        pose = Pose2D(0., 0., math.pi/2.)
        value, mask = core._layers()
        core._footprint_context = (pose, value, mask)
        for point in ((0., 0.), (-.01, -.01)):
            result = core._finish(core._motion(pose, 'continuous_entry_tracking', point))
            self.assertFalse(result.should_stop)
            self.assertEqual(result.motion_mode, 'track')
            self.assertIsNone(result.target_yaw_rad)

    def test_small_bearing_departure_does_not_require_an_uncommanded_stationary_turn(self):
        cells = np.full((200, 200), FREE, dtype=np.int8)
        value = GridMapSnapshot(np.full(cells.shape, .1), np.ones(cells.shape, bool), cells, .01, (-1., -1.))
        value.classification[value.world_to_cell((-.235, .075))] = OCCUPIED
        core = explorer(value)
        pose = Pose2D(0., 0., 0.)
        target = (.5*math.cos(math.radians(20.)), .5*math.sin(math.radians(20.)))
        mask = (value.classification == FREE) & ~inflate_occupied(value, core.config.traversability)
        core._footprint_context = (pose, value, mask)
        self.assertTrue(footprint_arc_clear(value, mask, pose, target, **core._footprint_options()))
        self.assertFalse(footprint_turn_clear(value, pose, math.radians(20.),
                                              **core._footprint_options()))
        result = core._finish(core._motion(pose, 'continuous_revisit_pending_branch', target))
        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'track')

    def test_body_dimensions_reject_nonphysical_values(self):
        for kwargs in ({'footprint_length_m': 0.}, {'footprint_width_m': float('nan')},
                       {'footprint_width_m': 3.}, {'oriented_footprint_enabled': 1}):
            with self.assertRaises(ValueError):
                ContinuousConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
