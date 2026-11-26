"""Fixed half-turn and nearest-unvisited-junction integration regressions."""
from dataclasses import replace
import math
import unittest

import numpy as np

from test_turn_return import (mission, corridor, outbound, confirm, scan, payload,
                              InputMap, Pose2D, Pose, IntentEngine)
from navi_intent_core.exploration import FREE, OCCUPIED, UNKNOWN, GridMapSnapshot
from navi_intent_core.exploration.branch_memory import choose_branch, distance_to_trail
from navi_intent_core.exploration.turn_return import angle_error


def branches(blocked=False):
    cells = corridor().classification.copy()
    for left in (50, 90):  # junctions around x=3.5 and x=7.5
        cells[25:46, left:left+10] = FREE
        cells[46:, left:left+10] = UNKNOWN
    if blocked:
        cells[20:30, 105] = OCCUPIED
    return GridMapSnapshot(probability=np.where(cells == FREE, .1,
        np.where(cells == OCCUPIED, .9, .5)), observed=cells != UNKNOWN,
        classification=cells, resolution_m=.1, origin_xy=(-2., -2.5))


def branch_mission(snapshot=None):
    explorer = mission(snapshot if snapshot is not None else branches(),
        turnaround_fixed_180=True, resume_unexplored_branches=True,
        turnaround_tolerance_deg=3.)
    explorer.config = replace(explorer.config, planning_window_size_m=None,
        planner=replace(explorer.config.planner, prefer_forward_routes=True, heading_weight=1.5))
    return explorer


class FixedTurnTests(unittest.TestCase):
    def test_target_is_exactly_initial_turn_yaw_plus_pi_and_stays_locked(self):
        explorer = branch_mission()
        stamp = outbound(explorer)
        for i in range(1, 33):
            result = explorer.update(Pose2D(9.75, .05, .4), scan(stamp+i*.1))
            if explorer.mission_phase == 'turnaround':
                stamp += i*.1
                break
        self.assertEqual(result.motion_mode, 'turn_in_place')
        locked = result.target_yaw_rad
        self.assertAlmostEqual(abs(angle_error(locked, .4)), math.pi)
        self.assertAlmostEqual(explorer.initial_heading_yaw, 0.)
        # Moving during collection and forcing a fresh route cannot redefine
        # the half-turn reference. This changed the target in the old mode.
        for j, pose in enumerate((Pose2D(9.75, .15, .8), Pose2D(9.35, .05, 1.2))):
            result = explorer.update(pose, scan(stamp+(j+1)*.1))
            self.assertEqual(result.target_yaw_rad, locked)
            self.assertEqual(explorer._turn_start_yaw, .4)
        self.assertEqual(explorer.home_xy, (.05, .05))

    def test_half_turn_does_not_start_translation_at_old_15_degree_threshold(self):
        explorer = branch_mission()
        stamp = outbound(explorer)
        result, stamp = confirm(explorer, stamp)
        original_target = result.target_yaw_rad
        engine = IntentEngine()
        for degrees in (150., 165., 175., 176.):
            stamp += .1
            yaw = math.radians(degrees)
            result = explorer.update(Pose2D(9.75, .05, yaw), scan(stamp))
            out = payload(explorer, result, stamp)
            engine.ingest(out, stamp)
            advice = engine.sample(stamp, stamp, Pose(9.75, .05, yaw, stamp))
            self.assertEqual(explorer.mission_phase, 'turnaround')
            self.assertEqual(advice['vx_mps'], 0.)
            self.assertEqual(result.target_yaw_rad, original_target)
        result = explorer.update(Pose2D(9.75, .05, math.radians(178.)), scan(stamp+.1))
        self.assertEqual(explorer.mission_phase, 'backtracking_to_junction')
        self.assertEqual(result.motion_mode, 'track')


class BranchSelectionTests(unittest.TestCase):
    def test_polyline_distance_uses_segments_not_only_saved_points(self):
        d, projection = distance_to_trail([(5., .4), (5., 2.)], [(0., 0.), (10., 0.)])
        np.testing.assert_allclose(d, [.4, 2.])
        np.testing.assert_allclose(projection, [(5., 0.), (5., 0.)])

    def test_nearest_return_junction_is_selected_not_home_or_far_branch(self):
        explorer = branch_mission()
        stamp = outbound(explorer)
        _, stamp = confirm(explorer, stamp)
        self.assertEqual(explorer._return_goal_kind, 'junction')
        self.assertGreater(explorer._return_goal_xy[0], 7.)
        self.assertLess(explorer._return_goal_xy[0], 8.)
        self.assertGreater(explorer._branch_target.frontier_xy[1], 2.)
        self.assertEqual(explorer.home_xy, (.05, .05))

    def test_arrival_enters_branch_without_resetting_home_map_or_initial_heading(self):
        explorer = branch_mission()
        stamp = outbound(explorer)
        _, stamp = confirm(explorer, stamp)
        junction = explorer._return_goal_xy
        frontier = explorer._branch_target.frontier_xy
        original_map = explorer.grid
        explorer.update(Pose2D(9.75, .05, math.pi), scan(stamp+.1))
        decision = explorer.update(Pose2D(*junction, math.pi), scan(stamp+10.))
        self.assertEqual(explorer.mission_phase, 'exploring_branch')
        self.assertEqual(decision.reason, 'junction_reached_entering_unexplored_branch')
        decision = explorer.update(Pose2D(*frontier, math.pi/2), scan(stamp+20.))
        self.assertEqual(explorer.mission_phase, 'exploring')
        self.assertEqual(decision.reason, 'branch_entered_resume_exploration')
        self.assertIs(explorer.grid, original_map)
        self.assertEqual(explorer.home_xy, (.05, .05))
        self.assertEqual(explorer.initial_heading_yaw, 0.)
        # Actual movement down the selected arm makes it visited. The next
        # selection must use the other branch, even if the frontier IDs change.
        explorer._initialize_return(Pose2D(*frontier, math.pi/2))
        self.assertEqual(explorer._return_goal_kind, 'junction')
        self.assertLess(explorer._return_goal_xy[0], 4.)
        self.assertGreater(explorer._return_goal_xy[0], 3.)

    def test_blocked_branch_waits_and_does_not_silently_switch_goal_or_turn_yaw(self):
        explorer = branch_mission()
        stamp = outbound(explorer)
        result, stamp = confirm(explorer, stamp)
        goal, yaw = explorer._return_goal_xy, explorer._turn_yaw
        explorer.grid.value = branches(blocked=True)
        result = explorer.update(Pose2D(9.75, .05, 1.), scan(stamp+.1))
        self.assertTrue(result.should_stop)
        self.assertEqual(explorer.mission_phase, 'return_blocked')
        self.assertEqual(explorer._return_goal_xy, goal)
        self.assertEqual(explorer._turn_yaw, yaw)
        explorer.grid.value = branches()
        result = explorer.update(Pose2D(9.75, .05, 1.), scan(stamp+.2))
        self.assertFalse(result.should_stop)
        self.assertEqual(result.target_yaw_rad, yaw)

    def test_no_remaining_branch_falls_back_to_home_and_excludes_outside_apron(self):
        explorer = branch_mission(corridor())
        stamp = outbound(explorer)
        result, _ = confirm(explorer, stamp)
        self.assertEqual(result.motion_mode, 'turn_in_place')
        self.assertEqual(explorer._return_goal_kind, 'home')
        self.assertEqual(explorer._return_goal_xy, explorer.home_xy)

    def test_nearby_parallel_unknown_passage_across_wall_is_not_marked_visited(self):
        cells = np.full((25, 55), OCCUPIED, dtype=np.int8)
        cells[5:10, 5:49] = FREE
        cells[11:16, 5:49] = FREE
        cells[5:16, 40:49] = FREE
        cells[11:16, :5] = UNKNOWN
        snapshot = GridMapSnapshot(probability=np.where(cells == FREE, .1,
            np.where(cells == OCCUPIED, .9, .5)), observed=cells != UNKNOWN,
            classification=cells, resolution_m=.1, origin_xy=(0., 0.))
        explorer = branch_mission(snapshot)
        target = choose_branch(snapshot, cells == FREE, Pose2D(3.05, .75, 0.),
            [(1.05, .75), (4.55, .75)], (1.05, .75), 0., explorer.config)
        self.assertIsNotNone(target)
        self.assertGreater(target.junction_xy[0], 4.)
        self.assertLess(target.frontier_xy[0], 1.)
        self.assertGreater(target.frontier_xy[1], 1.)

    def test_closed_loop_turn_backtrack_then_enter_selected_branch(self):
        explorer = branch_mission()
        stamp = outbound(explorer)
        decision, stamp = confirm(explorer, stamp)
        target = explorer._branch_target.frontier_xy
        engine = IntentEngine()
        x, y, yaw = 9.75, .05, 0.
        phases = set()
        for _ in range(1800):
            phases.add(explorer.mission_phase)
            if decision.reason == 'branch_entered_resume_exploration':
                break
            engine.ingest(payload(explorer, decision, stamp), stamp)
            out = engine.sample(stamp, stamp, Pose(x, y, yaw, stamp))
            if explorer.mission_phase == 'turnaround':
                self.assertEqual(out['vx_mps'], 0.)
            self.assertNotEqual(explorer.mission_phase, 'home_reached')
            v, w, dt = out['vx_mps'], out['wz_rps'], .1
            if abs(w) > 1e-12:
                x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
                y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
            else:
                x += v*dt*math.cos(yaw)
                y += v*dt*math.sin(yaw)
            yaw += w*dt
            stamp += dt
            decision = explorer.update(Pose2D(x, y, yaw), scan(stamp))
        else:
            self.fail(f'branch entry not completed: {explorer.mission_phase}, {decision.reason}')
        self.assertTrue({'turnaround', 'backtracking_to_junction', 'exploring_branch'} <= phases)
        self.assertLessEqual(math.hypot(x-target[0], y-target[1]), .25)
        self.assertEqual(explorer.home_xy, (.05, .05))
        self.assertEqual(explorer.initial_heading_yaw, 0.)


if __name__ == '__main__':
    unittest.main()
