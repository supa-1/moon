"""Measured entry progress, target stability and live obstacle revalidation."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from test_continuous_mission import Base, Clock, frame, snapshot
from navi_intent_core.exploration import Pose2D, OCCUPIED, UNKNOWN
from navi_intent_core.exploration.types import TraversabilityConfig
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


class EntryCommitmentTests(unittest.TestCase):
    def make(self):
        base, clock = Base(), Clock()
        base.config = replace(base.config, entry_distance_m=.5)
        ex = ContinuousExplorer(base, ContinuousConfig(startup_min_scans=1,
            known_unvisited_routes_enabled=False), clock)
        ex._add_branch('side', (.05, .45), 'frontier')
        ex._add_branch('rear', (-.35, -.05), 'frontier')
        ex.set_control_active(False)
        return ex, base, clock

    def step(self, ex, clock, t, pose=None):
        clock.t = t
        return ex.update(pose or Pose2D(0., 0., 0.), frame(100.+t))

    def test_preview_does_not_consume_entry_or_select_side_branch(self):
        ex, base, clock = self.make()
        first = self.step(ex, clock, 0.)
        goal = ex._entry_goal_xy
        for index in range(1, 31):
            if index == 20:
                ex.set_control_active(True)
            decision = self.step(ex, clock, index*.1)
            self.assertEqual(decision.reason, 'continuous_entry_tracking')
            self.assertEqual(ex._entry_goal_xy, goal)
            self.assertGreater(decision.waypoint_xy[0], .2)
            self.assertLess(abs(decision.waypoint_xy[1]), .15)
            self.assertIsNone(ex._selected_id)
            self.assertTrue(ex._entry_active())
        self.assertEqual(len(ex._ledger), 2)
        self.assertEqual(base.grid.scan_count, 31)
        self.step(ex, clock, 3.1, Pose2D(.25, 0., 0.))
        self.assertTrue(ex._entry_active())
        self.step(ex, clock, 3.2, Pose2D(.50, 0., 0.))
        self.assertFalse(ex._entry_active())
        self.assertTrue(any(item['id'] == 'side' for item in ex._ledger))

    def test_sitting_to_standing_shift_reanchors_before_takeover(self):
        ex, base, clock = self.make()
        first = self.step(ex, clock, 0., Pose2D(0., 0., 0.))
        self.assertEqual(first.reason, 'continuous_entry_tracking')
        # Field log 2026-11-09: standing moved the LiDAR/body estimate about
        # 14 cm backwards before the motion relay acquired control.
        for index in range(1, 15):
            preview = self.step(ex, clock, index*.1, Pose2D(-index*.01, 0., 0.))
        self.assertEqual(preview.reason, 'continuous_entry_tracking')
        self.assertFalse(preview.should_stop)
        self.assertLessEqual(ex._entry_gate.origin[0], -.12)
        self.assertGreaterEqual(ex._entry_gate.progress_m, -.02)
        self.assertEqual(ex._home, ex._entry_gate.origin)
        self.assertEqual(ex._actual_trail, [ex._home])
        self.assertFalse(ex._travelled_away)
        ex.set_control_active(True)
        self.step(ex, clock, 1.5, Pose2D(-.14, 0., 0.))
        self.assertTrue(ex._entry_active())
        self.step(ex, clock, 1.6, Pose2D(ex._home[0]+.50, 0., 0.))
        self.assertFalse(ex._entry_active())
        self.assertLessEqual(ex._home[0], -.12)

    def test_gradual_preactivation_yaw_shift_retargets_from_new_heading(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0., Pose2D(0., 0., 0.))
        first_goal = ex._entry_goal_xy
        for angle_deg in range(1, 11):
            decision = self.step(ex, clock, angle_deg*.1,
                                 Pose2D(0., 0., math.radians(angle_deg)))
        self.assertFalse(decision.should_stop)
        self.assertGreaterEqual(math.degrees(ex._entry_gate.yaw), 8.)
        self.assertNotEqual(ex._entry_goal_xy, first_goal)
        goal_yaw = math.atan2(ex._entry_goal_xy[1], ex._entry_goal_xy[0])
        self.assertLess(abs(math.atan2(math.sin(goal_yaw-ex._entry_gate.yaw),
                                      math.cos(goal_yaw-ex._entry_gate.yaw))),
                        math.radians(ex.config.entry_half_angle_deg))

    def test_watchdog_pause_after_takeover_does_not_reanchor_entry(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0., Pose2D(0., 0., 0.))
        ex.set_control_active(True)
        self.step(ex, clock, .1, Pose2D(.10, 0., 0.))
        ex.set_control_active(False)
        paused = self.step(ex, clock, .2, Pose2D(.05, 0., 0.))
        self.assertFalse(paused.should_stop)
        self.assertEqual(ex._entry_gate.origin, (0., 0.))
        self.assertAlmostEqual(ex._entry_gate.progress_m, .05)
        self.assertEqual(ex._home, (0., 0.))

    def test_inactive_mission_after_entry_release_does_not_reanchor_home(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0., Pose2D(0., 0., 0.))
        ex._entry_gate.released = True
        ex.set_control_active(False)
        self.step(ex, clock, .1, Pose2D(.50, 0., 0.))
        self.assertEqual(ex._entry_gate.origin, (0., 0.))
        self.assertEqual(ex._home, (0., 0.))
        self.assertEqual(ex._actual_trail[-1], (.50, 0.))

    def test_subthreshold_preactivation_noise_keeps_anchor_goal_and_trail(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0., Pose2D(0., 0., 0.))
        anchor, goal = ex._entry_gate.origin, ex._entry_goal_xy
        trail = list(ex._actual_trail)
        ledger = list(ex._ledger)
        for index, sign in enumerate((1., -1., 1., -1.), 1):
            self.step(ex, clock, index*.1,
                      Pose2D(sign*.019, 0., sign*math.radians(1.9)))
        self.assertEqual(ex._entry_gate.origin, anchor)
        self.assertEqual(ex._home, anchor)
        self.assertEqual(ex._entry_goal_xy, goal)
        self.assertEqual(ex._actual_trail, trail)
        self.assertEqual(ex._ledger, ledger)

    def test_explicit_return_never_reanchors_preactivation_home(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0., Pose2D(0., 0., 0.))
        ex.request_return_home()
        self.step(ex, clock, .1, Pose2D(-.14, 0., 0.))
        self.assertEqual(ex._entry_gate.origin, (0., 0.))
        self.assertEqual(ex._home, (0., 0.))

    def test_one_frame_obstacle_waits_persistent_obstacle_retargets_inward(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0.)
        goal = ex._entry_goal_xy
        cells = base.grid.value.classification.copy()
        cells[base.grid.value.world_to_cell(goal)] = OCCUPIED
        base.grid.value = snapshot(cells)
        blocked = self.step(ex, clock, .1)
        self.assertTrue(blocked.should_stop)
        self.assertEqual(ex._entry_goal_xy, goal)
        self.assertEqual(blocked.reason, 'continuous_entry_route_temporarily_blocked')
        base.grid.value = snapshot()
        recovered = self.step(ex, clock, .2)
        self.assertFalse(recovered.should_stop)
        self.assertEqual(ex._entry_goal_xy, goal)
        base.grid.value = snapshot(cells)
        for index in range(3, 10):
            result = self.step(ex, clock, index*.1)
        self.assertFalse(result.should_stop)
        self.assertNotEqual(ex._entry_goal_xy, goal)
        self.assertGreater(ex._entry_goal_xy[0], .3)
        self.assertEqual(ex._planning_metrics['entry_retargets'], 1)
        self.assertEqual(len(ex._ledger), 2)

    def test_slow_yaw_alignment_does_not_reverse_before_translation(self):
        ex, base, clock = self.make()
        self.step(ex, clock, 0.)  # Initial inward reference is world +x.
        ex.set_control_active(True)
        engine = IntentEngine(IntentConfig(max_speed_mps=.05, max_yaw_rate_rps=.1))
        x, y, yaw, signs = 0., 0., -1.2, []
        translated = False
        for index in range(1, 450):
            t, stamp = index*.1, 100.+index*.1
            result = self.step(ex, clock, t, Pose2D(x, y, yaw))
            metadata = ex.mission_metadata(False)
            engine.ingest(dict(state=result.state.value, reason=result.reason,
                should_stop=result.should_stop, scan_stamp_s=stamp,
                global_plan_stamp_s=metadata['global_plan_stamp_s'],
                route_revalidated=metadata['route_revalidated'],
                revalidation_stamp_s=metadata['revalidation_stamp_s'],
                revalidation_pose_stamp_s=stamp, global_frame='odom', base_frame='base_link',
                waypoint_xy=result.waypoint_xy, motion_mode=result.motion_mode,
                target_yaw_rad=result.target_yaw_rad,
                target_yaw_tolerance_rad=result.target_yaw_tolerance_rad,
                turn_direction=result.turn_direction), t)
            advice = engine.sample(stamp, t, Pose(x, y, yaw, stamp))
            v, w = advice['vx_mps'], advice['wz_rps']
            if not translated and abs(w) > .001:
                signs.append(math.copysign(1., w))
            translated |= abs(v) > .001
            x += v*.1*math.cos(yaw)
            y += v*.1*math.sin(yaw)
            yaw += w*.1
            if not ex._entry_active():
                break
        self.assertTrue(translated)
        self.assertTrue(signs)
        self.assertEqual(set(signs), {1.})
        self.assertGreaterEqual(x, .5)
        self.assertFalse(ex._entry_active())

    def test_takeover_freezes_recovery_deadline_and_debt(self):
        base, clock = Base(), Clock()
        ex = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False), clock)
        self.step(ex, clock, 0.)
        self.assertEqual(ex._phase, 'forward')
        target = ex._recovery_target
        ex._recovery_cycles = 1
        phase_elapsed = ex._time-ex._phase_since
        ex.set_control_active(False)
        for t in (1., 10., 50.):
            self.step(ex, clock, t)
            self.assertEqual(ex._phase, 'forward')
            self.assertEqual(ex._recovery_cycles, 1)
            self.assertAlmostEqual(ex._time-ex._phase_since, phase_elapsed)
        ex.set_control_active(True)
        self.step(ex, clock, 50.1)
        self.assertEqual(ex._recovery_target, target)
        ex.set_control_active(False)
        before_pause = ex._time-ex._phase_since
        clock.t = 90.
        ex.set_control_active(True)
        self.assertAlmostEqual(ex._time-ex._phase_since, before_pause)
        ex.set_control_active(False)
        self.step(ex, clock, 90.2, Pose2D(1., 0., 0.))
        self.assertNotEqual(ex._recovery_target, target)

    def test_finite_scan_preview_uses_local_work_and_preserves_ledger(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
        from all_branches_probe import make_explorer, PhysicalCave, Scanner
        clock = Clock()
        ex, _ = make_explorer(clock)
        ex.set_control_active(False)
        ex._add_branch('retained_side', (.05, .45), 'frontier')
        scanner = Scanner(PhysicalCave('short_side'))
        with patch.object(ex.base, 'update', side_effect=AssertionError('legacy global plan')), \
                patch.object(ex, '_global_layers', side_effect=AssertionError('global layers')):
            for index in range(40):
                clock.t = index*.1
                pose = Pose2D(0., 0., 0.)
                scan = scanner.scan(pose, 100.+clock.t)
                self.assertGreater(np.count_nonzero(np.isfinite(scan.ranges_m)), 100)
                result = ex.update(pose, scan)
        self.assertEqual(result.reason, 'continuous_entry_tracking')
        self.assertEqual(ex.grid.scan_count, 40)
        self.assertEqual(ex._planning_metrics['ledger_refreshes'], 0)
        self.assertEqual(len(ex._ledger), 1)
        self.assertLessEqual(ex._planning_metrics['entry_window_cells'], 41*41)

    def test_entry_forward_recovery_stays_inside_entry_travel_region(self):
        ex, base, clock = self.make()
        ex.set_control_active(True)
        self.step(ex, clock, 0.)
        result = self.step(ex, clock, 4.1)
        self.assertIn(result.motion_mode, ('track', 'turn_in_place'))
        if not result.should_stop:
            self.assertGreater(ex._recovery_target[0], 0.)
            self.assertTrue(ex._entry_gate.travel_point_allowed(ex._recovery_target))
            if result.motion_mode == 'turn_in_place':
                self.assertEqual(result.reason, 'continuous_forward_route_align')
                clock.t = 4.2
                aligned_pose = Pose2D(0., 0., result.target_yaw_rad)
                result = ex.update(aligned_pose, frame(104.2))
                # A clear aligned route resumes immediately, with no settle
                # delay. The entry travel mask continues to own its geometry.
                self.assertEqual(result.motion_mode, 'track')
                self.assertEqual(ex.mission_metadata(False)['revalidation_stamp_s'], 104.2)
            self.assertTrue(ex._entry_gate.travel_point_allowed(result.waypoint_xy))
        self.assertTrue(ex._entry_active())
        self.assertEqual(len(ex._ledger), 2)

    def test_entry_blocked_start_does_not_reverse_across_travel_boundary(self):
        ex, base, clock = self.make()
        base.config = replace(base.config, traversability=TraversabilityConfig(.25, .03))
        self.step(ex, clock, 0.)
        cells = base.grid.value.classification.copy()
        cells[:, 12] = OCCUPIED
        base.grid.value = snapshot(cells)
        ex.set_control_active(True)
        result = self.step(ex, clock, 4.1, Pose2D(.05, .05, 0.))
        self.assertTrue(result.should_stop)
        self.assertIsNone(result.target_yaw_rad)
        self.assertTrue(ex._entry_active())

    def test_existing_entry_recovery_waits_when_current_free_route_disappears(self):
        ex, base, clock = self.make()
        ex.set_control_active(True)
        self.step(ex, clock, 0.)
        self.step(ex, clock, 4.1)
        self.assertEqual(ex._phase, 'forward')
        base.grid.value = snapshot(np.full((70, 90), UNKNOWN, dtype=np.int8))
        for t in (4.2, 20., 50.):
            result = self.step(ex, clock, t)
            self.assertTrue(result.should_stop)
            self.assertIsNone(result.target_yaw_rad)
            self.assertEqual(ex._phase, 'waiting')
        self.assertTrue(np.all(base.grid.value.classification == UNKNOWN))

    def test_stop_feedback_does_not_bypass_entry_recovery_cooldown(self):
        ex, base, clock = self.make()
        ex.continuous_config = replace(ex.continuous_config, stuck_s=.5,
            alignment_grace_s=.5, recovery_target_timeout_s=1., recovery_retry_s=5.)
        ex.set_control_active(True)
        waiting_since = None
        checked = 0
        for index in range(100):
            result = self.step(ex, clock, index*.1)
            if (waiting_since is None and result.should_stop
                    and ex._recovery_failure_count >= 2):
                waiting_since = clock.t
            if waiting_since is not None and clock.t < waiting_since+4.5:
                self.assertTrue(result.should_stop)
                self.assertNotEqual(result.reason, 'continuous_entry_tracking')
                checked += 1
            ex.set_control_active(not result.should_stop)
        self.assertIsNotNone(waiting_since)
        self.assertGreater(checked, 40)


if __name__ == '__main__':
    unittest.main()
