"""A rear route that passed admission remains one continuous turn action."""
from dataclasses import replace
import math
import unittest
from unittest.mock import patch

from test_route_alignment import scene
from test_continuous_mission import frame
import test_junction_geometry_integration as integration
from navi_intent_core.exploration import Pose2D


class RearRouteTurnCommitTests(unittest.TestCase):
    def make(self, degrees=146.):
        value = scene(.02, (-1.01, -1.01), 101)
        pose = Pose2D(0., 0., 0.)
        yaw = math.radians(degrees)
        waypoint = (.45*math.cos(yaw), .45*math.sin(yaw))
        explorer, mask = integration.JunctionGeometryIntegrationTests().make(
            value, waypoint)
        explorer._route_cache['source_stamp'] = 100.
        explorer._selected_id = 'return_route'
        explorer._last_sensor_stamp = 100.
        raw = explorer._motion(
            pose, 'continuous_revisit_pending_branch', waypoint=waypoint)
        return explorer, value, mask, pose, raw

    @staticmethod
    def sample(explorer, value, mask, pose, raw, stamp):
        explorer._last_sensor_stamp = stamp
        return explorer._finish(
            explorer._guard_tracking_route(pose, raw, value, mask))

    def test_admitted_rear_turn_keeps_target_and_direction_across_new_sweeps(self):
        ex, value, mask, pose, raw = self.make()
        with patch.object(ex, '_turn_clear', return_value=True) as sweep:
            first = self.sample(ex, value, mask, pose, raw, 100.)
        self.assertEqual(sweep.call_count, 1)  # _finish must not check it twice.
        self.assertEqual(first.motion_mode, 'turn_in_place')
        action = ex._tracking_action
        self.assertTrue(action['turn_admitted'])
        target, direction = action['turn_target_yaw'], action['turn_direction']

        # A same-owner replan crosses the +/-pi presentation boundary.  The
        # old code recomputed the complete remaining sweep and could stop here.
        candidate_yaw = math.radians(-146.)
        candidate = replace(raw, waypoint_xy=(
            .45*math.cos(candidate_yaw), .45*math.sin(candidate_yaw)))
        pose = replace(pose, yaw=math.radians(5.))
        with patch.object(ex, '_turn_clear', return_value=False) as sweep:
            second = self.sample(ex, value, mask, pose, candidate, 100.1)
        sweep.assert_not_called()
        self.assertFalse(second.should_stop)
        self.assertEqual(second.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(second.target_yaw_rad, target)
        self.assertEqual(second.turn_direction, direction)
        self.assertEqual(ex._tracking_action['waypoint'], raw.waypoint_xy)

    def test_one_blocked_rectangle_frame_stops_but_preserves_admitted_turn(self):
        ex, value, mask, pose, raw = self.make()
        with patch.object(ex, '_turn_clear', return_value=True):
            self.sample(ex, value, mask, pose, raw, 100.)
        action = ex._tracking_action
        target, direction = action['turn_target_yaw'], action['turn_direction']
        with patch(
            'navi_intent_core.exploration.continuous_mission.footprint_pose_clear',
            return_value=False), patch.object(ex, '_turn_clear', return_value=True) as sweep:
            result = self.sample(ex, value, mask, pose, raw, 100.1)
        sweep.assert_not_called()
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_turn_footprint_rechecking')
        self.assertIs(ex._tracking_action, action)
        self.assertEqual(action['blocked_scan_count'], 1)
        self.assertAlmostEqual(action['turn_target_yaw'], target)
        self.assertEqual(action['turn_direction'], direction)

        # Re-evaluating the same sensor stamp cannot provide new clearance,
        # even if another callback happens to recompute a clear verdict.
        with patch.object(ex, '_turn_clear', return_value=False) as sweep:
            duplicate_clear = self.sample(ex, value, mask, pose, raw, 100.1)
        sweep.assert_not_called()
        self.assertTrue(duplicate_clear.should_stop)
        self.assertEqual(duplicate_clear.reason,
                         'continuous_turn_footprint_rechecking')
        self.assertEqual(action['blocked_scan_count'], 1)

        # A fresh clear frame resumes the exact same transaction.
        with patch.object(ex, '_turn_clear', return_value=False) as sweep:
            resumed = self.sample(ex, value, mask, pose, raw, 100.2)
        sweep.assert_not_called()
        self.assertFalse(resumed.should_stop)
        self.assertEqual(resumed.motion_mode, 'turn_in_place')
        self.assertAlmostEqual(resumed.target_yaw_rad, target)
        self.assertEqual(resumed.turn_direction, direction)
        self.assertNotIn('blocked_scan_count', action)

    def test_three_blocked_rectangle_frames_reject_admitted_turn(self):
        ex, value, mask, pose, raw = self.make()
        with patch.object(ex, '_turn_clear', return_value=True):
            self.sample(ex, value, mask, pose, raw, 100.)
        with patch(
            'navi_intent_core.exploration.continuous_mission.footprint_pose_clear',
            return_value=False):
            first = self.sample(ex, value, mask, pose, raw, 100.1)
            duplicate = self.sample(ex, value, mask, pose, raw, 100.1)
            second = self.sample(ex, value, mask, pose, raw, 100.2)
            third = self.sample(ex, value, mask, pose, raw, 100.3)
        self.assertEqual(first.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual(duplicate.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual(second.reason, 'continuous_turn_footprint_rechecking')
        self.assertEqual(third.reason, 'continuous_turn_footprint_blocked')
        self.assertIsNone(ex._tracking_action)

    def test_confirmed_block_is_not_re_admitted_in_same_inactive_update(self):
        ex, value, mask, pose, raw = self.make()
        ex.continuous_config = replace(
            ex.continuous_config, oriented_footprint_enabled=True)
        ex.base.output = raw
        blocked = dict(center_clear=True, rectangle_clear=True,
                       stationary_disk_clear=False)
        with patch.object(ex, '_refresh_ledger'), \
             patch.object(ex, '_choose_pending', return_value=raw):
            previous = ex.update(pose, frame(100.0))
            self.assertFalse(previous.should_stop)
            self.assertTrue(ex._tracking_action['turn_admitted'])
            results = []
            with patch.object(ex, '_current_turn_pose_verdicts',
                              return_value=blocked):
                for stamp in (100.1, 100.2, 100.3):
                    # Motion feedback reports a stopped frame as inactive.
                    ex.set_control_active(not previous.should_stop)
                    previous = ex.update(pose, frame(stamp))
                    results.append(previous)
        self.assertEqual([result.reason for result in results], [
            'continuous_turn_footprint_rechecking',
            'continuous_turn_footprint_rechecking',
            'continuous_turn_footprint_blocked'])
        self.assertTrue(results[-1].should_stop)
        self.assertIsNone(ex._tracking_action)
        self.assertEqual(ex._phase, 'waiting')
        self.assertEqual(ex._last_tracking_rejection['scan_stamp_s'], 100.3)

    def test_confirmed_block_stays_stopped_on_duplicate_sensor_stamp(self):
        ex, value, mask, pose, raw = self.make()
        ex.continuous_config = replace(
            ex.continuous_config, oriented_footprint_enabled=True)
        ex.base.output = raw
        blocked = dict(center_clear=True, rectangle_clear=True,
                       stationary_disk_clear=False)
        with patch.object(ex, '_refresh_ledger'), \
             patch.object(ex, '_choose_pending', return_value=raw):
            previous = ex.update(pose, frame(100.0))
            with patch.object(ex, '_current_turn_pose_verdicts',
                              return_value=blocked):
                for stamp in (100.1, 100.2, 100.3):
                    ex.set_control_active(not previous.should_stop)
                    previous = ex.update(pose, frame(stamp))
                self.assertEqual(previous.reason,
                                 'continuous_turn_footprint_blocked')
                ex.set_control_active(not previous.should_stop)
                duplicate = ex.update(pose, frame(100.3))
        self.assertTrue(duplicate.should_stop)
        self.assertEqual(duplicate.reason,
                         'continuous_turn_footprint_blocked')
        self.assertEqual(ex._phase, 'waiting')
        self.assertIsNone(ex._tracking_action)

    def test_confirmed_admitted_turn_enters_recovery_before_reselection(self):
        ex, value, mask, pose, raw = self.make()
        ex.continuous_config = replace(
            ex.continuous_config, oriented_footprint_enabled=True)
        ex.base.output = raw
        blocked = dict(center_clear=True, rectangle_clear=True,
                       stationary_disk_clear=False)
        with patch.object(ex, '_refresh_ledger'), \
             patch.object(ex, '_choose_pending', return_value=raw):
            previous = ex.update(pose, frame(100.0))
            owner = ex._tracking_action['owner']
            self.assertFalse(previous.should_stop)
            self.assertTrue(ex._tracking_action['turn_admitted'])
            with patch.object(ex, '_current_turn_pose_verdicts',
                              return_value=blocked):
                for stamp in (100.1, 100.2, 100.3):
                    ex.set_control_active(not previous.should_stop)
                    previous = ex.update(pose, frame(stamp))
                self.assertEqual(previous.reason,
                                 'continuous_turn_footprint_blocked')
                self.assertIsNone(ex._tracking_action)
                self.assertEqual(ex._phase, 'waiting')
                self.assertIsNone(ex._failed_turn_yaw)
                self.assertTrue(ex._recovery_point_failed(raw.waypoint_xy))
                ex.set_control_active(not previous.should_stop)
                recovered = ex.update(pose, frame(100.4))
        self.assertNotEqual(recovered.reason,
                            'continuous_turn_footprint_rechecking')
        action = ex._tracking_action
        self.assertFalse(action is not None
                         and action['owner'] == owner
                         and action.get('turn_admitted', False))

    def test_confirmed_turn_retries_after_bounded_quarantine_when_clear(self):
        ex, value, mask, pose, raw = self.make()
        ex.continuous_config = replace(
            ex.continuous_config, oriented_footprint_enabled=True)
        ex.base.output = raw
        clock = ex._clock
        blocked = dict(center_clear=True, rectangle_clear=True,
                       stationary_disk_clear=False)
        with patch.object(ex, '_refresh_ledger'), \
             patch.object(ex, '_choose_pending', return_value=raw), \
             patch.object(ex, '_select_forward_recovery', return_value=None):
            clock.t = 0.0
            previous = ex.update(pose, frame(100.0))
            owner = ex._tracking_action['owner']
            with patch.object(ex, '_current_turn_pose_verdicts',
                              return_value=blocked):
                for elapsed in (0.1, 0.2, 0.3):
                    clock.t = elapsed
                    ex.set_control_active(not previous.should_stop)
                    previous = ex.update(pose, frame(100.0 + elapsed))
            self.assertEqual(previous.reason,
                             'continuous_turn_footprint_blocked')
            self.assertEqual(ex._phase, 'waiting')
            self.assertIsNone(ex._tracking_action)
            self.assertIsNone(ex._failed_turn_yaw)
            self.assertTrue(ex._recovery_point_failed(raw.waypoint_xy))
            clock.t = ex.continuous_config.recovery_retry_s + 5.0
            ex.set_control_active(not previous.should_stop)
            retried = ex.update(pose, frame(125.0))
        self.assertEqual(ex._recovery_failed_targets, [])
        self.assertFalse(retried.should_stop)
        self.assertEqual(retried.motion_mode, 'turn_in_place')
        self.assertIsNone(ex._phase)
        self.assertEqual(ex._tracking_action['owner'], owner)
        self.assertTrue(ex._tracking_action['turn_admitted'])

    def test_admitted_turn_releases_to_existing_advance_phase(self):
        ex, value, mask, pose, raw = self.make()
        with patch.object(ex, '_turn_clear', return_value=True):
            self.sample(ex, value, mask, pose, raw, 100.)
        target = ex._tracking_action['turn_target_yaw']
        pose = replace(pose, yaw=target-math.radians(20.))
        result = self.sample(ex, value, mask, pose, raw, 100.1)
        self.assertFalse(result.should_stop)
        self.assertEqual(result.motion_mode, 'track')
        self.assertEqual(ex._tracking_action['phase'], 'advance')
        self.assertIsNone(ex._tracking_action['turn_target_yaw'])
        self.assertEqual(ex._tracking_action['turn_direction'], 0)
        self.assertFalse(ex._tracking_action['turn_admitted'])

    def test_realign_after_advance_requires_a_new_complete_sweep(self):
        ex, value, mask, pose, raw = self.make()
        with patch.object(ex, '_turn_clear', return_value=True):
            self.sample(ex, value, mask, pose, raw, 100.)
        target = ex._tracking_action['turn_target_yaw']
        pose = replace(pose, yaw=target-math.radians(20.))
        self.sample(ex, value, mask, pose, raw, 100.1)
        self.assertEqual(ex._tracking_action['phase'], 'advance')

        # If fresh geometry makes translation unavailable, this is a new turn
        # admission. It must not inherit the completed near-reversal permit.
        with patch.object(ex, '_arc_clear', return_value=False), \
             patch.object(ex, '_turn_clear', return_value=False) as sweep:
            result = self.sample(ex, value, mask, pose, raw, 100.2)
        self.assertGreaterEqual(sweep.call_count, 1)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_turn_footprint_blocked')

    def test_subthreshold_turn_retains_complete_sweep_revalidation(self):
        ex, value, mask, pose, raw = self.make(degrees=120.)
        with patch.object(ex, '_turn_clear', return_value=True):
            first = self.sample(ex, value, mask, pose, raw, 100.)
        self.assertEqual(first.motion_mode, 'turn_in_place')
        self.assertIsNone(ex._tracking_action['turn_target_yaw'])
        self.assertFalse(ex._tracking_action['turn_admitted'])
        pose = replace(pose, yaw=math.radians(5.))
        with patch.object(ex, '_turn_clear', return_value=False) as sweep:
            second = self.sample(ex, value, mask, pose, raw, 100.1)
        self.assertGreaterEqual(sweep.call_count, 1)
        self.assertTrue(second.should_stop)
        self.assertEqual(second.reason, 'continuous_turn_footprint_blocked')

    def test_owner_change_does_not_inherit_admission(self):
        ex, value, mask, pose, raw = self.make()
        with patch.object(ex, '_turn_clear', return_value=True):
            self.sample(ex, value, mask, pose, raw, 100.)
        ex._selected_id = 'different_route'
        candidate = replace(raw, waypoint_xy=(raw.waypoint_xy[0],
                                               -raw.waypoint_xy[1]))
        with patch.object(ex, '_turn_clear', return_value=False):
            result = self.sample(ex, value, mask, pose, candidate, 100.1)
        self.assertTrue(result.should_stop)
        self.assertEqual(result.reason, 'continuous_turn_footprint_blocked')


if __name__ == '__main__':
    unittest.main()
