"""Offline scan-availability regressions; no ROS or robot connection."""
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_ros.scan_validity import ScanValidityConfig, ScanValidityGate
from navi_intent_ros.intent_core import INTENT_V1_FIELDS
from navi_intent_ros.lio_quality import LioQualityGate
from test_output_callbacks import CallbackTests as _Callbacks, quality_json, planner_session_fields
callback_setup = _Callbacks.setUp
del _Callbacks


def scan(stamp, ranges=None, frame='base_link'):
    ns = round(stamp*1e9)
    return NS(header=NS(frame_id=frame, stamp=NS(sec=ns//1_000_000_000, nanosec=ns%1_000_000_000)),
              range_min=.05, range_max=8., angle_min=-math.pi, angle_increment=.01,
              ranges=[1.] * 16 if ranges is None else ranges)


class ScanValidityTests(unittest.TestCase):
    def ready(self):
        gate = ScanValidityGate()
        for stamp in (100., 100.1, 100.2):
            gate.ingest(scan(stamp), stamp, stamp)
        self.assertIsNone(gate.reason(100.2, 100.2))
        return gate

    def test_absent_then_requires_three_distinct_frames(self):
        gate = ScanValidityGate()
        self.assertEqual(gate.reason(100., 100.), 'waiting_for_scan_observations')
        for i, stamp in enumerate((100., 100.1, 100.2)):
            gate.ingest(scan(stamp), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, i == 2)

    def test_empty_nan_inf_and_too_few_returns_block_immediately(self):
        for ranges in ([], [float('nan')]*360, [float('inf')]*360,
                       [float('-inf')]*360, [1.]*7+[float('nan')]*353,
                       [.001]*360, [9.]*360):
            with self.subTest(count=len(ranges), first=ranges[:1]):
                gate = self.ready()
                gate.ingest(scan(100.3, ranges), 100.3, 100.3)
                self.assertEqual(gate.reason(100.3, 100.3), 'scan_observation_insufficient_returns')

    def test_partial_scan_with_enough_real_returns_remains_usable(self):
        gate = ScanValidityGate()
        for stamp in (100., 100.1, 100.2):
            gate.ingest(scan(stamp, [1.]*8+[float('nan')]*352), stamp, stamp)
        self.assertIsNone(gate.reason(100.2, 100.2))

    def test_silence_timeout_even_with_frozen_ros_clock(self):
        gate = self.ready()
        self.assertEqual(gate.reason(100.2, 100.71), 'scan_observation_reception_expired')

    def test_duplicate_stamps_do_not_refresh_reception_or_recovery(self):
        gate = self.ready()
        for mono in (100.3, 100.4, 100.5, 100.6, 100.7, 100.8):
            gate.ingest(scan(100.2), 100.2, mono)
        self.assertEqual(gate.reason(100.2, 100.8), 'scan_observation_reception_expired')
        gate.ingest(scan(100.21), 100.21, 100.81)
        self.assertIsNotNone(gate.reason(100.21, 100.81))

    def test_duplicate_bad_content_stops_immediately(self):
        gate = self.ready()
        gate.ingest(scan(100.2, [float('inf')]*360), 100.21, 100.21)
        self.assertEqual(gate.reason(100.21, 100.21), 'scan_observation_insufficient_returns')
        gate.ingest(scan(100.2), 100.22, 100.22)
        self.assertIsNotNone(gate.reason(100.22, 100.22))

    def test_reception_gap_before_timer_also_requires_three_new_frames(self):
        gate = self.ready()
        for index, stamp in enumerate((101., 101.1, 101.2)):
            gate.ingest(scan(stamp), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, index == 2)

    def test_freshly_delivered_old_header_does_not_refresh_good_data(self):
        gate = self.ready()
        gate.ingest(scan(100.21), 101., 100.3)
        self.assertEqual(gate.reason(101., 100.3), 'scan_observation_data_stale')

    def test_future_header_and_invalid_metadata_do_not_count_for_recovery(self):
        gate = self.ready()
        gate.ingest(scan(100.5), 100.3, 100.3)
        self.assertIsNotNone(gate.reason(100.3, 100.3))
        bad = scan(100.4)
        bad.angle_increment = float('nan')
        gate.ingest(bad, 100.4, 100.4)
        self.assertEqual(gate.reason(100.4, 100.4), 'scan_observation_metadata_invalid')
        gate.ingest(scan(100.45, frame='body'), 100.45, 100.45)
        self.assertEqual(gate.reason(100.45, 100.45), 'scan_observation_frame_mismatch')

    def test_scan_stamp_regression_blocks_without_rebasing_world_clock(self):
        gate = self.ready()
        gate.ingest(scan(100.1), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3), 'scan_observation_stamp_regressed')

    def test_ros_clock_reversal_needs_three_new_epoch_frames(self):
        gate = self.ready()
        self.assertEqual(gate.reason(10., 100.3), 'scan_clock_changed_waiting_for_frames')
        for i, stamp in enumerate((10., 10.1, 10.2)):
            gate.ingest(scan(stamp), stamp, 100.3+i*.1)
            self.assertEqual(gate.reason(stamp, 100.3+i*.1) is None, i == 2)

    def test_hard_forward_clock_jump_blocks_cached_scan(self):
        gate = self.ready()
        self.assertEqual(gate.reason(110., 100.3), 'scan_observation_data_stale')

    def test_failure_does_not_overwrite_existing_plan_or_pose_reason(self):
        gate = ScanValidityGate()
        for reason in ('planner_frame_mismatch', 'pose_data_stale', 'paused_by_request'):
            result = gate.apply(dict(valid=False, reason=reason, vx_mps=0., vy_mps=0., wz_rps=0.), 100., 100.)
            self.assertEqual(result['reason'], reason)
            self.assertFalse(result['valid'])


class ScanOutputIntegrationTests(unittest.TestCase):
    def setUp(self):
        callback_setup(self)
        self.node.scan_gate = ScanValidityGate()
        self.node.lio_quality_gate = LioQualityGate()
        self.quality_sequence = 0
        self.mono = 100.
        self.clock_patch = patch.object(time, 'monotonic', side_effect=lambda: self.mono)
        self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        self.node.tf_buffer.lookup_transform = lambda *args: NS(
            header=NS(stamp=NS(sec=self.ns//1_000_000_000, nanosec=self.ns%1_000_000_000)),
            transform=NS(translation=NS(x=0., y=0.), rotation=NS(x=0., y=0., z=0., w=1.)))

    def advance(self, seconds=.1):
        self.ns += round(seconds*1e9)
        self.mono += seconds

    def ready(self):
        for _ in range(3):
            self.advance()
            self.node.on_scan(scan(self.ns*1e-9))

    def publish_fresh_plan_and_tf(self, mode='track'):
        # This suite isolates scan failures. Keep the independent correction
        # report current using actual valid frames, never disable its gate.
        for offset in (.02, .01, 0.):
            self.quality_sequence += 1
            self.node.on_lio_quality(NS(data=quality_json(
                self.ns*1e-9-offset, self.quality_sequence)))
        plan = dict(state='track', should_stop=False, reason='fresh_test_plan',
                    scan_stamp_s=self.ns*1e-9, global_frame='odom', base_frame='base_link',
                    waypoint_xy=[1., 0.], motion_mode=mode)
        if mode == 'turn_in_place':
            plan.update(target_yaw_rad=1., target_yaw_tolerance_rad=.05, turn_direction=1)
        if mode == 'back_up':
            plan['waypoint_xy'] = [-1., 0.]
        plan.update(planner_session_fields(self.ns))
        self.node.on_status(NS(data=json.dumps(plan)))
        self.node.publish_intent()
        result = json.loads(self.messages[-1].data)
        self.assertEqual(tuple(result), INTENT_V1_FIELDS)
        command = self.twists[-1].twist
        self.assertEqual((result['vx_mps'], result['vy_mps'], result['wz_rps']),
                         (command.linear.x, command.linear.y, command.angular.z))
        return result

    def assert_stopped(self, result):
        self.assertFalse(result['valid'])
        self.assertEqual((result['vx_mps'], result['vy_mps'], result['wz_rps']), (0., 0., 0.))
        self.assertIsNone(result['goal_xy'])

    def test_fresh_plan_and_tf_cannot_hide_scan_dropout_then_three_frame_recovery(self):
        self.ready()
        self.assertGreater(self.publish_fresh_plan_and_tf()['vx_mps'], 0.)
        self.advance(.6)
        self.assert_stopped(self.publish_fresh_plan_and_tf())
        for i in range(3):
            self.advance()
            self.node.on_scan(scan(self.ns*1e-9))
            result = self.publish_fresh_plan_and_tf()
            if i < 2:
                self.assert_stopped(result)
            else:
                self.assertTrue(result['valid'])
                self.assertGreater(result['vx_mps'], 0.)

    def test_invalid_scan_also_stops_turn_and_recovery_suggestions(self):
        for mode in ('turn_in_place', 'back_up'):
            with self.subTest(mode=mode):
                self.ready()
                before = self.publish_fresh_plan_and_tf(mode)
                self.assertTrue(before['valid'])
                self.assertGreater(abs(before['vx_mps'])+abs(before['wz_rps']), 0.)
                self.advance()
                self.node.on_scan(scan(self.ns*1e-9, [float('inf')]*360))
                after = self.publish_fresh_plan_and_tf(mode)
                self.assert_stopped(after)
                self.assertEqual(after['reason'], 'scan_observation_insufficient_returns')

    def test_freeze_replayed_scan_does_not_refresh_output(self):
        self.ready()
        original = scan(self.ns*1e-9)
        for _ in range(7):
            self.advance()
            self.node.on_scan(original)
            output = self.publish_fresh_plan_and_tf()
        self.assert_stopped(output)


if __name__ == '__main__':
    unittest.main()
