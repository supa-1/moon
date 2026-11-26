"""Estimator-correction gate tests; transport doubles only, no ROS or SDK."""
import ast
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/navi_intent_ros'))
from navi_intent_ros.lio_quality import LioQualityConfig, LioQualityGate
from navi_intent_ros.intent_core import INTENT_V1_FIELDS, IntentConfig, IntentEngine
from navi_intent_ros.scan_validity import ScanValidityConfig, ScanValidityGate
from navi_intent_ros.epoch_tf import EpochTransformBuffer
from test_output_callbacks import CallbackTests as _Callbacks, quality_json, TfMissing, twist, planner_session_fields
callback_setup = _Callbacks.setUp
del _Callbacks


class LioQualityTests(unittest.TestCase):
    def ready(self):
        gate = LioQualityGate()
        for i, stamp in enumerate((100., 100.1, 100.2), 1):
            gate.ingest_json(quality_json(stamp, i), stamp, stamp)
        self.assertIsNone(gate.reason(100.2, 100.2))
        return gate

    def test_missing_report_blocks_by_default_and_three_frames_restore(self):
        gate = LioQualityGate()
        self.assertTrue(gate.config.required)
        self.assertEqual(gate.reason(100., 100.), 'waiting_for_quality')
        for i, stamp in enumerate((100., 100.1, 100.2), 1):
            gate.ingest_json(quality_json(stamp, i), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, i == 3)

    def test_zero_matches_and_prediction_only_report_block_immediately(self):
        cases = (
            dict(valid=False, corrected=False, reason='zero_effective_points',
                 effective_points=0, match_ratio=0., mean_residual_m=None),
            dict(valid=True, corrected=False, reason='imu_prediction_only'),
            dict(valid=True, corrected=True, effective_points=0, match_ratio=0.),
        )
        for changes in cases:
            with self.subTest(changes=changes):
                gate = self.ready()
                gate.ingest_json(quality_json(100.3, 4, **changes), 100.3, 100.3)
                self.assertIsNotNone(gate.reason(100.3, 100.3))

    def test_malformed_and_nonfinite_reports_block_without_exception(self):
        cases = ['{', 'null', '[]', '{}', quality_json(100.3, 4, schema='other'),
                 quality_json(float('nan'), 4), quality_json(100.3, True),
                 quality_json(100.3, 4, valid='true'),
                 quality_json(100.3, 4, source_stamp_s=float('inf')),
                 quality_json(100.3, 4, match_ratio=float('nan')),
                 quality_json(100.3, 4, mean_residual_m=-1.),
                 quality_json(100.3, 4, pose_information_ratio=float('inf'))]
        for raw in cases:
            with self.subTest(raw=raw):
                gate = self.ready()
                gate.ingest_json(raw, 100.3, 100.3)
                self.assertEqual(gate.reason(100.3, 100.3), 'malformed_quality')

    def test_missing_metric_or_wrong_frame_rejected(self):
        gate = self.ready()
        value = json.loads(quality_json(100.3, 4))
        del value['corrected']
        gate.ingest_json(json.dumps(value), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3), 'malformed_quality')
        gate.ingest_json(quality_json(100.3, 4, body_frame='base_link'), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3), 'frame_mismatch')

    def test_silence_blocks_even_if_ros_clock_frozen(self):
        gate = self.ready()
        self.assertEqual(gate.reason(100.2, 100.71), 'reception_expired')

    def test_replayed_source_or_sequence_never_refreshes_reception(self):
        for frozen_field in ('sequence', 'source_stamp_s'):
            with self.subTest(frozen_field=frozen_field):
                gate = self.ready()
                for i in range(7):
                    value = json.loads(quality_json(100.2+i*.001, 4+i))
                    value[frozen_field] = 3 if frozen_field == 'sequence' else 100.2
                    gate.ingest_json(json.dumps(value), 100.25, 100.3+i*.1)
                self.assertEqual(gate.reason(100.25, 100.9), 'reception_expired')

    def test_bad_duplicate_blocks_without_waiting_for_timeout(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.2, 3, valid=False, corrected=False,
                                     reason='zero_effective_points'), 100.21, 100.21)
        self.assertEqual(gate.reason(100.21, 100.21), 'zero_effective_points')
        gate.ingest_json(quality_json(100.2, 3), 100.22, 100.22)
        self.assertIsNotNone(gate.reason(100.22, 100.22))

    def test_old_source_new_publication_and_future_reports_do_not_recover(self):
        for changes in (dict(source_stamp_s=99.), dict(stamp_s=99.),
                        dict(source_stamp_s=101.), dict(stamp_s=101.)):
            with self.subTest(changes=changes):
                gate = self.ready()
                gate.ingest_json(quality_json(100.3, 4, **changes), 100.3, 100.3)
                self.assertIsNotNone(gate.reason(100.3, 100.3))

    def test_data_age_expires_even_if_report_received_just_now(self):
        gate = self.ready()
        self.assertEqual(gate.reason(101., 100.3), 'source_data_stale')

    def test_gap_before_timer_starts_three_frame_recovery(self):
        gate = self.ready()
        for i, stamp in enumerate((101., 101.1, 101.2), 4):
            gate.ingest_json(quality_json(stamp, i), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, i == 6)

    def test_failed_correction_requires_three_new_frames(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.3, 4, corrected=False), 100.3, 100.3)
        for i, stamp in enumerate((100.4, 100.5, 100.6), 5):
            gate.ingest_json(quality_json(stamp, i), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, i == 7)

    def test_failed_frame_identity_cannot_be_replayed_for_recovery(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.3, 4, corrected=False), 100.3, 100.3)
        gate.ingest_json(quality_json(100.3, 4), 100.31, 100.31)
        for i, stamp in enumerate((100.4, 100.5), 5):
            gate.ingest_json(quality_json(stamp, i), stamp, stamp)
            self.assertIsNotNone(gate.reason(stamp, stamp))
        gate.ingest_json(quality_json(100.6, 7), 100.6, 100.6)
        self.assertIsNone(gate.reason(100.6, 100.6))

    def test_source_regression_blocks_and_cannot_renew_good_age(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.1, 4), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3),
                         'localization_restart_detected_restart_navigation_required')

    def test_explicit_same_session_lower_sequence_is_a_replay_not_a_restart(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.3, 0), 100.3, 100.3)
        self.assertIsNone(gate.reason(100.3, 100.3))
        self.assertEqual(gate.snapshot(100.3, 100.3)['replayed_report_count'], 1)
        self.assertEqual(gate._last_sequence, 3)
        self.assertEqual(gate._good_received, 100.2)
        gate.ingest_json(quality_json(100.4, 4), 100.4, 100.4)
        self.assertIsNone(gate.reason(100.4, 100.4))

    def test_ros_clock_backward_requires_navigation_restart(self):
        gate = self.ready()
        expected = 'localization_restart_detected_restart_navigation_required'
        self.assertEqual(gate.reason(10., 100.3), expected)
        for i, stamp in enumerate((10., 10.1, 10.2), 1):
            gate.ingest_json(quality_json(stamp, i), stamp, 100.3+i*.1)
            self.assertEqual(gate.reason(stamp, 100.3+i*.1), expected)

    def test_invalid_initialization_keeps_reason_with_unavailable_metrics(self):
        gate = LioQualityGate()
        gate.ingest_json(quality_json(100., 1, source_stamp_s=0., valid=False,
            corrected=False, reason='initializing_imu', effective_points=None,
            downsampled_points=None, match_ratio=None, mean_residual_m=None,
            pose_information_ratio=None), 100., 100.)
        self.assertEqual(gate.reason(100., 100.), 'initializing_imu')

    def test_corrected_report_needs_finite_positive_information(self):
        for value in (None, 0., 1.1):
            with self.subTest(value=value):
                gate = self.ready()
                gate.ingest_json(quality_json(100.3, 4, pose_information_ratio=value), 100.3, 100.3)
                self.assertEqual(gate.reason(100.3, 100.3), 'pose_information_unavailable')

    def test_null_source_initialization_preserves_reason_without_counting_a_frame(self):
        gate = LioQualityGate()
        gate.ingest_json(quality_json(100., 7, source_stamp_s=None, valid=False,
            corrected=False, reason='initializing_before_sync', effective_points=None,
            downsampled_points=None, match_ratio=None, mean_residual_m=None,
            pose_information_ratio=None), 100., 100.)
        self.assertEqual(gate.reason(100., 100.), 'initializing_before_sync')
        self.assertIsNone(gate._last_source)
        for sequence, stamp in enumerate((100.1, 100.2, 100.3), 8):
            gate.ingest_json(quality_json(stamp, sequence), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, sequence == 10)

    def test_null_source_explicit_restart_preserves_cpp_reason_and_latches(self):
        gate = LioQualityGate()
        reason = 'lidar_timestamp_restart_required'
        gate.ingest_json(quality_json(100., 1, source_stamp_s=None, valid=False,
            corrected=False, reason=reason, restart_required=True,
            effective_points=None, downsampled_points=None, match_ratio=None,
            mean_residual_m=None, pose_information_ratio=None), 100., 100.)
        self.assertEqual(gate.reason(100., 100.), reason)
        for sequence, stamp in enumerate((100.1, 100.2, 100.3), 2):
            gate.ingest_json(quality_json(stamp, sequence), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp), reason)

    def test_null_source_valid_rejected_and_invalid_still_checks_sequence(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.3, 4, source_stamp_s=None), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3), 'malformed_quality')
        gate.ingest_json(quality_json(100.3, 2, source_stamp_s=None, valid=False,
                                    corrected=False), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3), 'malformed_quality')

    def test_forward_clock_jump_and_monotonic_reversal_block(self):
        self.assertEqual(self.ready().reason(110., 100.3), 'source_data_stale')
        self.assertEqual(self.ready().reason(100.3, 99.), 'reception_expired')

    def test_configuration_validated(self):
        for options in (dict(required='true'), dict(max_age_s=0),
                        dict(recovery_frames=0), dict(global_frame='/camera_init')):
            with self.assertRaises(ValueError):
                LioQualityConfig(**options)


class QualityOutputIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.mono = 100.
        self.clock_patch = patch.object(time, 'monotonic', side_effect=lambda: self.mono)
        self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        callback_setup(self)
        self.last_scan_time = self.ns
        self.node.tf_buffer.lookup_transform = lambda *args: NS(
            header=NS(stamp=NS(sec=self.ns//1_000_000_000, nanosec=self.ns%1_000_000_000)),
            transform=NS(translation=NS(x=0., y=0.), rotation=NS(x=0., y=0., z=0., w=1.)))

    def advance(self, seconds=.1):
        self.ns += round(seconds*1e9)
        self.mono += seconds

    def publish_current(self, mode='track'):
        if self.ns > self.last_scan_time:
            for offset in (20_000_000, 10_000_000, 0):
                stamp = self.ns-offset
                self.node.on_scan(NS(header=NS(frame_id='base_link', stamp=NS(
                    sec=stamp//1_000_000_000, nanosec=stamp%1_000_000_000)),
                    range_min=.05, range_max=8., angle_min=-1., angle_increment=.01, ranges=[1.]*16))
            self.last_scan_time = self.ns
        plan = dict(state='track', should_stop=False, reason='current_plan',
                    scan_stamp_s=self.ns*1e-9, global_frame='odom', base_frame='base_link',
                    waypoint_xy=[1., 0.], motion_mode=mode)
        if mode == 'turn_in_place':
            plan.update(target_yaw_rad=1., target_yaw_tolerance_rad=.05, turn_direction=1)
        elif mode == 'back_up':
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
        self.assertEqual((result['speed_mps'], result['vx_mps'], result['vy_mps'], result['wz_rps']), (0., 0., 0., 0.))
        for key in ('relative_direction_rad', 'relative_direction_deg', 'target_distance_m',
                    'target_body_x_m', 'target_body_y_m', 'goal_xy'):
            self.assertIsNone(result[key])

    def test_no_quality_blocks_fresh_tf_plan_and_scan(self):
        self.node.lio_quality_gate = LioQualityGate()
        result = self.publish_current()
        self.assert_stopped(result)
        self.assertEqual(result['reason'], 'localization_quality: waiting_for_quality')

    def test_quality_dropout_stops_translation_rotation_and_recovery_outputs(self):
        for mode in ('track', 'turn_in_place', 'back_up'):
            with self.subTest(mode=mode):
                self.setUp()
                before = self.publish_current(mode)
                self.assertTrue(before['valid'])
                self.assertGreater(abs(before['vx_mps'])+abs(before['wz_rps']), 0.)
                self.advance(.6)
                after = self.publish_current(mode)
                self.assert_stopped(after)
                self.assertIn('localization_quality:', after['reason'])

    def test_actual_callbacks_wait_three_frames_after_failed_correction(self):
        self.advance()
        self.node.on_lio_quality(NS(data=quality_json(self.ns*1e-9, 4,
            valid=False, corrected=False, reason='zero_effective_points', effective_points=0)))
        self.assert_stopped(self.publish_current('turn_in_place'))
        for sequence in (5, 6, 7):
            self.advance()
            self.node.on_lio_quality(NS(data=quality_json(self.ns*1e-9, sequence)))
            result = self.publish_current('turn_in_place')
            if sequence < 7:
                self.assert_stopped(result)
            else:
                self.assertTrue(result['valid'])
                self.assertGreater(result['wz_rps'], 0.)

    def test_bad_json_callback_clears_public_direction_and_speed(self):
        self.assertTrue(self.publish_current()['valid'])
        self.node.on_lio_quality(NS(data='broken json'))
        result = self.publish_current()
        self.assert_stopped(result)
        self.assertEqual(result['reason'], 'localization_quality: malformed_quality')

    def test_existing_plan_or_tf_failure_remains_primary(self):
        self.node.lio_quality_gate = LioQualityGate()
        def no_tf(*args):
            raise TfMissing()
        self.node.tf_buffer.lookup_transform = no_tf
        self.assertEqual(self.publish_current()['reason'], 'waiting_for_valid_tf')
        self.node.on_status(NS(data='broken plan'))
        self.node.publish_intent()
        result = json.loads(self.messages[-1].data)
        self.assert_stopped(result)
        self.assertEqual(result['reason'], 'malformed_planner_json')


class QualityWiringTests(unittest.TestCase):
    def test_actual_constructor_requires_small_best_effort_quality_subscription(self):
        subscriptions = []
        class FakeNode:
            def __init__(self, name):
                self.params = {}
            def declare_parameter(self, key, value, descriptor):
                self.params[key] = value
            def get_parameter(self, key):
                return NS(value=self.params[key])
            def create_publisher(self, *args):
                return NS(publish=lambda value: None)
            def create_subscription(self, kind, topic, callback, qos):
                result = NS(kind=kind, topic=topic, callback=callback, qos=qos)
                subscriptions.append(result)
                return result
            def create_service(self, *args):
                return NS()
            def create_timer(self, *args):
                return NS()
            def get_logger(self):
                return NS(info=lambda message: None)
        tree = ast.parse((ROOT/'src/navi_intent_ros/navi_intent_ros/intent_node.py').read_text())
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        scope = dict(Node=FakeNode, IntentConfig=IntentConfig, IntentEngine=IntentEngine,
                     ScanValidityConfig=ScanValidityConfig, ScanValidityGate=ScanValidityGate,
                     LioQualityConfig=LioQualityConfig, LioQualityGate=LioQualityGate,
                     ParameterDescriptor=NS, math=math, Buffer=NS, Duration=NS,
                     EpochTransformBuffer=EpochTransformBuffer,
                     TransformListener=lambda *args: NS(), TwistStamped=twist,
                     String=NS, LaserScan=NS, SetBool=NS, QoSProfile=NS,
                     ReliabilityPolicy=NS(BEST_EFFORT='best_effort'))
        exec(compile(ast.Module(body=[owner], type_ignores=[]), '<actual output constructor>', 'exec'), scope)
        node = scope['IntentNode']()
        quality = next(sub for sub in subscriptions if sub.topic == '/fast_lio/localization_status')
        self.assertEqual((quality.qos.depth, quality.qos.reliability), (1, 'best_effort'))
        self.assertEqual(quality.callback, node.on_lio_quality)
        self.assertTrue(node.lio_quality_gate.config.required)
        self.assertEqual(node.lio_quality_gate.config.recovery_frames, 3)

    def test_root_and_nested_profiles_enable_identical_quality_parameters(self):
        paths = list((ROOT/'src/navi_intent_ros/config').glob('*.yaml'))
        paths += list((ROOT.parent/'profiles').glob('continuous_*.yaml'))
        self.assertEqual(len(paths), 10)
        expected = dict(lio_quality_required='true',
            lio_quality_topic='/fast_lio/localization_status',
            lio_quality_reception_timeout_s='0.50', lio_quality_max_age_s='0.50',
            lio_quality_future_tolerance_s='0.05', lio_quality_recovery_frames='3',
            lio_quality_global_frame='camera_init', lio_quality_body_frame='body')
        for path in paths:
            with self.subTest(path=path):
                actual = dict(line.strip().split(': ', 1) for line in path.read_text(encoding='utf-8').splitlines()
                              if line.strip().startswith('lio_quality_'))
                self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
