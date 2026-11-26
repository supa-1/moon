import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import tempfile
import threading
import time
from types import SimpleNamespace as NS
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/navi_intent_ros'))
from navi_intent_ros.debug_log import DebugCollector, DebugWriter, _Handler, motion_kind

spec = importlib.util.spec_from_file_location('debug_summary_tool', ROOT/'tools/summarize_debug.py')
summary_tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary_tool)


class Capture:
    def __init__(self):
        self.rows = []
        self.directory = Path('test-session')
    def submit(self, row):
        self.rows.append(json.loads(json.dumps(row)))
        return True
    def status(self):
        return dict(written=len(self.rows), dropped=0, error=None)
    def close(self):
        return True


def wait_until(predicate, timeout=2.):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.01)
    return predicate()


class DiagnosticLogicTests(unittest.TestCase):
    def setUp(self):
        self.sink, self.now = Capture(), [10.]
        self.collector = DebugCollector(self.sink, clock=lambda: self.now[0], wall_clock=lambda: 1000.)

    def test_turn_is_not_misreported_as_zero_motion(self):
        for number, (vx, wz) in enumerate(((0., .1), (0., 0.), (-.1, .03)), 1):
            self.collector.ingest_json('intent', json.dumps(dict(valid=True, sequence=number,
                reason='test', vx_mps=vx, vy_mps=0., wz_rps=wz)), 100.)
        changes = [r['payload']['current']['advice_motion'] for r in self.sink.rows if r['kind']=='state_change']
        self.assertEqual(changes, ['turning', 'zero', 'reverse'])
        self.assertEqual(len([r for r in self.sink.rows if r['kind']=='intent']), 3)
        self.assertEqual(motion_kind(dict(valid=False, vx_mps=.5)), 'invalid')

    def test_status_sample_is_bounded_but_state_changes_are_immediate(self):
        for _ in range(10):
            self.collector.ingest_json('status', '{"strategy":"track", "pending_count":2}')
        self.collector.ingest_json('status', '{"strategy":"track", "pending_count":1}')
        self.assertEqual(sum(r['kind']=='status' for r in self.sink.rows), 1)
        self.assertEqual(sum(r['kind']=='state_change' for r in self.sink.rows), 2)
        self.now[0] += 1.
        self.collector.ingest_json('status', '{"strategy":"track", "pending_count":1}')
        self.assertEqual(sum(r['kind']=='status' for r in self.sink.rows), 2)

    def test_takeover_receipt_and_acknowledged_status_remain_distinct(self):
        self.collector.command('control_active', False)
        self.collector.ingest_json('status', '{"control_active":true}')
        self.assertFalse(self.sink.rows[0]['payload']['data'])
        self.assertTrue(self.collector.latest['status']['control_active'])

    def test_heartbeat_reports_missing_streams_and_measured_rates(self):
        self.now[0] += 1.
        empty = self.collector.heartbeat(100.)
        self.assertIsNone(empty['receipt_age_s']['intent'])
        for _ in range(20):
            self.collector.ingest_json('intent', '{"valid":true}')
        self.now[0] += 1.
        live = self.collector.heartbeat(101.)
        self.assertEqual(live['receipt_rate_hz']['intent'], 20.)
        self.now[0] += 3.
        self.assertIn('intent', self.collector.heartbeat(104.)['no_recent_messages'])

    def test_bad_message_and_sequence_reset_are_visible_without_crash(self):
        self.collector.ingest_json('intent', '[]')
        self.collector.ingest_json('status', '{incomplete')
        for sequence in (1, 4, 1):
            self.collector.ingest_json('intent', json.dumps(dict(sequence=sequence)))
        self.assertEqual(sum(r['kind']=='malformed_message' for r in self.sink.rows), 2)
        self.assertEqual(sum(r['kind']=='intent_sequence_gap' for r in self.sink.rows), 2)

    def test_nonfinite_json_values_are_null_and_clock_reset_is_reported(self):
        self.collector.ingest_json('status', '{"distance":NaN}')
        self.assertIsNone(self.collector.latest['status']['distance'])
        self.collector.heartbeat(100.)
        self.now[0] += 1.
        self.collector.heartbeat(2.)
        self.assertEqual(self.sink.rows[-2]['kind'], 'ros_clock_backwards')

    def test_estimator_metrics_sampled_at_two_hz_with_complete_unknown_fields(self):
        for index in range(20):
            self.now[0] = 10. + index * .125
            data = dict(schema='fastlio-quality-v1', valid=True, corrected=True,
                reason='lidar_corrected', localization_session_id='lio-1',
                session_started_s=50., source_stamp_s=100.+index*.125,
                sequence=index, effective_points=40+index, match_ratio=.25,
                new_recovery_metric=dict(counter=index, matrix=[1., 2., 3.]))
            self.collector.ingest_json('localization_status', json.dumps(data))
        samples = [r for r in self.sink.rows if r['kind']=='localization_status']
        self.assertEqual(len(samples), 5)
        self.assertEqual([r['payload']['sequence'] for r in samples], [0, 4, 8, 12, 16])
        for row in samples:
            self.assertEqual(row['payload']['new_recovery_metric']['counter'], row['payload']['sequence'])
            self.assertEqual(row['payload']['localization_session_id'], 'lio-1')
        self.assertEqual(self.collector.counts['localization_status'], 20)
        self.assertEqual(sum(r['kind']=='state_change' for r in self.sink.rows), 1)

    def test_estimator_transition_immediate_without_scan_or_odometry(self):
        # Corrected streams arrived, then ceased; estimator diagnostics still
        # arrive independently and explain why those streams stopped.
        self.collector.observation('scan', {'stamp_s': 100.})
        self.collector.observation('odometry', {'stamp_s': 100.})
        cases = [dict(valid=True, corrected=True, reason='lidar_corrected', localization_session_id='lio-1'),
                 dict(valid=False, corrected=False, reason='zero_effective_points', localization_session_id='lio-1'),
                 dict(valid=False, corrected=False, reason='zero_effective_points', localization_session_id='lio-2')]
        for index, data in enumerate(cases):
            self.now[0] = 12.8 + index * .05
            self.collector.ingest_json('localization_status', json.dumps(data))
        self.assertEqual(sum(r['kind']=='localization_status' for r in self.sink.rows), 3)
        self.now[0] = 13.
        health = self.collector.heartbeat()
        self.assertEqual(health['receipt_age_s']['scan'], 3.)
        self.assertEqual(health['receipt_age_s']['odometry'], 3.)
        self.assertIn('scan', health['no_recent_messages'])
        self.assertIn('odometry', health['no_recent_messages'])
        self.assertAlmostEqual(health['receipt_age_s']['localization_status'], .1)
        self.assertNotIn('localization_status', health['no_recent_messages'])
        self.assertEqual(health['receipt_rate_hz']['localization_status'], 1.)

    def test_estimator_malformed_data_does_not_refresh_last_valid_json(self):
        self.collector.ingest_json('localization_status', '{"valid":true,"reason":"lidar_corrected"}')
        self.now[0] += 3.
        for raw in ('{', '[]', 'null'):
            self.collector.ingest_json('localization_status', raw)
        health = self.collector.heartbeat()
        self.assertEqual(health['receipt_age_s']['localization_status'], 0.)
        self.assertEqual(health['json_receipt_age_s']['localization_status'], 3.)
        self.assertEqual(health['malformed_messages']['localization_status'], 3)
        self.assertEqual(sum(r['kind']=='malformed_message' for r in self.sink.rows), 3)
        self.assertTrue(self.collector.latest['localization_status']['valid'])

    def test_estimator_reason_and_validity_changes_do_not_wait_for_sample_timer(self):
        self.collector.ingest_json('localization_status', '{"valid":false,"corrected":false,"reason":"initializing"}')
        self.now[0] += .01
        self.collector.ingest_json('localization_status', '{"valid":false,"corrected":false,"reason":"recovering"}')
        self.now[0] += .01
        self.collector.ingest_json('localization_status', '{"valid":true,"corrected":true,"reason":"recovering"}')
        self.assertEqual(sum(r['kind']=='localization_status' for r in self.sink.rows), 3)

    def test_estimator_recovery_phase_is_immediate_but_counters_are_sampled(self):
        for index, phase in enumerate(('normal', 'normal', 'candidate', 'candidate', 'accepted')):
            self.now[0] = 10. + index * .05
            self.collector.ingest_json('localization_status', json.dumps(dict(
                valid=False, corrected=False, reason='recovery', recovery_phase=phase,
                recovery_good_frames=index, correction_loss_s=index*.05)))
        samples = [row['payload'] for row in self.sink.rows if row['kind']=='localization_status']
        self.assertEqual([row['recovery_phase'] for row in samples], ['normal', 'candidate', 'accepted'])
        self.assertEqual([row['recovery_good_frames'] for row in samples], [0, 2, 4])

    def test_motion_status_sampling_and_transition_preserve_sdk_feedback(self):
        for index in range(20):
            self.now[0] = 10. + index * .125
            self.collector.ingest_json('motion_status', json.dumps(dict(
                execute=True, reason='tracking', measured_body_velocity=[.25+index*.001, 0., 0.],
                source='sdk', source_stamp_s=100.+index*.125, future_field={'foo': index})))
        samples = [row['payload'] for row in self.sink.rows if row['kind']=='motion_status']
        self.assertEqual(len(samples), 5)
        self.assertEqual(samples[0]['measured_body_velocity'], [.25, 0., 0.])
        self.assertEqual(samples[-1]['future_field'], {'foo': 16})
        self.now[0] += .01
        self.collector.ingest_json('motion_status', '{"execute":false,"reason":"disabled"}')
        self.assertEqual(sum(row['kind']=='motion_status' for row in self.sink.rows), 6)


class DebugWriterTests(unittest.TestCase):
    def test_rotation_limits_files_retains_metadata_and_latest_sequence(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DebugWriter(directory, max_bytes=1024, keep_files=3)
            collector = DebugCollector(writer)
            collector.emit('session_start', dict(config='original-profile'))
            for index in range(100):
                collector.emit('intent', dict(valid=True, vx_mps=0., vy_mps=0., wz_rps=.1, pad='x'*120))
            self.assertTrue(writer.close())
            files = summary_tool.log_files(directory)
            self.assertEqual(len(files), 3)
            self.assertTrue(all(p.stat().st_size <= 1024 for p in files))
            data = json.loads((Path(directory)/'session.json').read_text())
            self.assertEqual(data['payload']['config'], 'original-profile')
            lines = [json.loads(line) for p in files for line in p.read_text().splitlines()]
            self.assertEqual(lines[-1]['sequence'], 101)
            report = summary_tool.summarize(directory)
            self.assertEqual(report['advice_motion_counts']['turning'], len(lines))
            self.assertEqual(report['log_sequence_discontinuities'], 0)

    def test_queue_overflow_is_bounded_while_disk_open_is_blocked(self):
        entered, release = threading.Event(), threading.Event()
        def factory(*args, **kwargs):
            entered.set()
            release.wait(2.)
            return _Handler(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            writer = DebugWriter(directory, queue_size=2, handler_factory=factory)
            self.assertTrue(entered.wait(1.))
            self.assertTrue(writer.submit(dict(a=1)))
            self.assertTrue(writer.submit(dict(a=2)))
            self.assertFalse(writer.submit(dict(a=3)))
            self.assertEqual(writer.status()['dropped'], 1)
            release.set()
            self.assertTrue(writer.close())

    def test_transient_mount_failure_retries_and_records_queued_data(self):
        count = [0]
        def factory(*args, **kwargs):
            count[0] += 1
            if count[0] == 1:
                raise OSError('temporary mount absent')
            return _Handler(*args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            writer = DebugWriter(directory, handler_factory=factory)
            writer.submit(dict(value=12))
            self.assertTrue(wait_until(lambda: writer.status()['written']==1))
            self.assertTrue(writer.close())
            self.assertIsNotNone(writer.status()['last_error'])
            self.assertIsNone(writer.status()['error'])

    def test_permanent_disk_error_reports_incomplete_close(self):
        def factory(*args, **kwargs):
            raise OSError('disk unavailable')
        with tempfile.TemporaryDirectory() as directory:
            writer = DebugWriter(directory, handler_factory=factory)
            writer.submit(dict(value=12))
            self.assertTrue(wait_until(lambda: writer.status()['write_errors'] > 0))
            self.assertFalse(writer.close())
            self.assertIn('disk unavailable', writer.status()['error'])
            self.assertEqual(writer.status()['queued'], 1)

    def test_oversize_records_are_flagged_and_partial_lines_are_tolerated(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DebugWriter(directory, max_record_bytes=1024)
            collector = DebugCollector(writer)
            collector.emit('status', dict(large='x'*10000))
            self.assertTrue(writer.close())
            with (Path(directory)/'debug.jsonl').open('a') as out:
                out.write('{incomplete\n')
            result = summary_tool.summarize(directory)
            self.assertEqual(result['truncated_records'], 1)
            self.assertEqual(result['malformed_lines'], 1)

    def test_estimator_diagnostics_survive_async_writer_and_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DebugWriter(directory)
            collector = DebugCollector(writer)
            source = dict(schema='fastlio-quality-v1', valid=False, corrected=False,
                          reason='zero_effective_points', effective_points=0,
                          source_stamp_s=100., localization_session_id='source-session',
                          session_started_s=90., mean_residual_m=None,
                          future_recovery_details={'attempt': 3, 'candidate': [1, 2, 3]})
            collector.ingest_json('localization_status', json.dumps(source))
            collector.ingest_json('motion_status', '{"execute":true,"source":"sdk","measured_vx":0.25}')
            collector.heartbeat(101.)
            self.assertTrue(writer.close())
            result = summary_tool.summarize(directory)
            self.assertEqual(result['last_localization_status'], source)
            self.assertEqual(result['localization_sample_reasons'], {'zero_effective_points': 1})
            self.assertEqual(result['last_motion_status']['measured_vx'], .25)
            self.assertIn('scan', result['last_heartbeat']['no_recent_messages'])


class DebugAdapterTests(unittest.TestCase):
    def test_actual_node_subscribes_read_only_and_records_scan_odometry_commands(self):
        sink = Capture()
        class FakeNode:
            def __init__(self, name):
                self.params, self.subscriptions = {}, {}
            def declare_parameter(self, key, value):
                self.params[key] = value
            def get_parameter(self, key):
                return NS(value=self.params[key])
            def create_subscription(self, typ, topic, callback, qos):
                self.subscriptions[topic] = callback
            def create_timer(self, period, callback):
                self.timer = callback
            def get_clock(self):
                return NS(now=lambda: NS(nanoseconds=100_000_000_000))
            def get_logger(self):
                return NS(info=lambda *args: None, warning=lambda *args: None)
            def destroy_node(self):
                return True
        tree = ast.parse((ROOT/'src/navi_intent_ros/navi_intent_ros/debug_recorder_node.py').read_text())
        definitions = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and getattr(n, 'name', '')!='main']
        scope = dict(Node=FakeNode, DebugCollector=DebugCollector, DebugWriter=NS(new_session=lambda *a, **k: sink),
                     Path=Path, hashlib=hashlib, platform=platform, sys=sys, math=math,
                     Bool=bool, String=str, LaserScan=object, Odometry=object, qos_profile_sensor_data=object())
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<actual debug adapter>', 'exec'), scope)
        node = scope['DebugRecorderNode']()
        self.assertEqual(len(node.subscriptions), 9)
        self.assertEqual(set(node.subscriptions), {'/navi/intent', '/navi/planner/status', '/navi/scan',
            '/Odometry', '/fast_lio/localization_status', '/navi/planner/control_active',
            '/navi/planner/return_home', '/navi/planner/external_stop', '/navi/motion/status'})
        node.subscriptions['/fast_lio/localization_status'](NS(data='{"valid":false,"reason":"imu_prediction_only","future_metric":4}'))
        self.assertEqual(node.collector.latest['localization_status']['future_metric'], 4)
        self.assertTrue(any(row['kind']=='localization_status' for row in sink.rows))
        node.subscriptions['/navi/motion/status'](NS(data='{"execute":false,"source":"sdk","measured_vx":0.25}'))
        self.assertEqual(node.collector.latest['motion_status']['measured_vx'], .25)
        node.subscriptions['/navi/planner/control_active'](NS(data=False))
        header = NS(stamp=NS(sec=100, nanosec=0), frame_id='body')
        node.on_scan(NS(header=header, ranges=[.4, math.nan, math.inf, -.1], range_min=.05, range_max=8.))
        position = NS(x=1., y=2., z=3.)
        node.on_odometry(NS(header=header, child_frame_id='body',
            pose=NS(pose=NS(position=position, orientation=NS(x=0., y=0., z=0., w=1.)), covariance=[0.]*36),
            twist=NS(twist=NS(linear=position, angular=position))))
        node.on_intent(NS(data='{"valid":true,"vx_mps":0,"wz_rps":0.1}'))
        node.on_timer()
        self.assertEqual(node.collector.latest['scan']['finite_hits'], 1)
        self.assertEqual(node.collector.latest['scan']['nan_bins'], 1)
        self.assertEqual(node.collector.latest['scan']['positive_inf_bins'], 1)
        self.assertEqual(node.collector.latest['odometry']['xyz'], [1., 2., 3.])
        self.assertTrue(any(r['kind']=='command_observed' for r in sink.rows))
        self.assertTrue(node.destroy_node())
        self.assertEqual(sink.rows[-1]['kind'], 'session_end')


if __name__ == '__main__':
    unittest.main()
