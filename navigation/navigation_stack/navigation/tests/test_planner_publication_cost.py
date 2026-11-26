"""Actual planner callbacks: critical output ordering and cached heartbeats."""
import ast
import json
import math
from pathlib import Path
import time
import sys
import threading
import uuid
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().parents[1] / 'src/navi_intent_ros/navi_intent_ros/exploration_node.py'
sys.path.insert(0, str(SOURCE.parents[1]))
from navi_intent_ros.planner_worker import LatestPlannerWorker
from navi_intent_ros.lio_quality import LioQualityConfig, LioQualityGate
from navi_intent_ros.presentation import (LatestPresentationWorker, PresentationFrame,
    StampedLayer, capture_map, capture_path)


class PlannerPublicationTests(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ExplorationNode')
        names = {'_declare_parameters', '_load_parameters', '_scan_callback',
                 '_publish_status', '_publish_last_status', '_process_scan', '_process_work',
                 '_refresh_quality_locked', '_session_fields_locked', '_ros_now',
                 '_after_scan_processed', '_worker_error', '_present',
                 '_invalidate_work_locked', '_presentation_failed', '_publish_worker_message'}
        methods = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in names]
        scope = dict(json=json, math=math, time=time, np=np, String=NS, threading=threading,
                     PresentationFrame=PresentationFrame, StampedLayer=StampedLayer,
                     capture_map=capture_map, capture_path=capture_path,
                     Time=lambda nanoseconds: NS(to_msg=lambda: NS(
                         sec=nanoseconds//1_000_000_000, nanosec=nanoseconds%1_000_000_000)),
                     TransformException=LookupError,
                     _stamp_seconds=lambda stamp: stamp.sec+stamp.nanosec*1e-9,
                     _stamp_nanoseconds=lambda stamp: stamp.sec*1_000_000_000+stamp.nanosec)
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, *methods], type_ignores=[]))
        exec(compile(module, str(SOURCE), 'exec'), scope)
        cls = type('ActualPlannerCallbacks', (), {method.name: scope[method.name] for method in methods})
        self.node = cls()
        params = {}
        self.node.declare_parameter = lambda key, value: params.setdefault(key, value)
        self.node.get_parameter = lambda key: NS(value=params[key])
        self.node._declare_parameters()
        self.node._load_parameters()
        self.node._state_lock = threading.RLock()
        self.node._worker = LatestPlannerWorker(self.node._process_work, start=False,
                                               on_error=lambda exc: self.fail(str(exc)))
        self.node._presentation_worker = LatestPresentationWorker(self.node._present, start=False,
            on_error=lambda exc: self.fail(str(exc)))
        self.node._last_presentation_phases = {}
        self.node._presentation_error = None
        self.node._detached_checkpoint = None
        self.node._map_load_time = None
        self.node._quality_gate = LioQualityGate(LioQualityConfig(required=False))
        self.node._quality_ready = True
        self.node._quality_identity = (None, None)
        self.node._navigation_session_id = uuid.uuid4().hex
        self.node._acknowledged_session = None
        self.node._session_scan_not_before_s = None
        self.node._decision_id = 0
        self.node._active_work_generation = None
        self.node._owner_thread_ident = None
        self.node._last_worker_phases = {}
        self.node._working_phases = {}
        self.node._last_callback_total_s = 0.
        self.node._last_callback_diagnostics = {}
        self.node._previous_callback_monotonic = None
        self.node._worker_scan_id = 0
        self.node._processing_started_wall = None
        self.node._last_pose_stamp_s = 100.
        self.node._last_path_publish_stamp_s = None
        self.node._last_scan_stamp_s = None
        self.node._last_map_publish_stamp_s = None
        self.node._last_status_signature = None
        self.node._last_status_message = None
        self.node._last_status = dict(state='waiting_for_scan', reason='no scan received')
        self.node._scan_backwards_rejects = 0
        self.node._replan_interval_updates = 5
        self.node._upper_open_received = 0
        self.node._upper_open_matched = 0
        self.node._upper_open_missing = 0
        self.node._upper_open_rejected = 0
        self.node._lookup_pose = lambda msg: NS(x=0., y=0., yaw=0.)
        self.node._convert_scan = lambda msg, stamp: NS(stamp_s=stamp)
        self.node._current_upper_open = lambda ns: (None, None)
        self.now = 100.05
        self.node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=round(self.now*1e9)))
        self.node.get_logger = lambda: NS(warning=lambda msg: None, error=lambda msg: None)
        self.events, self.messages = [], []

        def publish(message):
            self.events.append(('status', self.now))
            self.messages.append(message)
        self.node._status_publisher = NS(publish=publish)
        self.node._map_publisher = NS(get_subscription_count=lambda: 1)
        self.node._path_publisher = NS(get_subscription_count=lambda: 1)
        self.node._runtime_publisher = NS(get_subscription_count=lambda: 0)
        self.node._waypoint_publisher = NS(get_subscription_count=lambda: 1)
        self.node._local_goal_publisher = NS(get_subscription_count=lambda: 1)

        def snapshot():
            self.events.append(('snapshot', self.now))
            log_odds, observed = np.zeros((2, 2), dtype=np.float32), np.ones((2, 2), dtype=bool)
            log_odds.setflags(write=False)
            observed.setflags(write=False)
            return dict(log_odds=log_odds, observed=observed, origin_xy=(0., 0.),
                        resolution_m=.1, scan_count=1)
        self.decision = NS(state=NS(value='track'), reason='tracking', motion_mode='track',
                           target_yaw_rad=None, target_yaw_tolerance_rad=None, turn_direction=None,
                           frontier_count=1, coverage_fraction=.1, should_stop=False, exit_confidence=0.,
                           waypoint_xy=(1., 0.), path_xy=np.array([[0., 0.], [1., 0.]]))
        self.node._explorer = NS(
            grid=NS(known_fraction=.1, checkpoint_arrays=snapshot),
            update=lambda **kwargs: self.decision,
            mission_metadata=lambda **kwargs: dict(mission_phase='exploring'),
            exit_detector=NS(enclosed_transition_observed=False, initial_heading_progress_m=0.),
            entry_gate=NS(active=False, released=True, progress_m=0., origin=None),
            initial_heading_yaw=0., last_planning_shape=(20, 20), last_update_timing_s={})
        self.node._publish_map = lambda snapshot, stamp, generation: self.events.append(('map', self.now))
        self.node._publish_path = lambda path, stamp, generation: self.events.append(('path', self.now))
        self.node._publish_waypoints = lambda waypoint, pose, stamp, generation: self.events.append(('waypoint', self.now))
        self.scan = NS(header=NS(frame_id='base_link', stamp=NS(sec=100, nanosec=0)))

    def decoded(self):
        return json.loads(self.messages[-1].data)

    def test_status_is_emitted_before_grid_snapshot_and_visualization_construction(self):
        def expensive_map(snapshot, stamp, generation):
            self.events.append(('map', self.now))
            self.now += .4  # simulated visualization cost; no sleep or ROS calls
        self.node._publish_map = expensive_map
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.assertEqual([name for name, _ in self.events], ['status', 'snapshot', 'map', 'path', 'waypoint'])
        self.assertAlmostEqual(self.events[0][1], 100.05)
        self.assertAlmostEqual(self.events[-1][1], 100.45)
        status = self.decoded()
        self.assertEqual(status['scan_stamp_s'], 100.)
        self.assertEqual(status['waypoint_xy'], [1., 0.])
        self.assertAlmostEqual(status['scan_age_at_status_s'], .05)

    def test_one_encoding_for_one_decision_and_fifty_heartbeats(self):
        dumps = json.dumps
        with patch.object(json, 'dumps', wraps=dumps) as encoding:
            self.node._publish_status(state='track', reason='tracking', should_stop=False,
                                      scan_stamp_s=100., waypoint_xy=[1., 0.])
            for _ in range(50):
                self.now += .1
                self.node._publish_last_status()
            self.assertEqual(encoding.call_count, 1)
        self.assertEqual(len(self.messages), 51)
        self.assertTrue(all(message.data == self.messages[0].data for message in self.messages))
        self.assertEqual(self.decoded()['scan_stamp_s'], 100.)

    def test_rejected_new_scan_replaces_cached_tracking_before_heartbeats(self):
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.assertEqual(self.decoded()['state'], 'track')
        def missing_tf(message):
            raise LookupError('no transform at scan timestamp')
        self.node._lookup_pose = missing_tf
        self.scan.header.stamp.nanosec = 100_000_000
        self.events.clear()
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        rejected = self.messages[-1].data
        self.node._publish_last_status()
        self.assertEqual(self.decoded()['state'], 'scan_rejected')
        self.assertEqual(self.decoded()['scan_stamp_s'], 100.1)
        self.assertNotIn('waypoint_xy', self.decoded())
        self.assertEqual(self.messages[-1].data, rejected)
        self.assertEqual([name for name, _ in self.events], ['status', 'status'])

    def test_failed_new_decision_replaces_cached_success(self):
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.decision.state = NS(value='failed')
        self.decision.should_stop = True
        self.decision.waypoint_xy = None
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.node._publish_last_status()
        self.assertEqual(self.decoded()['state'], 'failed')
        self.assertTrue(self.decoded()['should_stop'])
        self.assertIsNone(self.decoded()['waypoint_xy'])

    def test_unserializable_status_cannot_republish_old_valid_decision(self):
        self.node._publish_status(state='track', reason='tracking', should_stop=False,
                                  scan_stamp_s=100., waypoint_xy=[1., 0.])
        self.node._publish_status(state='track', reason='bad', should_stop=False,
                                  scan_stamp_s=100.1, waypoint_xy=[float('nan'), 0.])
        self.node._publish_last_status()
        self.assertEqual(self.decoded()['state'], 'failed')
        self.assertTrue(self.decoded()['should_stop'])
        self.assertIsNone(self.decoded()['waypoint_xy'])
        self.assertEqual(self.decoded()['scan_stamp_s'], 100.1)

    def test_initial_heartbeat_is_encoded_once_and_has_no_fake_scan_stamp(self):
        dumps = json.dumps
        with patch.object(json, 'dumps', wraps=dumps) as encoding:
            self.node._publish_last_status()
            self.node._publish_last_status()
            self.assertEqual(encoding.call_count, 1)
        self.assertEqual(self.decoded()['state'], 'waiting_for_scan')
        self.assertEqual(self.decoded()['base_frame'], 'base_link')
        self.assertNotIn('scan_stamp_s', self.decoded())

    def test_scan_callback_does_no_core_or_visualization_work(self):
        self.node._scan_callback(self.scan)
        self.assertEqual(self.events, [])
        self.assertEqual(self.node._worker.status()['pending_scans'], 1)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.assertEqual(self.events[0][0], 'status')

    def test_late_result_emits_invalid_with_original_source_stamp(self):
        def late(**kwargs):
            self.now += .9
            return self.decision
        self.node._explorer.update = late
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        status = self.decoded()
        self.assertEqual(status['state'], 'result_expired')
        self.assertTrue(status['should_stop'])
        self.assertEqual(status['scan_stamp_s'], 100.)
        self.assertEqual([event for event, _ in self.events], ['status'])

    def test_unsubscribed_visualizations_do_not_capture_map_or_build_path(self):
        self.node._map_publisher.get_subscription_count = lambda: 0
        self.node._path_publisher.get_subscription_count = lambda: 0
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.assertEqual([event for event, _ in self.events], ['status', 'waypoint'])

    def test_generation_change_during_core_discards_old_result(self):
        def changed_session(**kwargs):
            self.node._worker.invalidate()
            return self.decision
        self.node._explorer.update = changed_session
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._presentation_worker.run_one()
        self.assertEqual(self.events, [])

    def test_each_worker_reports_its_complete_cost_including_checkpoint_and_presentation(self):
        clock = [0.]
        self.node._publish_map = lambda *args: clock.__setitem__(0, clock[0] + .2)
        self.node._after_scan_processed = lambda *args: clock.__setitem__(0, clock[0] + .3)
        with patch.object(time, 'perf_counter', side_effect=lambda: clock[0]):
            self.node._scan_callback(self.scan)
            self.node._worker.run_one()
            self.node._presentation_worker.run_one()
        phases = self.node._last_worker_phases
        self.assertAlmostEqual(phases['worker_total_s'], .3)
        self.assertAlmostEqual(phases['presentation_capture_s'], 0.)
        self.assertAlmostEqual(self.node._last_presentation_phases['presentation_total_s'], .2)
        self.assertAlmostEqual(self.node._last_presentation_phases['map_serialize_publish_s'], .2)
        self.assertAlmostEqual(phases['checkpoint_capture_s'], .3)

    def test_owner_only_captures_before_separate_presentation_worker_runs(self):
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.assertEqual([event for event, _ in self.events], ['status', 'snapshot'])
        self.assertEqual(self.node._presentation_worker.status()['pending_frames'], 1)
        self.node._presentation_worker.run_one()
        self.assertEqual([event for event, _ in self.events], ['status', 'snapshot', 'map', 'path', 'waypoint'])

    def test_epoch_invalidates_queued_presentation_before_it_can_publish(self):
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._invalidate_work_locked()
        self.assertFalse(self.node._presentation_worker.run_one())
        self.assertEqual([event for event, _ in self.events], ['status', 'snapshot'])

    def test_blocked_presentation_does_not_block_next_core_decision_or_heartbeat(self):
        entered, release = threading.Event(), threading.Event()
        def slow_map(*args):
            entered.set()
            release.wait(2.)
        self.node._publish_map = slow_map
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        presenter = threading.Thread(target=self.node._presentation_worker.run_one)
        presenter.start()
        self.assertTrue(entered.wait(2.))
        self.scan.header.stamp.nanosec = 100_000_000
        self.now = 100.15
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        self.node._publish_last_status()
        self.assertEqual(self.decoded()['scan_stamp_s'], 100.1)
        self.assertTrue(presenter.is_alive())
        self.assertEqual(self.node._presentation_worker.status()['pending_frames'], 1)
        release.set()
        presenter.join(2.)
        self.assertFalse(presenter.is_alive())

    def test_epoch_change_during_serialization_discards_completed_old_message(self):
        entered, release = threading.Event(), threading.Event()
        published = []
        def serialize_map(snapshot, stamp, generation):
            entered.set()
            release.wait(2.)
            self.node._publish_worker_message(NS(publish=published.append), NS(), generation)
        self.node._publish_map = serialize_map
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        presenter = threading.Thread(target=self.node._presentation_worker.run_one)
        presenter.start()
        self.assertTrue(entered.wait(2.))
        with self.node._state_lock:
            self.node._invalidate_work_locked()
        release.set()
        presenter.join(2.)
        self.assertFalse(presenter.is_alive())
        self.assertEqual(published, [])
        self.assertEqual([event for event, _ in self.events], ['status', 'snapshot'])

    def test_expired_result_reports_correlated_input_core_and_finish_ages(self):
        wall, cpu = [1.], [0.]
        self.now = 100.4
        self.node._worker._clock = lambda: wall[0]
        self.node._explorer.last_update_timing_s = dict(mapping_s=.1, route_s=.35)
        def expensive(**kwargs):
            wall[0] += .45
            cpu[0] += .2
            self.now += .45
            return self.decision
        self.node._explorer.update = expensive
        with patch.object(time, 'perf_counter', side_effect=lambda: wall[0]), \
                patch.object(time, 'thread_time', side_effect=lambda: cpu[0]):
            self.node._scan_callback(self.scan)
            self.node._worker.run_one()
        status = self.decoded()
        self.assertEqual(status['state'], 'result_expired')
        self.assertEqual(status['reason'], 'planner result exceeded source deadline')
        self.assertAlmostEqual(status['scan_age_at_callback_s'], .4)
        self.assertAlmostEqual(status['scan_age_at_worker_start_s'], .4)
        self.assertAlmostEqual(status['scan_age_at_status_s'], .85)
        self.assertEqual(status['update_timing_s'], dict(mapping_s=.1, route_s=.35))
        processing = status['planner_processing']
        completed = self.node._last_worker_phases
        self.assertEqual(processing['scan_stamp_s'], 100.)
        self.assertEqual(processing['worker_scan_id'], completed['worker_scan_id'])
        self.assertEqual(processing['decision_id'], status['decision_id'])
        self.assertEqual(completed['outcome'], 'result_expired')
        self.assertAlmostEqual(processing['core_s'], .45)
        self.assertAlmostEqual(processing['core_cpu_s'], .2)
        self.assertAlmostEqual(completed['worker_total_s'], .45)
        self.assertAlmostEqual(completed['worker_cpu_s'], .2)
        self.assertAlmostEqual(completed['scan_age_at_worker_finish_s'], .85)

    def test_tf_failure_reports_failing_phase_without_previous_scan_core_timings(self):
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        def no_tf(message):
            raise LookupError('no transform at source scan')
        self.node._lookup_pose = no_tf
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        processing = self.decoded()['planner_processing']
        self.assertEqual(processing['phase'], 'tf_lookup')
        self.assertIn('tf_wait_s', processing)
        self.assertNotIn('core_s', processing)
        self.assertNotIn('update_timing_s', processing)
        self.assertEqual(processing['worker_scan_id'], 2)

    def test_input_rejection_keeps_actual_callback_age_and_skips_core(self):
        self.now = 100.6
        self.node._scan_callback(self.scan)
        self.node._worker.run_one()
        status = self.decoded()
        self.assertEqual(status['state'], 'scan_rejected')
        self.assertAlmostEqual(status['scan_age_at_callback_s'], .6)
        self.assertEqual(status['planner_processing']['phase'], 'input_validation')
        self.assertNotIn('core_s', status['planner_processing'])


if __name__ == '__main__':
    unittest.main()
