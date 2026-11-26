"""Session transitions, independent blockers, and truthful route ages."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose, INTENT_V1_FIELDS
from navi_intent_ros.lio_quality import LioQualityGate
from navi_intent_ros.scan_validity import ScanValidityGate
from test_output_callbacks import (CallbackTests as _Callbacks, quality_json,
                                   planner_session_fields, TfMissing)
from test_scan_validity import scan
callback_setup = _Callbacks.setUp
del _Callbacks


def plan(**changes):
    value = dict(state='track', should_stop=False, reason='checked_route',
                 global_frame='odom', base_frame='base_link', waypoint_xy=[1., 0.],
                 scan_stamp_s=100., **planner_session_fields())
    value.update(changes)
    return value


class ExplicitEpochTests(unittest.TestCase):
    def ready(self):
        gate = LioQualityGate()
        for sequence, stamp in enumerate((100., 100.1, 100.2), 1):
            gate.ingest_json(quality_json(stamp, sequence), stamp, stamp)
        self.assertTrue(gate.acknowledge_session('lio-test', 0., 'nav-one'))
        return gate

    def test_session_is_required_even_when_sequence_and_time_look_current(self):
        gate = self.ready()
        value = json.loads(quality_json(100.3, 4))
        del value['localization_session_id']
        gate.ingest_json(json.dumps(value), 100.3, 100.3)
        self.assertEqual(gate.reason(100.3, 100.3), 'malformed_quality')

    def test_changed_session_cannot_recover_on_old_session_or_old_navigation_ack(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.3, 40, localization_session_id='lio-new',
                                     session_started_s=100.25), 100.3, 100.3)
        self.assertEqual(gate.pending_session, ('lio-new', 100.25))
        for sequence, stamp in enumerate((100.4, 100.5, 100.6), 4):
            gate.ingest_json(quality_json(stamp, sequence), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp), 'localization_session_changed_new_mission_required')
        self.assertFalse(gate.acknowledge_session('lio-new', 100.25, 'nav-one'))
        self.assertFalse(gate.acknowledge_session('lio-unseen', 100.25, 'nav-two'))
        self.assertTrue(gate.acknowledge_session('lio-new', 100.25, 'nav-two'))
        for sequence, stamp in enumerate((100.7, 100.8, 100.9), 41):
            gate.ingest_json(quality_json(stamp, sequence, localization_session_id='lio-new',
                                         session_started_s=100.25), stamp, stamp)
            self.assertEqual(gate.reason(stamp, stamp) is None, sequence == 43)

    def test_retired_publisher_is_ignored_without_revoking_or_renewing_new_session(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.3, 1, localization_session_id='lio-new',
                                     session_started_s=100.25), 100.3, 100.3)
        self.assertTrue(gate.acknowledge_session('lio-new', 100.25, 'nav-two'))
        for sequence, stamp in enumerate((100.4, 100.5, 100.6), 2):
            gate.ingest_json(quality_json(stamp, sequence, localization_session_id='lio-new',
                                         session_started_s=100.25), stamp, stamp)
        gate.ingest_json(quality_json(100.7, 4), 100.7, 100.7)
        self.assertIsNone(gate.reason(100.7, 100.7))
        view = gate.snapshot(100.7, 100.7)
        self.assertEqual(view['retired_packet_count'], 1)
        self.assertAlmostEqual(view['good_receipt_age_s'], .1)
        gate.ingest_json(quality_json(101.2, 5), 101.2, 101.2)
        self.assertEqual(gate.reason(101.2, 101.2), 'reception_expired')

    def test_same_process_restart_fault_cannot_be_acknowledged_away(self):
        gate = self.ready()
        gate.ingest_json(quality_json(100.1, 4), 100.3, 100.3)
        self.assertFalse(gate.acknowledge_session('lio-test', 0., 'nav-two'))
        self.assertIsNotNone(gate.reason(100.3, 100.3))

    def test_retired_navigation_ack_cannot_reinstate_an_old_mission(self):
        gate = self.ready()
        self.assertTrue(gate.acknowledge_session('lio-test', 0., 'nav-two'))
        self.assertFalse(gate.acknowledge_session('lio-test', 0., 'nav-one'))
        self.assertEqual(gate.sessions.navigation_session_id, 'nav-two')

    def test_current_invalid_report_is_not_masked_by_age_of_last_good_frame(self):
        gate = self.ready()
        gate.ingest_json(quality_json(105., 4, valid=False, corrected=False,
                                     reason='zero_effective_points'), 105., 105.)
        view = gate.snapshot(105., 105.)
        self.assertEqual(view['reason'], 'zero_effective_points')
        self.assertEqual(view['message_receipt_age_s'], 0.)
        self.assertAlmostEqual(view['good_receipt_age_s'], 4.8)
        self.assertAlmostEqual(view['good_source_age_s'], 4.8)

    def test_current_bad_scan_remains_visible_and_does_not_renew_last_good(self):
        gate = ScanValidityGate()
        for stamp in (100., 100.1, 100.2):
            gate.ingest(scan(stamp), stamp, stamp)
        gate.ingest(scan(105., ranges=[float('inf')]*16), 105., 105.)
        view = gate.snapshot(105., 105.)
        self.assertEqual(view['reason'], 'scan_observation_insufficient_returns')
        self.assertEqual(view['message_receipt_age_s'], 0.)
        self.assertAlmostEqual(view['good_receipt_age_s'], 4.8)

    def test_explicit_scan_epoch_reset_allows_lower_stamps_after_three_new_frames(self):
        gate = ScanValidityGate()
        for stamp in (100., 100.1, 100.2):
            gate.ingest(scan(stamp), stamp, stamp)
        gate.reset_session(10.)
        gate.ingest(scan(9.9), 10., 101.)
        self.assertEqual(gate.reason(10., 101.), 'scan_observation_before_current_session')
        for index, stamp in enumerate((10., 10.1, 10.2)):
            gate.ingest(scan(stamp), stamp, 101.+index*.1)
            self.assertEqual(gate.reason(stamp, 101.+index*.1) is None, index == 2)


class TruthfulDecisionTests(unittest.TestCase):
    def test_repeated_heartbeat_does_not_refresh_decision_receipt(self):
        engine = IntentEngine()
        engine.ingest(plan(), 10.)
        engine.ingest(plan(status_stamp_s=100.2, runtime={'heartbeat': True}), 12.5)
        out = engine.sample(100.2, 12.6, Pose(0., 0., 0., 100.2))
        self.assertEqual(out['reason'], 'planner_not_updating')
        self.assertAlmostEqual(out['decision_receipt_age_s'], 2.6)
        self.assertEqual(engine.last_message_received_at, 12.5)

    def test_changed_target_with_replayed_id_is_rejected(self):
        engine = IntentEngine()
        engine.ingest(plan(), 10.)
        engine.ingest(plan(waypoint_xy=[2., 0.]), 10.1)
        self.assertEqual(engine.sample(100., 10.1, Pose(0., 0., 0., 100.))['reason'],
                         'planner_decision_changed_without_new_id')

    def test_delayed_old_decision_and_old_navigation_do_not_revoke_or_renew_current_plan(self):
        engine = IntentEngine()
        engine.ingest(plan(), 10.)
        current = plan(navigation_session_id='nav-new', decision_id=5, waypoint_xy=[2., 0.])
        engine.ingest(current, 10.1)
        engine.ingest(plan(), 10.2)
        engine.ingest(plan(navigation_session_id='nav-new', decision_id=4), 10.3)
        out = engine.sample(100.1, 10.4, Pose(0., 0., 0., 100.1))
        self.assertTrue(out['valid'])
        self.assertEqual(out['goal_xy'], [2., 0.])
        self.assertAlmostEqual(out['decision_receipt_age_s'], .3)
        self.assertEqual(engine.ignored_planner_replays, 2)

    def test_route_revalidation_preserves_original_source_and_accepts_newer_output_pose(self):
        engine = IntentEngine(IntentConfig(max_plan_age_s=.8, max_pose_age_s=.5))
        engine.ingest(plan(scan_stamp_s=103., global_plan_stamp_s=100., route_revalidated=True,
                           revalidation_stamp_s=103., revalidation_pose_stamp_s=103.), 10.)
        out = engine.sample(103.36, 10.36, Pose(0., 0., 0., 103.26))
        self.assertTrue(out['valid'], out['reason'])
        self.assertEqual(out['source_stamp_s'], 100.)
        self.assertAlmostEqual(out['plan_age_s'], 3.36)

    def test_route_reuse_needs_fresh_revalidation_and_has_absolute_age_bound(self):
        for changes, now, expected in (
                ({}, 103., 'plan_data_stale'),
                (dict(route_revalidated=True, revalidation_stamp_s=100.,
                      revalidation_pose_stamp_s=100.), 103., 'route_revalidation_stale_or_invalid'),
                (dict(route_revalidated=True, revalidation_stamp_s=116.,
                      revalidation_pose_stamp_s=116.), 116., 'global_route_data_stale')):
            engine = IntentEngine()
            engine.ingest(plan(global_plan_stamp_s=100., **changes), 10.)
            out = engine.sample(now, 10., Pose(0., 0., 0., now))
            self.assertEqual(out['reason'], expected)

    def test_reset_floor_rejects_old_scan_and_pose_even_with_fresh_receipt(self):
        engine = IntentEngine()
        engine.ingest(plan(session_scan_not_before_s=100.05), 10.)
        out = engine.sample(100.1, 10., Pose(0., 0., 0., 100.1))
        self.assertEqual(out['reason'], 'waiting_for_current_session_scan_and_pose')


class HealthCallbackTests(unittest.TestCase):
    def setUp(self):
        self.mono = 100.
        self.clock_patch = patch.object(time, 'monotonic', side_effect=lambda: self.mono)
        self.clock_patch.start()
        self.addCleanup(self.clock_patch.stop)
        callback_setup(self)

    def test_stale_plan_does_not_hide_localization_session_change_in_health(self):
        self.node.on_status(NS(data=json.dumps(plan(scan_stamp_s=90.))))
        self.node.on_lio_quality(NS(data=quality_json(100.1, 30,
            localization_session_id='lio-new', session_started_s=100.)))
        self.node.publish_intent()
        public, health = json.loads(self.messages[-1].data), json.loads(self.health[-1].data)
        self.assertEqual(tuple(public), INTENT_V1_FIELDS)
        self.assertEqual(public['reason'], 'plan_data_stale')
        self.assertIn('localization_session_changed_new_mission_required',
                      [row['reason'] for row in health['blockers']])
        self.assertEqual(health['localization']['pending_session'], ['lio-new', 100.])
        self.assertFalse(public['valid'])
        self.assertEqual(public['vx_mps'], 0.)

    def test_independent_tf_scan_and_quality_failures_all_appear(self):
        self.node.on_status(NS(data=json.dumps(plan())))
        self.node.lio_quality_gate = LioQualityGate()
        self.node.scan_gate = ScanValidityGate()
        def no_tf(*args):
            raise TfMissing()
        self.node.tf_buffer.lookup_transform = no_tf
        self.node.publish_intent()
        reasons = [item['reason'] for item in json.loads(self.health[-1].data)['blockers']]
        self.assertIn('waiting_for_valid_tf', reasons)
        self.assertIn('waiting_for_quality', reasons)
        self.assertIn('waiting_for_scan_observations', reasons)

    def test_missing_session_ack_withholds_otherwise_current_intent(self):
        value = plan()
        del value['session_acknowledged']
        self.node.on_status(NS(data=json.dumps(value)))
        self.node.publish_intent()
        public = json.loads(self.messages[-1].data)
        self.assertEqual(public['reason'], 'waiting_for_matching_navigation_session_ack')
        self.assertFalse(public['valid'])

    def test_health_keeps_receipt_clock_distinct_from_good_and_source_clocks(self):
        self.node.on_status(NS(data=json.dumps(plan())))
        self.node.publish_intent()
        self.mono += .4
        self.node.on_status(NS(data=json.dumps(plan(status_stamp_s=100.1))))
        self.node.on_lio_quality(NS(data='not json'))
        self.node.publish_intent()
        health = json.loads(self.health[-1].data)
        self.assertAlmostEqual(health['planner_decision_receipt_age_s'], .4)
        self.assertEqual(health['planner_message_receipt_age_s'], 0.)
        self.assertEqual(health['localization']['message_receipt_age_s'], 0.)
        self.assertAlmostEqual(health['localization']['good_receipt_age_s'], .4)
        self.assertIsNone(health['localization']['source_age_s'])

    def test_new_navigation_ack_discards_scan_history_and_pre_reset_pose(self):
        self.node.on_status(NS(data=json.dumps(plan())))
        self.node.publish_intent()
        self.assertTrue(json.loads(self.messages[-1].data)['valid'])
        resets = []
        self.node.tf_buffer.reset = resets.append
        self.node.on_status(NS(data=json.dumps(plan(navigation_session_id='nav-new',
            session_scan_not_before_s=100.1, scan_stamp_s=100.1))))
        self.node.publish_intent()
        self.assertEqual(resets, [100.1])
        self.assertFalse(json.loads(self.messages[-1].data)['valid'])
        self.assertIsNone(self.node.scan_gate._good_stamp_s)
        self.assertEqual(self.node.scan_gate._not_before_s, 100.1)
        self.assertIsNone(json.loads(self.messages[-1].data)['pose_stamp_s'])


if __name__ == '__main__':
    unittest.main()
