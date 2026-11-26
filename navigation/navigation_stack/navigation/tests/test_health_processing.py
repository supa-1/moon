"""Failed planner decision timing is available before any runtime heartbeat."""
import json
from types import SimpleNamespace as NS
import unittest

from test_output_callbacks import CallbackTests as _Callbacks, planner_session_fields
from navi_intent_ros.intent_core import INTENT_V1_FIELDS
callback_setup = _Callbacks.setUp
del _Callbacks


class HealthProcessingTests(unittest.TestCase):
    setUp = callback_setup

    def publish_failed_decision(self, processing=True):
        self.ns = 100_900_000_000
        fields = planner_session_fields(9)
        detail = dict(worker_scan_id=7, decision_id=9,
            navigation_session_id=fields['navigation_session_id'], generation=2,
            scan_stamp_s=100., phase='result_validation', outcome='result_expired',
            reason='planner result exceeded source deadline', queue_wait_s=.05,
            tf_wait_s=.01, scan_conversion_s=.01, core_s=.43,
            scan_age_at_callback_s=.35, scan_age_at_worker_start_s=.4,
            scan_age_at_status_s=.85, processing_wall_at_status_s=.45,
            update_timing_s=dict(mapping=.1, global_planning=.33))
        payload = dict(state='result_expired', should_stop=True,
            reason='planner result exceeded source deadline', scan_stamp_s=100.,
            global_frame='odom', base_frame='base_link', update_wall_s=.45,
            scan_age_at_callback_s=.35, scan_age_at_worker_start_s=.4,
            scan_age_at_status_s=.85, update_timing_s=detail['update_timing_s'], **fields)
        if processing:
            payload['planner_processing'] = detail
        self.node.on_status(NS(data=json.dumps(payload)))
        self.node.publish_intent()
        return json.loads(self.health[-1].data), json.loads(self.messages[-1].data)

    def test_failed_decision_details_visible_without_runtime_heartbeat(self):
        health, public = self.publish_failed_decision()
        self.assertEqual(tuple(public), INTENT_V1_FIELDS)
        self.assertFalse(public['valid'])
        self.assertEqual(public['reason'], 'planner_stop_or_missing_stop_state')
        self.assertEqual(health['planner_state'], 'result_expired')
        self.assertEqual(health['planner_reason'], 'planner result exceeded source deadline')
        self.assertIsNone(health['planner_runtime'])
        self.assertTrue(health['planner_processing_matches_decision'])
        self.assertFalse(health['planner_runtime_completed_matches_decision'])
        self.assertEqual(health['planner_processing']['worker_scan_id'], 7)
        self.assertEqual(health['planner_processing']['decision_id'], health['decision_id'])
        self.assertEqual(health['planner_processing']['phase'], 'result_validation')
        self.assertAlmostEqual(health['planner_processing_source_age_s'], .9)
        self.assertEqual(health['planner_timing']['scan_age_at_worker_start_s'], .4)
        self.assertEqual(health['planner_timing']['scan_age_at_status_s'], .85)
        self.assertEqual(health['planner_timing']['update_timing_s']['global_planning'], .33)

    def test_previous_runtime_completion_cannot_be_misattributed_to_current_failure(self):
        previous = dict(decision_id=8, worker_scan_id=6, scan_stamp_s=99.9,
                        navigation_session_id='nav-test', core_s=.02)
        self.node.on_runtime(NS(data=json.dumps(dict(navigation_session_id='nav-test',
            localization_session_id='lio-test', last_completed_scan=previous))))
        health, _ = self.publish_failed_decision()
        self.assertTrue(health['planner_runtime_matches_session'])
        self.assertFalse(health['planner_runtime_completed_matches_decision'])
        self.assertEqual(health['planner_runtime']['last_completed_scan']['decision_id'], 8)
        self.assertEqual(health['planner_processing']['decision_id'], 9)
        self.assertEqual(health['planner_processing']['core_s'], .43)

    def test_missing_failure_metadata_stays_missing_instead_of_borrowing_old_metrics(self):
        self.node.on_runtime(NS(data=json.dumps(dict(last_completed_scan=dict(
            decision_id=8, navigation_session_id='nav-test', scan_stamp_s=99.9, core_s=.02)))))
        health, _ = self.publish_failed_decision(processing=False)
        self.assertIsNone(health['planner_processing'])
        self.assertIsNone(health['planner_processing_source_age_s'])
        self.assertFalse(health['planner_processing_matches_decision'])


if __name__ == '__main__':
    unittest.main()
