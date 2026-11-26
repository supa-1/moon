"""Regression: historical scan TF must not inherit the current-pose deadline."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import (
    INTENT_V1_FIELDS, IntentConfig, IntentEngine, Pose, public_intent_record)


def decision(**changes):
    payload = dict(state='track', should_stop=False, reason='current_local_validation',
                   global_frame='odom', base_frame='base_link', waypoint_xy=[1., 0.],
                   scan_stamp_s=100., global_plan_stamp_s=99., route_revalidated=True,
                   revalidation_stamp_s=100., revalidation_pose_stamp_s=100.,
                   navigation_session_id='nav-current', decision_id=1)
    payload.update(changes)
    return payload


class HistoricalPoseDeadlineTests(unittest.TestCase):
    def engine(self, **changes):
        engine = IntentEngine(IntentConfig(max_plan_age_s=.8, max_pose_age_s=.5,
                                           max_route_age_s=15.))
        engine.ingest(decision(**changes), 10.)
        return engine

    def test_aligned_scan_and_historical_pose_share_the_point_eight_second_deadline(self):
        for source in (99., 100.):  # Cached route and newly solved route.
            for age in (.49, .51, .79):
                with self.subTest(source=source, revalidation_age=age):
                    engine = self.engine(global_plan_stamp_s=source)
                    now = 100.+age
                    out = engine.sample(now, 10.01, Pose(0., 0., 0., now-.1))
                    self.assertTrue(out['valid'], out['reason'])
                    self.assertEqual(out['source_stamp_s'], source)
                    self.assertAlmostEqual(out['plan_age_s'], now-source)
                    self.assertAlmostEqual(out['pose_age_s'], .1)
                    self.assertEqual(engine.decision['revalidation_stamp_s'], 100.)
                    self.assertEqual(engine.decision['revalidation_pose_stamp_s'], 100.)
                    self.assertEqual(tuple(public_intent_record(out)), INTENT_V1_FIELDS)

    def test_checked_scan_expires_after_point_eight_even_with_current_output_pose(self):
        now = 100.800001
        out = self.engine().sample(now, 10.01, Pose(0., 0., 0., now-.1))
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], 'route_revalidation_stale_or_invalid')
        self.assertEqual((out['vx_mps'], out['vy_mps'], out['wz_rps']), (0., 0., 0.))

    def test_current_output_pose_still_expires_after_point_five_independently(self):
        out = self.engine().sample(100.6, 10.01, Pose(0., 0., 0., 100.09))
        self.assertFalse(out['valid'])
        self.assertEqual(out['reason'], 'pose_data_stale')
        self.assertAlmostEqual(out['pose_age_s'], .51)

    def test_historical_pose_expiry_is_not_removed_when_scan_is_newer(self):
        engine = self.engine(scan_stamp_s=100.3, revalidation_stamp_s=100.3)
        out = engine.sample(100.81, 10.01, Pose(0., 0., 0., 100.71))
        self.assertEqual(out['reason'], 'route_revalidation_stale_or_invalid')

    def test_existing_scan_pose_association_check_remains_enforced(self):
        engine = self.engine(scan_stamp_s=100.4, revalidation_stamp_s=100.4,
                             revalidation_pose_stamp_s=99.89)
        # Both timestamps are younger than .8 s, but differ by .51 s.
        out = engine.sample(100.6, 10.01, Pose(0., 0., 0., 100.5))
        self.assertEqual(out['reason'], 'route_revalidation_stale_or_invalid')

    def test_repeated_heartbeat_cannot_extend_the_decision_receipt_lease(self):
        engine = self.engine()
        engine.ingest(decision(status_stamp_s=100.6), 10.7)
        out = engine.sample(100.6, 10.81, Pose(0., 0., 0., 100.5))
        self.assertEqual(out['reason'], 'planner_not_updating')
        self.assertAlmostEqual(out['decision_receipt_age_s'], .81)


if __name__ == '__main__':
    unittest.main()
