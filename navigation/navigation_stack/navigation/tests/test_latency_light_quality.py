"""Read-only observer behavior; these tests require no ROS installation."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from latency_light import QualityWindow, Stats, StatusStats, Values, utc_text


def quality(**overrides):
    payload = dict(schema='fastlio-quality-v1', sequence=1, stamp_s=100.,
                   source_stamp_s=99.95, valid=True, corrected=True, reason='ok',
                   effective_points=100, downsampled_points=200, match_ratio=.5,
                   mean_residual_m=.03, pose_information_ratio=.1,
                   lidar_callback_age_s=.02, imu_callback_age_s=.01,
                   frame_age_s=.05, processing_s=.03, lidar_queue_depth=0,
                   imu_queue_depth=10, callback_age_is_latest=True)
    payload.update(overrides)
    return json.dumps(payload)


class QualityObserverTests(unittest.TestCase):
    def test_quality_fields_metrics_and_receipt_source_age(self):
        observer = StatusStats('quality')
        observer.receive(quality(), 0., 100_100_000_000)
        observer.receive(quality(sequence=2, stamp_s=100.1, source_stamp_s=100.05), .1, 100_200_000_000)
        report = observer.report(.2)
        self.assertEqual(report['valid_counts'], {'true': 2})
        self.assertEqual(report['reason_counts'], {'ok': 2})
        self.assertAlmostEqual(report['source_age_at_receipt_s']['p50'], .15)
        self.assertAlmostEqual(report['receipts']['observed_hz'], 10.)
        self.assertEqual(report['finite_metrics']['effective_points']['min'], 100)
        self.assertTrue(report['latest']['callback_age_is_latest'])
        self.assertEqual(report['transitions_total'], 1)

    def test_null_does_not_become_zero_or_false(self):
        observer = StatusStats('quality')
        observer.receive(quality(valid=None, corrected=None, mean_residual_m=None), 0., 100_100_000_000)
        report = observer.report(1)
        self.assertEqual(report['valid_counts'], {'none': 1})
        self.assertIsNone(report['finite_metrics']['mean_residual_m']['min'])
        self.assertIsNone(report['latest']['corrected'])
        self.assertEqual(report['invalid_field_count'], 0)

    def test_nonfinite_and_malformed_json_are_counted_without_poisoning_report(self):
        observer = StatusStats('quality')
        observer.receive(quality(), 0., 100_100_000_000)
        for index, text in enumerate(('{bad', '[1]', quality(mean_residual_m=float('nan')),
                                      quality(processing_s=float('inf')), '{"v":1e999}')):
            observer.receive(text, index + 1., 101_000_000_000)
        report = observer.report(8)
        self.assertEqual(report['invalid_json_count'], 5)
        self.assertEqual(report['nonfinite_json_count'], 3)
        self.assertFalse(report['last_packet_accepted'])
        self.assertEqual(report['latest']['reason'], 'ok')
        json.dumps(report, allow_nan=False)

    def test_wrong_schema_and_bad_types_are_visible(self):
        observer = StatusStats('quality')
        observer.receive(quality(schema='unknown'), 0., 100_000_000_000)
        observer.receive(quality(valid='yes', mean_residual_m='bad', sequence=True,
                                 source_stamp_s=1e308), .1, 100_000_000_000)
        report = observer.report(1)
        self.assertEqual(report['schema_mismatch_count'], 1)
        self.assertEqual(report['invalid_field_count'], 4)
        self.assertIsNone(report['latest']['source_stamp_s'])
        json.dumps(report, allow_nan=False)

    def test_timeline_exposes_stale_held_data_without_new_messages(self):
        primary = Stats()
        primary.receive(0., 100_000_000_000, 99_950_000_000)
        window = QualityWindow(20, '/Odometry')
        window.quality.receive(quality(), 0., 100_000_000_000)
        window.intent.receive(json.dumps(dict(schema='navi-intent-v1', sequence=1,
            stamp_s=100., source_stamp_s=99.8, pose_stamp_s=99.95,
            valid=True, reason='track', plan_age_s=.2, pose_age_s=.05,
            decision_receipt_age_s=.1)), 0., 100_000_000_000)
        window.sample(1., 101_000_000_000, primary)
        row = window.timeline[0]
        self.assertAlmostEqual(row['primary']['last_header_age_at_receipt_s'], .05)
        self.assertAlmostEqual(row['primary']['held_header_age_s'], 1.05)
        self.assertAlmostEqual(row['quality']['source_age_s'], 1.05)
        self.assertAlmostEqual(row['intent']['source_age_s'], 1.2)
        self.assertAlmostEqual(row['intent']['pose_age_s'], 1.05)
        self.assertAlmostEqual(row['intent']['reported_plan_age_s'], .2)

    def test_timeline_transition_and_reason_memory_are_bounded(self):
        primary, window = Stats(), QualityWindow(20, '/Odometry')
        for index in range(500):
            window.quality.receive(quality(reason='reason-' + str(index), valid=index % 2 == 0),
                                   index / 10., 100_000_000_000)
            window.sample(index / 10., 100_000_000_000, primary, force=True)
        report = window.report(50)
        self.assertEqual(len(report['timeline']), 120)
        self.assertEqual(len(report['quality']['transitions_retained']), 80)
        self.assertEqual(report['quality']['transitions_total'], 500)
        self.assertLessEqual(len(report['quality']['reason_counts']), 65)

    def test_default_stats_keep_counts_and_original_fields_when_buffers_roll(self):
        stats = Stats()
        for index in range(9000):
            stats.receive(index / 200., 100_000_000_000 + index * 5_000_000,
                          99_950_000_000 + index * 5_000_000)
        report = stats.report(45.)
        self.assertEqual(report['count'], 9000)
        self.assertAlmostEqual(report['observed_hz'], 200.)
        self.assertAlmostEqual(report['header_age_s']['p50'], .05)
        self.assertEqual(len(stats.received), 8192)
        self.assertEqual(len(stats.all_ages.samples), 2048)
        self.assertEqual(report['invalid_header_stamps'], 0)

    def test_extrema_remain_exact_and_utc_is_explicit(self):
        values = Values(capacity=4)
        for value in range(100):
            values.add(value)
        self.assertEqual(values.report()['min'], 0)
        self.assertEqual(values.report()['max'], 99)
        self.assertEqual(values.report()['count'], 100)
        self.assertEqual(utc_text(0), '1970-01-01T00:00:00+00:00')
        self.assertIsNone(utc_text(None))

    def test_finite_extreme_metric_median_cannot_overflow_json(self):
        observer = StatusStats('quality')
        for elapsed in (0., .1):
            observer.receive(quality(mean_residual_m=1e308), elapsed, 100_000_000_000)
        report = observer.report(1)
        self.assertEqual(report['finite_metrics']['mean_residual_m']['p50'], 1e308)
        json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
