"""CDR fixtures are constructed field by field, independently of parser offsets."""
from pathlib import Path
import struct
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from stage_latency_probe import ClockMonitor, SCHEMAS, Samples, StageStats, check_schemas, decode_livox_cdr


def fixture(frame='livox_frame', offsets=(12, 50000012, 99000012), endian='<', point_num=None):
    payload = bytearray()

    def put(code, value, alignment):
        payload.extend(b'\x00' * ((-len(payload)) % alignment))
        payload.extend(struct.pack(endian + code, value))

    put('i', 1790169079, 4)
    put('I', 601640701, 4)
    encoded = frame.encode('utf-8') + b'\x00'
    put('I', len(encoded), 4)
    payload.extend(encoded)
    put('Q', 1790169079601640701, 8)
    put('I', len(offsets) if point_num is None else point_num, 4)
    payload.extend(bytes((7, 0, 0, 0)))
    put('I', len(offsets), 4)
    for offset in offsets:
        put('I', offset, 4)
        for value in (1.25, -2.5, 3.75):
            put('f', value, 4)
        payload.extend(bytes((19, 16, 2)))
    return (b'\x00\x01\x00\x00' if endian == '<' else b'\x00\x00\x00\x00') + payload


class DecoderTests(unittest.TestCase):
    def test_endianness_alignment_empty_single_and_multiple_points(self):
        for endian in ('<', '>'):
            for frame in ('', 'x', 'abc', 'frame123', 'livox_frame', '雷达'):
                for offsets in ((), (12,), (12, 99000012), (12, 2, 99000012)):
                    with self.subTest(endian=endian, frame=frame, offsets=offsets):
                        result = decode_livox_cdr(fixture(frame, offsets, endian))
                        self.assertEqual(result['stamp_ns'], 1790169079601640701)
                        self.assertEqual(result['timebase_ns'], result['stamp_ns'])
                        self.assertEqual(result['point_count'], len(offsets))
                        self.assertEqual(result['frame_id'], frame)
                        self.assertEqual(result['last_offset_ns'], offsets[-1] if offsets else None)
                        self.assertEqual(result['first_offset_ns'], offsets[0] if offsets else None)

    def test_all_truncations_fail(self):
        raw = fixture()
        for length in range(len(raw)):
            with self.assertRaises(ValueError, msg=str(length)):
                decode_livox_cdr(raw[:length])

    def test_unknown_encoding_options_count_and_surplus_fail(self):
        raw = fixture()
        invalid = [b'\x00\x07\x00\x00' + raw[4:], b'\x00\x01\x00\x01' + raw[4:],
                   fixture(point_num=999), raw + b'xxxx', raw + b'\x01', b'not cdr']
        for data in invalid:
            with self.assertRaises(ValueError):
                decode_livox_cdr(data)

    def test_optional_zero_sample_padding(self):
        raw = fixture()
        padded = raw + b'\x00' * ((-len(raw)) % 4)
        self.assertEqual(decode_livox_cdr(raw)['last_offset_ns'],
                         decode_livox_cdr(padded)['last_offset_ns'])

    def test_string_and_timestamp_corruption_fail(self):
        for offset, value in ((12, 5000), (8, 1_000_000_000)):
            raw = bytearray(fixture())
            struct.pack_into('<I', raw, offset, value)
            with self.assertRaises(ValueError):
                decode_livox_cdr(raw)
        raw = bytearray(fixture('abc'))
        raw[19] = ord('x')
        with self.assertRaises(ValueError):
            decode_livox_cdr(raw)

    def test_schema_order_and_types_are_mandatory(self):
        classes = {name: type(name, (), {'get_fields_and_field_types': staticmethod(lambda rows=rows: dict(rows))})
                   for name, rows in SCHEMAS.items()}
        check_schemas(classes)
        classes['CustomPoint'] = type('Bad', (), {'get_fields_and_field_types': staticmethod(lambda: dict(reversed(SCHEMAS['CustomPoint'])))})
        with self.assertRaises(ValueError):
            check_schemas(classes)


class ObservationTests(unittest.TestCase):
    def test_reservoir_bounds_and_extrema(self):
        samples = Samples(capacity=16)
        for value in range(10000):
            samples.add(value)
        samples.add(float('nan'))
        self.assertEqual(len(samples.values), 16)
        self.assertEqual(samples.count, 10000)
        self.assertEqual((samples.low, samples.high), (0, 9999))
        self.assertTrue(samples.report()['p50_is_reservoir_estimate'])

    def test_ten_hz_can_remain_stale(self):
        row = StageStats()
        for index in range(201):
            elapsed = index / 10
            row.arrive(elapsed)
            row.stamp(elapsed, int((100 + elapsed) * 1e9), int((98.5 + elapsed) * 1e9))
        report = row.report(20)
        self.assertAlmostEqual(report['observed_hz'], 10)
        self.assertAlmostEqual(report['header_age_s']['p50'], 1.5)
        self.assertAlmostEqual(report['last_minus_first_age_p50_s'], 0)

    def test_growth_regression_invalid_and_recent_bound(self):
        row = StageStats()
        for index in range(5000):
            row.arrive(index * .0001)
            row.stamp(index * .0001, 2_000_000_000 + index, 1_000_000_000)
        row.stamp(1, 2_000_000_000, -1)
        row.stamp(1, 2_000_000_000, 999_999_999)
        self.assertLessEqual(len(row.recent), 4096)
        self.assertGreater(row.recent_overflow, 0)
        self.assertEqual(row.invalid_stamps, 1)
        self.assertEqual(row.regressions, 1)
        self.assertEqual(row.duplicates, 4999)

    def test_clock_step_is_distinct_from_elapsed_time(self):
        clock = ClockMonitor()
        clock.observe(1_000_000_000, 100_000_000_000, 100_000_000_000)
        clock.observe(2_000_000_000, 101_000_000_000, 101_000_000_000)
        clock.observe(3_000_000_000, 103_000_000_000, 103_000_000_000)
        self.assertAlmostEqual(clock.report()['max_ros_offset_step_s'], 1)
        self.assertAlmostEqual(clock.report()['max_wall_offset_step_s'], 1)

    def test_preempted_clock_sampling_does_not_become_a_clock_jump(self):
        clock = ClockMonitor()
        clock.observe_bracketed(1_000_000_000, 100_001_000_000,
                                100_001_000_000, 1_002_000_000)
        clock.observe_bracketed(2_000_000_000, 102_000_000_000,
                                102_000_000_000, 3_000_000_000)
        clock.observe_bracketed(4_000_000_000, 103_001_000_000,
                                103_001_000_000, 4_002_000_000)
        report = clock.report()
        self.assertEqual(report['clock_samples_rejected_for_sampling_span'], 1)
        self.assertAlmostEqual(report['max_clock_sampling_span_s'], 1.0)
        self.assertAlmostEqual(report['max_ros_offset_step_s'], 0.0)
        self.assertEqual(report['ros_minus_monotonic_drift_s']['count'], 2)

    def test_all_clock_samples_rejected_leave_drift_unavailable(self):
        clock = ClockMonitor()
        clock.observe_bracketed(1_000_000_000, 100_000_000_000,
                                100_000_000_000, 1_006_000_000)
        report = clock.report()
        self.assertEqual(report['clock_samples_rejected_for_sampling_span'], 1)
        self.assertIsNone(report['ros_minus_monotonic_drift_s']['p50'])


if __name__ == '__main__':
    unittest.main()
