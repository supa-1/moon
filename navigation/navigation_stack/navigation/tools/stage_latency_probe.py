#!/usr/bin/env python3
"""Read-only simultaneous ROS 2 Humble stage observation; never commands the robot.

Livox uses raw=True: no CustomMsg point-array deserialization. Only the installed,
schema-checked plain CDR1 layout is supported, verified with small locally serialized
fixtures before subscribing. Unsupported encodings are reported, never guessed.

Sources: https://github.com/ros2/rclpy/blob/humble/rclpy/rclpy/node.py
https://github.com/Livox-SDK/livox_ros_driver2/blob/master/msg/CustomMsg.msg
https://github.com/Livox-SDK/livox_ros_driver2/blob/master/msg/CustomPoint.msg
"""
import argparse
from collections import deque
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import struct
import time

VERSION = 'raw-cdr1-stage-probe-v1'
SCHEMAS = {
    'CustomMsg': [('header', 'std_msgs/Header'), ('timebase', 'uint64'),
                  ('point_num', 'uint32'), ('lidar_id', 'uint8'),
                  ('rsvd', 'uint8[3]'), ('points', 'sequence<livox_ros_driver2/CustomPoint>')],
    'CustomPoint': [('offset_time', 'uint32'), ('x', 'float'), ('y', 'float'),
                    ('z', 'float'), ('reflectivity', 'uint8'), ('tag', 'uint8'), ('line', 'uint8')],
    'Header': [('stamp', 'builtin_interfaces/Time'), ('frame_id', 'string')],
    'Time': [('sec', 'int32'), ('nanosec', 'uint32')],
}


def check_schemas(classes):
    """Require exact field order/types; only equivalent ROS naming is normalized."""
    for name, expected in SCHEMAS.items():
        fields = classes[name].get_fields_and_field_types()
        actual = [(key, value.replace('/msg/', '/').replace('float32', 'float'))
                  for key, value in fields.items()]
        if actual != expected:
            raise ValueError('unsupported installed schema: ' + name)


def decode_livox_cdr(raw):
    """O(1) prefix/first/last offset access; NOT a general CDR decoder.

    Alignment origin follows the 4-byte CDR encapsulation. Each CustomPoint has
    19 serialized bytes and 4-byte alignment, hence a 20-byte inter-point stride.
    No coordinates or intermediate offsets are decoded or retained.
    """
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise ValueError('raw subscription did not return a byte buffer')
    data = memoryview(raw).cast('B')
    if len(data) < 16 or len(data) > 40_010_000:
        raise ValueError('invalid serialized buffer length')
    representation = bytes(data[:4])
    if representation not in (b'\x00\x00\x00\x00', b'\x00\x01\x00\x00'):
        raise ValueError('unsupported encapsulation; require plain CDR1 with zero options')
    endian = '<' if representation[1] == 1 else '>'
    sec, nanosec, frame_size = struct.unpack_from(endian + 'iII', data, 4)
    if nanosec >= 1_000_000_000:
        raise ValueError('invalid header nanoseconds')
    if not 1 <= frame_size <= 4096 or 16 + frame_size > len(data):
        raise ValueError('invalid frame string length')
    frame_bytes = data[16:16 + frame_size]
    if frame_bytes[-1] != 0 or 0 in frame_bytes[:-1]:
        raise ValueError('invalid CDR frame string termination')
    try:
        frame = bytes(frame_bytes[:-1]).decode('utf-8')
    except UnicodeDecodeError as exc:
        raise ValueError('invalid frame UTF-8') from exc
    offset = 16 + frame_size
    offset += (-(offset - 4)) % 8
    if offset + 20 > len(data):
        raise ValueError('truncated Livox prefix')
    timebase, point_num = struct.unpack_from(endian + 'QI', data, offset)
    lidar_id = data[offset + 12]
    count = struct.unpack_from(endian + 'I', data, offset + 16)[0]
    if count != point_num or count > 2_000_000:
        raise ValueError('point_num/sequence count mismatch or excessive count')
    points_start = offset + 20
    expected_end = points_start if count == 0 else points_start + (count - 1) * 20 + 19
    # Some middleware pads the complete serialized sample to 4 bytes. Accept only
    # zero trailing padding to that boundary, not arbitrary extra payload.
    padded_end = expected_end + (-expected_end) % 4
    if len(data) not in (expected_end, padded_end) or any(data[expected_end:]):
        raise ValueError('serialized point sequence length/padding mismatch')
    first = last = None
    if count:
        first = struct.unpack_from(endian + 'I', data, points_start)[0]
        last = struct.unpack_from(endian + 'I', data, points_start + (count - 1) * 20)[0]
    return dict(stamp_ns=sec * 1_000_000_000 + nanosec, timebase_ns=timebase,
                first_offset_ns=first, last_offset_ns=last, point_count=count,
                frame_id=frame, lidar_id=lidar_id, serialized_bytes=len(data))


def verify_local_serializer(classes, serialize_message):
    """Cross-check parsing against the installed ROS serializer, outside timing."""
    check_schemas(classes)
    for frame in ('', 'a', 'abc', 'frame123', 'livox_frame'):
        for count in (0, 1, 3):
            message = classes['CustomMsg']()
            message.header.stamp.sec = 1790169079
            message.header.stamp.nanosec = 601640701
            message.header.frame_id = frame
            message.timebase = 1790169079601640701
            message.point_num = count
            message.lidar_id = 7
            points = []
            for index in range(count):
                point = classes['CustomPoint']()
                point.offset_time = 123 + index * 49_000_000
                point.x, point.y, point.z = 1.25, -2.5, 3.75
                point.reflectivity, point.tag, point.line = 19, 16, 2
                points.append(point)
            message.points = points
            result = decode_livox_cdr(serialize_message(message))
            expected = dict(stamp_ns=message.timebase, timebase_ns=message.timebase,
                            first_offset_ns=123 if count else None,
                            last_offset_ns=123 + (count - 1) * 49_000_000 if count else None,
                            point_count=count, frame_id=frame, lidar_id=7)
            if any(result[key] != value for key, value in expected.items()):
                raise ValueError('installed serializer does not match CDR1 parser')


class Samples:
    """Fixed memory uniform reservoir; global extrema/count remain exact."""
    def __init__(self, capacity=2048):
        self.capacity, self.count = capacity, 0
        self.values, self.low, self.high = [], None, None
        self.random = random.Random(0)

    def add(self, value):
        if not math.isfinite(value):
            return
        self.count += 1
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)
        if len(self.values) < self.capacity:
            self.values.append(value)
        else:
            index = self.random.randrange(self.count)
            if index < self.capacity:
                self.values[index] = value

    def report(self):
        return dict(count=self.count, min=self.low, p50=median(self.values) if self.values else None,
                    max=self.high, retained_samples=len(self.values),
                    p50_is_reservoir_estimate=self.count > self.capacity)


class StageStats:
    def __init__(self):
        self.count = self.invalid_stamps = self.regressions = self.duplicates = 0
        self.first_rx = self.last_rx = self.previous_stamp = None
        self.max_gap = 0.0
        self.age, self.steps, self.callback = Samples(), Samples(), Samples()
        self.first_ages, self.recent = Samples(), deque(maxlen=4096)
        self.recent_overflow = 0
        self.extras = {}
        self.errors = 0
        self.first_error = None

    def arrive(self, elapsed):
        if self.first_rx is None:
            self.first_rx = elapsed
        if self.last_rx is not None:
            self.max_gap = max(self.max_gap, elapsed - self.last_rx)
        self.count += 1
        self.last_rx = elapsed

    def stamp(self, elapsed, now_ns, stamp_ns):
        if not isinstance(stamp_ns, int) or isinstance(stamp_ns, bool) or stamp_ns <= 0:
            self.invalid_stamps += 1
            return
        age = (now_ns - stamp_ns) * 1.e-9
        self.age.add(age)
        if elapsed <= 5.0:
            self.first_ages.add(age)
        while self.recent and self.recent[0][0] < elapsed - 5.0:
            self.recent.popleft()
        self.recent_overflow += len(self.recent) == self.recent.maxlen
        self.recent.append((elapsed, age))
        if self.previous_stamp is not None:
            delta = stamp_ns - self.previous_stamp
            self.regressions += delta < 0
            self.duplicates += delta == 0
            if delta > 0:
                self.steps.add(delta * 1.e-9)
        self.previous_stamp = stamp_ns

    def extra(self, name, value):
        # Callers use only fixed known keys, never user-controlled JSON keys.
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            if name not in self.extras:
                self.extras[name] = Samples()
            self.extras[name].add(value)

    def error(self, exc):
        self.errors += 1
        if self.first_error is None:
            self.first_error = str(exc)[:240]

    def report(self, duration):
        span = self.last_rx - self.first_rx if self.count > 1 else 0.0
        tail = [age for elapsed, age in self.recent if elapsed >= duration - 5.0]
        first = self.first_ages.report()['p50']
        last = median(tail) if tail else None
        return dict(count=self.count, observed_hz=(self.count - 1) / span if span > 0 else None,
                    max_interarrival_gap_s=self.max_gap if self.count > 1 else None,
                    last_reception_age_s=None if self.last_rx is None else duration - self.last_rx,
                    header_age_s=self.age.report(), positive_stamp_step_s=self.steps.report(),
                    first_5s_header_age_p50_s=first, last_5s_header_age_p50_s=last,
                    last_minus_first_age_p50_s=None if first is None or last is None else last - first,
                    recent_window_sample_overflows=self.recent_overflow,
                    invalid_header_stamps=self.invalid_stamps, stamp_regressions=self.regressions,
                    duplicate_stamps=self.duplicates, callback_work_s=self.callback.report(),
                    decode_errors=self.errors, first_decode_error=self.first_error,
                    **{key: value.report() for key, value in self.extras.items()})


class ClockMonitor:
    def __init__(self):
        self.initial = self.previous = None
        self.ros_drift, self.wall_drift = Samples(), Samples()
        self.max_ros_step = self.max_wall_step = 0.0
        self.sampling_spans = Samples()
        self.rejected_sampling_spans = 0

    def observe_bracketed(self, before_ns, ros_ns, wall_ns, after_ns):
        # An OS preemption between sequential clock reads is measurement
        # uncertainty, not evidence that either clock jumped.
        span = (after_ns - before_ns) * 1.e-9
        self.sampling_spans.add(span)
        if span < 0.0 or span > 0.005:
            self.rejected_sampling_spans += 1
            return
        self.observe((before_ns + after_ns) // 2, ros_ns, wall_ns)

    def observe(self, monotonic_ns, ros_ns, wall_ns):
        offsets = ros_ns - monotonic_ns, wall_ns - monotonic_ns
        if self.initial is None:
            self.initial = offsets
        if self.previous is not None:
            self.max_ros_step = max(self.max_ros_step, abs(offsets[0] - self.previous[0]) * 1.e-9)
            self.max_wall_step = max(self.max_wall_step, abs(offsets[1] - self.previous[1]) * 1.e-9)
        self.ros_drift.add((offsets[0] - self.initial[0]) * 1.e-9)
        self.wall_drift.add((offsets[1] - self.initial[1]) * 1.e-9)
        self.previous = offsets

    def report(self):
        return dict(ros_minus_monotonic_drift_s=self.ros_drift.report(),
                    wall_minus_monotonic_drift_s=self.wall_drift.report(),
                    max_ros_offset_step_s=self.max_ros_step, max_wall_offset_step_s=self.max_wall_step,
                    clock_sampling_span_s=self.sampling_spans.report(),
                    max_clock_sampling_span_s=self.sampling_spans.high,
                    clock_samples_rejected_for_sampling_span=self.rejected_sampling_spans,
                    accepted_clock_sampling_span_limit_s=0.005)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=20.0)
    parser.add_argument('--scan-topic', default='/navi/scan')
    parser.add_argument('--planner-status', action='store_true', help='also observe /navi/planner/status')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 10 <= args.duration <= 120:
        parser.error('--duration must be finite and between 10 and 120 seconds')

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from sensor_msgs.msg import Imu, LaserScan
    from nav_msgs.msg import Odometry

    rclpy.init(args=[])
    node = Node('navi_stage_latency_' + str(os.getpid()), enable_rosout=False,
                start_parameter_services=False)
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)
    topics = dict(lidar='/livox/lidar', imu='/livox/imu', odom='/Odometry', scan=args.scan_topic)
    if args.planner_status:
        topics['planner'] = '/navi/planner/status'
    stats = {key: StageStats() for key in topics}
    clock = ClockMonitor()
    start = cpu_start = None
    raw_status = 'unavailable'
    raw_error = None
    subscriptions = []

    def callback(key, message):
        if start is None:
            return
        begun = time.perf_counter()
        elapsed = time.monotonic() - start
        now_ns = node.get_clock().now().nanoseconds
        row = stats[key]
        row.arrive(elapsed)
        try:
            if key == 'lidar':
                data = decode_livox_cdr(message)
                row.stamp(elapsed, now_ns, data['stamp_ns'])
                row.extra('point_count', data['point_count'])
                row.extra('serialized_bytes', data['serialized_bytes'])
                if data['timebase_ns'] > 0:
                    row.extra('header_minus_timebase_s', (data['stamp_ns'] - data['timebase_ns']) * 1.e-9)
                    if data['last_offset_ns'] is not None:
                        row.extra('last_point_offset_s', data['last_offset_ns'] * 1.e-9)
                        row.extra('first_point_offset_s', data['first_offset_ns'] * 1.e-9)
                        row.extra('approx_last_point_age_s',
                                  (now_ns - data['timebase_ns'] - data['last_offset_ns']) * 1.e-9)
            elif key == 'planner':
                if len(message.data) > 65536:
                    raise ValueError('planner status exceeds 64 KiB diagnostic limit')
                data = json.loads(message.data)
                if not isinstance(data, dict):
                    raise ValueError('planner status is not an object')
                stamp = data.get('scan_stamp_s')
                valid = isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(stamp)
                row.stamp(elapsed, now_ns, int(stamp * 1.e9) if valid else None)
                for key_name in ('scan_age_at_callback_s', 'update_wall_s'):
                    row.extra('reported_' + key_name, data.get(key_name))
            else:
                stamp = message.header.stamp
                row.stamp(elapsed, now_ns, int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec))
        except (ValueError, TypeError, struct.error, OverflowError) as exc:
            row.error(exc)
        finally:
            row.callback.add(time.perf_counter() - begun)

    interrupted = False
    try:
        for key, cls in (('imu', Imu), ('odom', Odometry), ('scan', LaserScan)):
            subscriptions.append(node.create_subscription(cls, topics[key], lambda msg, k=key: callback(k, msg), qos))
        if args.planner_status:
            from std_msgs.msg import String
            subscriptions.append(node.create_subscription(String, topics['planner'], lambda msg: callback('planner', msg), qos))
        try:
            from livox_ros_driver2.msg import CustomMsg, CustomPoint
            from std_msgs.msg import Header
            from builtin_interfaces.msg import Time
            from rclpy.serialization import serialize_message
            verify_local_serializer(dict(CustomMsg=CustomMsg, CustomPoint=CustomPoint, Header=Header, Time=Time), serialize_message)
            subscriptions.append(node.create_subscription(CustomMsg, topics['lidar'], lambda msg: callback('lidar', msg), qos, raw=True))
            raw_status = 'schema_and_local_serializer_verified'
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError, struct.error) as exc:
            raw_error = str(exc)[:400]
            print('Raw Livox unavailable; no typed CustomMsg fallback:', raw_error, flush=True)

        print('READ ONLY:', VERSION, '| raw Livox plus small typed messages; depth=1 best effort.', flush=True)
        print('2 s discovery warmup, then a shared observation window. No robot commands.', flush=True)
        warmup_end = time.monotonic() + 2.0
        while rclpy.ok() and time.monotonic() < warmup_end:
            rclpy.spin_once(node, timeout_sec=0.05)
        start, cpu_start = time.monotonic(), time.process_time()
        next_print = 5.0
        while rclpy.ok() and time.monotonic() - start < args.duration:
            rclpy.spin_once(node, timeout_sec=0.05)
            clock_before = time.monotonic_ns()
            clock_ros = node.get_clock().now().nanoseconds
            clock_wall = time.time_ns()
            clock_after = time.monotonic_ns()
            clock.observe_bracketed(clock_before, clock_ros, clock_wall, clock_after)
            elapsed = time.monotonic() - start
            if elapsed >= next_print:
                print('%.1fs | ' % elapsed + ' | '.join('%s n=%d' % (key, row.count) for key, row in stats.items()), flush=True)
                next_print = elapsed + 5.0
        interrupted = not rclpy.ok()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        duration = 0.0 if start is None else time.monotonic() - start
        cpu_seconds = None if cpu_start is None else time.process_time() - cpu_start
        rows = {}
        for key, row in stats.items():
            try:
                publishers = node.count_publishers(topics[key]) if rclpy.ok() else None
            except RuntimeError:
                publishers = None
            rows[key] = dict(topic=topics[key], publisher_count_at_end=publishers, **row.report(duration))
        partial = raw_status == 'unavailable' or any(
            row.count == 0 or row.errors or row.invalid_stamps for row in stats.values())
        report = dict(probe_version=VERSION,
                      result='OBSERVATION_INTERRUPTED' if interrupted else ('OBSERVATION_PARTIAL' if partial else 'OBSERVATION_COMPLETE'),
                      duration_s=duration, raw_livox_status=raw_status, raw_livox_setup_error=raw_error,
                      topics=rows, clocks=clock.report(), probe_cpu_seconds=cpu_seconds,
                      probe_cpu_percent_of_one_core=None if not duration or cpu_seconds is None else 100 * cpu_seconds / duration,
                      logical_cpu_count=os.cpu_count(),
                      limitations=[
                          'Subscriber-observed ages/rates only; raw delivery still copies DDS bytes and consumes CPU/network bandwidth.',
                          'Typed IMU/Odometry/LaserScan deserialization and scheduler/DDS loss remain; callback_work_s excludes work before Python callback entry.',
                          'Cross-topic medians are NOT paired processing delays; headers can denote different acquisition instants.',
                          'Raw Livox reads only first/last offsets; point ordering and maximum offset are not verified, so last-point age is approximate.',
                          'Clock reads use a bracketed monotonic midpoint; spans over 5 ms are excluded from drift statistics and counted separately. Remaining sampling uncertainty is up to half the accepted span per sample.',
                          'Clock drift is local ROS/wall versus monotonic; it does not establish synchronization with the lidar or unconditionally prove clock jumps.',
                          'Reservoir medians are bounded-memory estimates; extrema/counts are exact for observed valid values.',
                          'Optional planner metrics are self-reported and may repeat in status heartbeats, not independent callback timings.',
                          'No timestamp/parameter/process changes, SDK calls or motion publications; no motion-safety verdict.',
                          'Offline tests cover parser/statistics; ROS/RMW and Jetson runtime require validation on the actual device.',
                      ])
        output = (args.output or Path.cwd() / ('stage_latency_' + datetime.now().strftime('%Y%m%d_%H%M%S') + '.json')).expanduser()
        try:
            output.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
            output.write_text(serialized + '\n', encoding='utf-8', newline='\n')
            print(serialized)
            print('Report:', output.resolve())
        finally:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return 130 if interrupted else (2 if partial else 0)


if __name__ == '__main__':
    raise SystemExit(main())
