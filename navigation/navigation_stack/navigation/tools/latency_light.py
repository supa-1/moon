#!/usr/bin/env python3
"""Read-only small-topic latency probe for ROS 2 Humble.

Default: one small typed message stream (default /Odometry). --with-quality also
observes /fast_lio/localization_status and /navi/intent in the same window.
No point clouds, TF subscriptions, motion commands or service calls. Quality is
diagnostic evidence, not permission to move or a complete localization verdict.
"""
import argparse
from collections import Counter, deque
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import time

VERSION = 'single-small-topic-v2'
SUPPORTED = ('/Odometry', '/livox/imu', '/scan')
QUALITY_TOPIC = '/fast_lio/localization_status'
INTENT_TOPIC = '/navi/intent'
QUALITY_METRICS = ('effective_points', 'downsampled_points', 'match_ratio',
    'mean_residual_m', 'pose_information_ratio', 'lidar_callback_age_s',
    'imu_callback_age_s', 'frame_age_s', 'processing_s', 'lidar_queue_depth', 'imu_queue_depth')
INTENT_METRICS = ('plan_age_s', 'pose_age_s', 'decision_receipt_age_s')


def summarize(values):
    return {name: round(fn(values), 6) if values else None
            for name, fn in (('min', min), ('p50', median), ('max', max))}


def finite(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


class Values:
    """Bounded uniform sample for median; exact observed count and extrema."""
    def __init__(self, capacity=2048):
        self.capacity, self.count = capacity, 0
        self.samples, self.low, self.high = [], None, None
        self.rng = random.Random(0)

    def add(self, value):
        if not finite(value):
            return
        self.count += 1
        self.low = value if self.low is None else min(self.low, value)
        self.high = value if self.high is None else max(self.high, value)
        if len(self.samples) < self.capacity:
            self.samples.append(value)
        else:
            index = self.rng.randrange(self.count)
            if index < self.capacity:
                self.samples[index] = value

    def report(self):
        ordered = sorted(self.samples)
        middle = len(ordered) // 2
        # Avoid overflowing when two finite diagnostic values are near DBL_MAX.
        p50 = (None if not ordered else ordered[middle] if len(ordered) % 2 else
               ordered[middle - 1] / 2.0 + ordered[middle] / 2.0)
        return dict(min=self.low, p50=p50,
                    max=self.high, count=self.count, retained_samples=len(self.samples),
                    p50_is_reservoir_estimate=self.count > self.capacity)


class Stats:
    def __init__(self):
        self.received = deque(maxlen=8192)
        self.ages = deque(maxlen=8192)
        self.all_ages, self.first_ages, self.steps = Values(), Values(), Values()
        self.count = 0
        self.first_rx = self.last_rx = self.latest_stamp_ns = self.latest_receipt_age_s = None
        self.max_gap = 0.0
        self.previous_stamp = None
        self.regressions = self.duplicates = self.invalid = 0

    def receive(self, elapsed, ros_ns, stamp_ns):
        if self.first_rx is None:
            self.first_rx = elapsed
        if self.last_rx is not None:
            self.max_gap = max(self.max_gap, elapsed - self.last_rx)
        self.count += 1
        self.last_rx = elapsed
        self.latest_stamp_ns = self.latest_receipt_age_s = None
        self.received.append(elapsed)
        if not isinstance(stamp_ns, int) or isinstance(stamp_ns, bool) or not 0 < stamp_ns < 10**20:
            self.invalid += 1
            return
        age = (ros_ns - stamp_ns) * 1e-9
        self.latest_stamp_ns, self.latest_receipt_age_s = stamp_ns, age
        self.ages.append((elapsed, age))
        self.all_ages.add(age)
        if elapsed <= 5.0:
            self.first_ages.add(age)
        if self.previous_stamp is not None:
            delta = stamp_ns - self.previous_stamp
            self.regressions += delta < 0
            self.duplicates += delta == 0
            if delta > 0:
                self.steps.add(delta * 1e-9)
        self.previous_stamp = stamp_ns

    def report(self, duration):
        count = self.count
        span = self.last_rx - self.first_rx if count > 1 else 0.
        last = [age for elapsed, age in self.ages if elapsed >= max(0., duration - 5.)]
        first_age = self.first_ages.report()['p50']
        last_age = median(last) if last else None
        return {
            'count': count,
            'observed_hz': round((count - 1) / span, 4) if span > 0 else None,
            'max_interarrival_gap_s': round(self.max_gap, 6) if count > 1 else None,
            'last_reception_age_s': round(duration - self.received[-1], 6) if count else None,
            'header_age_s': self.all_ages.report(),
            'first_5s_header_age_p50_s': first_age,
            'last_5s_header_age_p50_s': last_age,
            'last_minus_first_age_p50_s': None if first_age is None or last_age is None else last_age-first_age,
            'observed_positive_stamp_step_s': self.steps.report(),
            'invalid_header_stamps': self.invalid,
            'header_stamp_regressions': self.regressions,
            'duplicate_header_stamps': self.duplicates,
        }

    def snapshot(self, elapsed, ros_ns):
        return dict(reception_age_s=None if self.last_rx is None else max(0., elapsed - self.last_rx),
                    last_header_age_at_receipt_s=self.latest_receipt_age_s,
                    held_header_age_s=None if self.latest_stamp_ns is None else (ros_ns-self.latest_stamp_ns)*1.e-9,
                    header_stamp_s=None if self.latest_stamp_ns is None else self.latest_stamp_ns*1.e-9)


class NonFiniteJSON(ValueError):
    pass


def reject_constant(value):
    raise NonFiniteJSON('nonfinite JSON constant: ' + value)


def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise NonFiniteJSON('nonfinite JSON number')
    return result


def stamp_ns(value):
    return int(value * 1.e9) if finite(value) and 0 < value < 1.e11 else None


class StatusStats:
    """Fixed-schema, bounded JSON observation. Never decides movement validity."""
    def __init__(self, kind):
        self.kind = kind
        self.schema = 'fastlio-quality-v1' if kind == 'quality' else 'navi-intent-v1'
        self.metric_keys = QUALITY_METRICS if kind == 'quality' else INTENT_METRICS
        self.receipts, self.source_ages = Stats(), Values()
        self.metrics = {key: Values() for key in self.metric_keys}
        self.valid_counts, self.reason_counts = Counter(), Counter()
        self.bad_json = self.nonfinite_json = self.bad_schema = self.invalid_fields = 0
        self.latest = self.latest_elapsed = self.last_signature = None
        self.last_packet_accepted = False
        self.transitions = deque(maxlen=80)
        self.transitions_total = 0

    def _count_reason(self, reason):
        # A misbehaving publisher cannot make diagnostic memory unbounded.
        key = reason if reason in self.reason_counts or len(self.reason_counts) < 64 else '<other-reasons>'
        self.reason_counts[key] += 1

    def receive(self, text, elapsed, ros_ns):
        self.last_packet_accepted = False
        try:
            if len(text) > 65536:
                raise ValueError('status exceeds diagnostic 64 KiB limit')
            payload = json.loads(text, parse_constant=reject_constant, parse_float=finite_float)
            if not isinstance(payload, dict):
                raise ValueError('JSON status must be an object')
        except (ValueError, TypeError, RecursionError) as exc:
            self.bad_json += 1
            self.nonfinite_json += isinstance(exc, NonFiniteJSON)
            self.receipts.receive(elapsed, ros_ns, None)
            return
        if payload.get('schema') != self.schema:
            self.bad_schema += 1
            self.receipts.receive(elapsed, ros_ns, None)
            return
        fields = ('sequence', 'stamp_s', 'source_stamp_s') + self.metric_keys
        if self.kind == 'intent':
            fields += ('pose_stamp_s',)
        clean = {'schema': self.schema}
        for key in fields:
            value = payload.get(key)
            good = value is None or finite(value)
            if key in ('stamp_s', 'source_stamp_s', 'pose_stamp_s') and value is not None:
                good = stamp_ns(value) is not None
            if key == 'sequence' and value is not None:
                good = isinstance(value, int) and not isinstance(value, bool) and value >= 0 and finite(value)
            if not good:
                self.invalid_fields += 1
                value = None
            clean[key] = value
        for key in (('valid', 'corrected', 'callback_age_is_latest') if self.kind == 'quality' else ('valid',)):
            value = payload.get(key)
            if value is not None and not isinstance(value, bool):
                self.invalid_fields += 1
                value = None
            clean[key] = value
        reason = payload.get('reason')
        if not isinstance(reason, str):
            self.invalid_fields += reason is not None
            reason = '<missing>'
        clean['reason'] = reason[:240]
        self.receipts.receive(elapsed, ros_ns, stamp_ns(clean['stamp_s']))
        source = stamp_ns(clean['source_stamp_s'])
        if source is not None:
            self.source_ages.add((ros_ns - source) * 1.e-9)
        for key, samples in self.metrics.items():
            samples.add(clean[key])
        self.valid_counts[str(clean['valid']).lower()] += 1
        self._count_reason(clean['reason'])
        signature = (clean['valid'], clean.get('corrected'), clean['reason'])
        if signature != self.last_signature:
            self.transitions_total += 1
            self.transitions.append(dict(elapsed_s=elapsed, reception_ros_s=ros_ns*1.e-9,
                                         valid=clean['valid'], corrected=clean.get('corrected'),
                                         reason=clean['reason'], source_stamp_s=clean['source_stamp_s']))
            self.last_signature = signature
        self.latest, self.latest_elapsed = clean, elapsed
        self.last_packet_accepted = True

    def snapshot(self, elapsed, ros_ns):
        record = self.latest or {}
        result = dict(last_packet_accepted=self.last_packet_accepted,
                      valid=record.get('valid'), reason=record.get('reason'),
                      sequence=record.get('sequence'),
                      reception_age_s=None if self.latest_elapsed is None else elapsed-self.latest_elapsed)
        for key in ('stamp_s', 'source_stamp_s', 'pose_stamp_s'):
            value = record.get(key)
            ns = stamp_ns(value)
            result[key] = value
            result[{'stamp_s': 'publication_age_s', 'source_stamp_s': 'source_age_s',
                    'pose_stamp_s': 'pose_age_s'}[key]] = None if ns is None else (ros_ns-ns)*1.e-9
        if self.kind == 'quality':
            for key in ('corrected', 'callback_age_is_latest', 'lidar_callback_age_s',
                        'imu_callback_age_s', 'frame_age_s', 'processing_s',
                        'lidar_queue_depth', 'imu_queue_depth'):
                result[key] = record.get(key)
        else:
            for key in INTENT_METRICS:
                result['reported_' + key] = record.get(key)
        return result

    def report(self, duration):
        return dict(receipts=self.receipts.report(duration), source_age_at_receipt_s=self.source_ages.report(),
                    finite_metrics={key: value.report() for key, value in self.metrics.items()},
                    valid_counts=dict(self.valid_counts), reason_counts=dict(self.reason_counts),
                    invalid_json_count=self.bad_json, nonfinite_json_count=self.nonfinite_json,
                    schema_mismatch_count=self.bad_schema, invalid_field_count=self.invalid_fields,
                    latest=self.latest, latest_accepted_packet_elapsed_s=self.latest_elapsed,
                    last_packet_accepted=self.last_packet_accepted,
                    transitions_total=self.transitions_total, transitions_retained=list(self.transitions))


class QualityWindow:
    def __init__(self, duration, primary_topic):
        self.quality, self.intent = StatusStats('quality'), StatusStats('intent')
        self.timeline = []
        self.interval = max(0.25, duration / 119.0)
        self.next_sample = 0.0
        self.primary_topic = primary_topic

    def sample(self, elapsed, ros_ns, primary, force=False):
        if len(self.timeline) >= 120 or (not force and elapsed < self.next_sample):
            return
        self.timeline.append(dict(elapsed_s=elapsed, observation_ros_s=ros_ns*1.e-9,
                                  primary_topic=self.primary_topic, primary=primary.snapshot(elapsed, ros_ns),
                                  quality=self.quality.snapshot(elapsed, ros_ns),
                                  intent=self.intent.snapshot(elapsed, ros_ns)))
        self.next_sample = elapsed + self.interval

    def report(self, duration):
        return dict(quality=self.quality.report(duration), intent=self.intent.report(duration),
                    timeline=self.timeline, timeline_limit=120,
                    timeline_nominal_interval_s=self.interval)


def utc_text(unix_ns):
    return None if unix_ns is None else datetime.fromtimestamp(unix_ns*1.e-9, timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--topic', choices=SUPPORTED, default='/Odometry')
    parser.add_argument('--duration', type=float, default=20.)
    parser.add_argument('--label', default='unspecified')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--with-quality', action='store_true',
                        help='also observe FAST-LIO diagnostic quality and navigation intent JSON')
    args = parser.parse_args()
    if not math.isfinite(args.duration) or not 5. <= args.duration <= 120.:
        parser.error('--duration must be between 5 and 120 seconds')

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

    if args.topic == '/Odometry':
        from nav_msgs.msg import Odometry as Message
    elif args.topic == '/livox/imu':
        from sensor_msgs.msg import Imu as Message
    else:
        from sensor_msgs.msg import LaserScan as Message

    rclpy.init(args=[])
    node = Node('navi_latency_light_' + str(os.getpid()))
    if node.get_parameter('use_sim_time').value:
        node.destroy_node()
        rclpy.shutdown()
        raise SystemExit('Expected a real-time Jetson node; use_sim_time must be false.')
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                     durability=DurabilityPolicy.VOLATILE)
    stats = Stats()
    start = cpu_start = None
    start_unix_ns = start_ros_ns = None
    quality_window = QualityWindow(args.duration, args.topic) if args.with_quality else None

    def callback(message):
        if start is not None:
            stats.receive(time.monotonic() - start, node.get_clock().now().nanoseconds,
                          int(message.header.stamp.sec)*1_000_000_000 + int(message.header.stamp.nanosec))

    subscriptions = [node.create_subscription(Message, args.topic, callback, qos)]
    if quality_window is not None:
        from std_msgs.msg import String

        def status_callback(observer, message):
            if start is not None:
                observer.receive(message.data, time.monotonic() - start,
                                 node.get_clock().now().nanoseconds)

        for observer, topic in ((quality_window.quality, QUALITY_TOPIC),
                                (quality_window.intent, INTENT_TOPIC)):
            subscriptions.append(node.create_subscription(
                String, topic, lambda message, obs=observer: status_callback(obs, message), qos))
    print('READ ONLY:', VERSION, 'topic=' + args.topic, 'label=' + args.label, flush=True)
    print('2 s discovery warmup, then observation. No point-cloud subscription.', flush=True)
    if quality_window is not None:
        print('Additional read-only JSON topics:', QUALITY_TOPIC, INTENT_TOPIC, flush=True)
    interrupted = False
    warmup = time.monotonic() + 2.
    try:
        while rclpy.ok() and time.monotonic() < warmup:
            rclpy.spin_once(node, timeout_sec=.05)
        cpu_start = time.process_time()
        start = time.monotonic()
        start_unix_ns = time.time_ns()
        start_ros_ns = node.get_clock().now().nanoseconds
        next_print = 5.
        while rclpy.ok() and time.monotonic() - start < args.duration:
            rclpy.spin_once(node, timeout_sec=.05)
            elapsed = time.monotonic() - start
            if quality_window is not None:
                quality_window.sample(elapsed, node.get_clock().now().nanoseconds, stats)
            if elapsed >= next_print:
                age = 'no data' if not stats.ages else '%.3f s' % stats.ages[-1][1]
                print('%.1f s: count=%d last_header_age=%s' % (elapsed, stats.count, age), flush=True)
                next_print = elapsed + 5.
        interrupted = not rclpy.ok()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        duration = 0. if start is None else time.monotonic() - start
        end_unix_ns = time.time_ns()
        end_ros_ns = node.get_clock().now().nanoseconds if rclpy.ok() else None
        cpu_percent = None if cpu_start is None or duration <= 0 else 100.*(time.process_time()-cpu_start)/duration
        try:
            publishers = node.count_publishers(args.topic) if rclpy.ok() else None
            load = list(os.getloadavg()) if hasattr(os, 'getloadavg') else None
            report = {
                'probe_version': VERSION,
                'result': 'OBSERVATION_INTERRUPTED' if interrupted else 'OBSERVATION_COMPLETE',
                'label': args.label, 'topic': args.topic, 'duration_s': duration,
                'with_quality': args.with_quality,
                'observation_start_utc': utc_text(start_unix_ns),
                'observation_end_utc': utc_text(end_unix_ns),
                'observation_start_unix_s': None if start_unix_ns is None else start_unix_ns*1.e-9,
                'observation_end_unix_s': end_unix_ns*1.e-9,
                'observation_start_ros_s': None if start_ros_ns is None else start_ros_ns*1.e-9,
                'observation_end_ros_s': None if end_ros_ns is None else end_ros_ns*1.e-9,
                'wall_elapsed_minus_monotonic_s': None if start_unix_ns is None else (end_unix_ns-start_unix_ns)*1.e-9-duration,
                'publisher_count_at_end': publishers,
                **stats.report(duration),
                'probe_cpu_percent_of_one_core': cpu_percent,
                'system_loadavg_1_5_15min': load,
                'logical_cpu_count': os.cpu_count(),
                'limitations': [
                    'Default observes one small topic; --with-quality adds two String streams. All subscriptions use best-effort depth 1, so observed rates are not guaranteed publisher rates.',
                    'Header age includes clock/timestamp conventions, upstream delays, DDS and subscriber scheduling.',
                    'Stamp steps are between received samples; message loss can enlarge them.',
                    'Compare navigation on/off without restarting FAST-LIO or changing other workloads.',
                    'Quality valid/corrected/reason and metrics are diagnostic self-reports, not a motion permission or complete proof of localization accuracy.',
                    'Timeline compares latest held records at common sampling instants; cross-topic values are NOT paired measurements of one frame.',
                    'Quality callback ages marked callback_age_is_latest describe the latest callback, which may differ from the frame being processed.',
                    'Intent source/pose ages are recomputed from its own source stamps; no TF subscription means the actual TF buffer and full frame chain are not independently checked.',
                    'Medians use a bounded uniform reservoir after 2048 valid samples; counts/extrema use all observed finite values. Timeline retains at most 120 samples, transitions at most 80 per stream.',
                    'JSON null is unavailable; invalid JSON, NaN/Infinity and invalid fields are counted. A bad packet does not replace the last accepted record; last_packet_accepted identifies this.',
                    'Wall/ROS ages depend on clocks. Absolute window endpoints are sequential observations, not clock synchronization or proof of a clock jump.',
                    'No changes to timestamps, parameters, processes or robot motion. Not a motion-safety verdict.',
                    'Offline tests passed; ROS/Jetson runtime has not been tested on the Windows development host.',
                ],
            }
            if quality_window is not None:
                if end_ros_ns is not None:
                    quality_window.sample(duration, end_ros_ns, stats, force=True)
                report['quality_observation'] = quality_window.report(duration)
                for key, topic in (('quality', QUALITY_TOPIC), ('intent', INTENT_TOPIC)):
                    report['quality_observation'][key]['topic'] = topic
                    report['quality_observation'][key]['publisher_count_at_end'] = node.count_publishers(topic) if rclpy.ok() else None
            output = (args.output or Path.cwd()/('navi_latency_light_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
            output.write_text(serialized+'\n', encoding='utf-8', newline='\n')
            print(serialized)
            print('Report:', output.resolve())
        finally:
            for subscription in subscriptions:
                node.destroy_subscription(subscription)
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
    return 130 if interrupted else 0


if __name__ == '__main__':
    raise SystemExit(main())
