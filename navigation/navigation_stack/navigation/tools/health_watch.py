#!/usr/bin/env python3
"""Observe small health/status topics together; never send a robot command."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time

TOPICS = {'health': '/navi/health', 'planner': '/navi/planner/status',
          'quality': '/fast_lio/localization_status', 'intent': '/navi/intent',
          'runtime': '/navi/planner/runtime_status'}


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values)-1, int((len(values)-1)*fraction))]


class Observation:
    def __init__(self):
        self.streams = {}
        self.transitions = []

    def add(self, name, value, elapsed):
        if not isinstance(value, dict):
            raise ValueError('Expected JSON object')
        s = self.streams.setdefault(name, {'count': 0, 'reasons': Counter(), 'last': None,
            'last_at_s': None, 'max_gap_s': 0., 'metrics': {}, 'signature': None})
        s['count'] += 1
        if s['last_at_s'] is not None:
            s['max_gap_s'] = max(s['max_gap_s'], elapsed-s['last_at_s'])
        s['last_at_s'], s['last'] = elapsed, value
        reason = str(value.get('reason', value.get('state', 'unavailable')))
        s['reasons'][reason] += 1
        keys = ('plan_age_s', 'pose_age_s', 'decision_receipt_age_s', 'frame_age_s',
            'processing_s', 'update_wall_s', 'scan_age_at_callback_s', 'scan_age_at_status_s',
            'worker_total_s', 'last_new_decision_age_s', 'last_callback_total_s')
        for key in keys:
            v = value.get(key)
            if type(v) in (float, int) and math.isfinite(v):
                s['metrics'].setdefault(key, []).append(v)
        blockers = value.get('blockers', value.get('blocking_reasons'))
        signature = (reason, value.get('valid'), value.get('localization_session_id'),
                     value.get('navigation_session_id'), str(blockers))
        if signature != s['signature']:
            if len(self.transitions) < 2000:
                self.transitions.append({'at_s': round(elapsed, 4), 'stream': name,
                    'reason': reason, 'valid': value.get('valid'),
                    'localization_session_id': value.get('localization_session_id'),
                    'blockers': blockers})
            s['signature'] = signature

    def report(self, duration):
        streams = {}
        for name, s in self.streams.items():
            streams[name] = {'count': s['count'], 'observed_hz': s['count']/duration,
                'max_callback_gap_s': s['max_gap_s'], 'last_reception_age_s': duration-s['last_at_s'],
                'reasons': dict(s['reasons']), 'last': s['last'],
                'metrics': {k: {'p50': percentile(v, .5), 'p95': percentile(v, .95),
                    'p99': percentile(v, .99), 'max': max(v)} for k, v in s['metrics'].items()}}
        return {'probe_version': 'robust-health-watch-v1', 'duration_s': duration,
                'streams': streams, 'missing_topics': [TOPICS[k] for k in TOPICS if k not in streams],
                'transitions': self.transitions,
                'limitations': ['Subscriber-observed ages and intervals, not paired pipeline processing times.',
                    'No point-cloud subscription, no resets, no commands, no motion-readiness verdict.',
                    'Use one report spanning the failure; independent reports from different sessions are not paired.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=60.)
    parser.add_argument('--output', type=Path, default=Path.home()/'navi_health_report.json')
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration) or not 0 < args.duration <= 3600:
        parser.error('--duration must be in (0, 3600]')
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    rclpy.init(args=[])
    node = rclpy.create_node('navi_readonly_health_watch')
    observation, malformed = Observation(), Counter()
    start = time.monotonic()
    def receive(name, msg):
        try:
            observation.add(name, json.loads(msg.data), time.monotonic()-start)
        except (ValueError, TypeError):
            malformed[name] += 1
    subscriptions = [node.create_subscription(String, topic,
        lambda msg, name=name: receive(name, msg),
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        for name, topic in TOPICS.items()]
    last_print = 0.
    print('READ ONLY: five small topics; no robot commands. Keep running during the failure.', flush=True)
    try:
        while rclpy.ok() and time.monotonic()-start < args.duration:
            rclpy.spin_once(node, timeout_sec=.05)
            elapsed = time.monotonic()-start
            if elapsed-last_print >= 5.:
                print('%.1fs %s' % (elapsed, '; '.join('%s=%s' % (k, s['last'].get('reason', s['last'].get('state')))
                    for k, s in observation.streams.items())), flush=True)
                last_print = elapsed
    except KeyboardInterrupt:
        pass
    finally:
        result = observation.report(max(.001, time.monotonic()-start))
        result['publisher_counts_at_end'] = {k: node.count_publishers(v) for k, v in TOPICS.items()}
        result['malformed_messages'] = dict(malformed)
        args.output.expanduser().write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
        node.destroy_node()
        rclpy.shutdown()
    print('Report: ' + str(args.output.expanduser()))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
