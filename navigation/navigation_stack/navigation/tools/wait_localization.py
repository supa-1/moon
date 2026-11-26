#!/usr/bin/env python3
"""Read-only startup barrier. Requires real corrected frames from one LIO session."""
import argparse
import json
import math
import time
import os
from pathlib import Path
import sys


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


class Readiness:
    def __init__(self, frames=3, max_age=.5, future_tolerance=.05, reception_timeout=.5):
        if (type(frames) is not int or frames < 1 or not number(max_age)
                or not number(future_tolerance) or max_age <= 0 or future_tolerance < 0
                or not number(reception_timeout) or reception_timeout <= 0):
            raise ValueError('Invalid readiness limits')
        self.frames, self.max_age, self.future = frames, max_age, future_tolerance
        self.reception_timeout = reception_timeout
        self.session = None
        self.session_started = None
        self.sequence = None
        self.source = None
        self.last_good = None
        self.count = 0
        self.reason = 'waiting_for_localization'

    def reject(self, reason):
        self.count = 0
        self.reason = reason
        return False

    def ingest(self, report, now, monotonic_now, publisher_count=1):
        if publisher_count != 1:
            return self.reject('need_exactly_one_localization_publisher')
        if not isinstance(report, dict) or report.get('schema') != 'fastlio-quality-v1':
            return self.reject('invalid_quality_schema')
        session = report.get('localization_session_id')
        started = report.get('session_started_s')
        if not isinstance(session, str) or not session or not number(started) or started <= 0:
            return self.reject('estimator_session_patch_required')
        source, published, sequence = (report.get(k) for k in ('source_stamp_s', 'stamp_s', 'sequence'))
        if not all(number(x) and x > 0 for x in (source, published, now)) or type(sequence) is not int or sequence < 0:
            return self.reject('invalid_quality_timestamps_or_sequence')
        if any(now - t < -self.future or now - t > self.max_age for t in (source, published)):
            return self.reject('localization_data_stale_or_future')
        if source < started - self.future:
            return self.reject('source_precedes_localization_session')
        if report.get('restart_required') or report.get('valid') is not True or report.get('corrected') is not True:
            return self.reject(str(report.get('reason') or 'localization_not_corrected'))
        if report.get('global_frame') != 'camera_init' or report.get('body_frame') != 'body':
            return self.reject('localization_frame_mismatch')
        if session != self.session:
            self.session, self.sequence, self.source, self.count = session, None, None, 0
            self.session_started = started
        elif started != self.session_started:
            return self.reject('localization_session_metadata_changed')
        if self.sequence is not None and (sequence <= self.sequence or source <= self.source):
            return self.reject('duplicate_or_regressed_corrected_frame')
        if self.last_good is not None and not 0 <= monotonic_now - self.last_good <= self.reception_timeout:
            self.count = 0
        self.sequence, self.source, self.last_good = sequence, source, monotonic_now
        self.count += 1
        self.reason = 'ready' if self.count >= self.frames else 'warming_corrected_frames'
        return self.count >= self.frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timeout', type=float, default=60.)
    parser.add_argument('--frames', type=int)
    parser.add_argument('--max-age', type=float)
    parser.add_argument('--budget', default=os.environ.get('NAVI_RUNTIME_BUDGET_FILE',
        str(Path(__file__).resolve().parents[2]/'profiles/runtime_budget.json')))
    parser.add_argument('--topic', default='/fast_lio/localization_status')
    parser.add_argument('--no-navigation', action='store_true', help='Refuse duplicate existing navigation publishers')
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be finite and positive')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
    from navi_intent_ros.runtime_budget import read_budget
    budget = read_budget(args.budget)
    gate = Readiness(args.frames if args.frames is not None else budget['recovery_frames'],
                     args.max_age if args.max_age is not None else budget['input_max_age_s'],
                     budget['future_tolerance_s'], budget['input_reception_timeout_s'])
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String
    rclpy.init(args=[])
    node = rclpy.create_node('navi_startup_wait_localization')
    ready = False
    def receive(msg):
        nonlocal ready
        try:
            report = json.loads(msg.data)
        except (ValueError, TypeError):
            gate.reject('malformed_quality_json')
            return
        ready = gate.ingest(report, node.get_clock().now().nanoseconds * 1e-9,
                            time.monotonic(), node.count_publishers(args.topic))
        if args.no_navigation and (node.count_publishers('/navi/intent') or node.count_publishers('/navi/planner/status')):
            ready = gate.reject('navigation_already_running_stop_old_instance')
    subscription = node.create_subscription(String, args.topic, receive,
        QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    end, last_print = time.monotonic() + args.timeout, 0.
    try:
        while rclpy.ok() and time.monotonic() < end and not ready:
            rclpy.spin_once(node, timeout_sec=.1)
            if gate.reason == 'navigation_already_running_stop_old_instance':
                break
            now = time.monotonic()
            if now - last_print >= 2.:
                print('localization: %s (%d/%d)' % (gate.reason, gate.count, gate.frames), flush=True)
                last_print = now
        print(json.dumps({'ready': ready, 'reason': gate.reason,
            'localization_session_id': gate.session, 'corrected_frames': gate.count}), flush=True)
        return 0 if ready else 2
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
