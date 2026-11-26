#!/usr/bin/env python3
"""Continuously record /navi/intent and explain why the dog stopped.

Run alongside the mission (Jetson, any terminal with the workspace sourced):

    python3 tools/intent_recorder.py                     # intent_log_<time>.jsonl
    python3 tools/intent_recorder.py --output run1.jsonl --duration 600

Console echoes every reason change live. After a stop, analyse the file:

    python3 tools/intent_recorder.py --analyze run1.jsonl

The analyser compresses consecutive identical (valid, reason, planner_reason)
into segments, prints the timeline, the final segments with speeds and the
total time spent at zero speed, which is exactly "why did it stop".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _fields(intent: dict) -> tuple:
    return (intent.get('valid'), intent.get('reason'),
            intent.get('planner_reason'))


def record(args) -> int:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from std_msgs.msg import String

    class Recorder(Node):
        def __init__(self, path: Path):
            super().__init__('navi_intent_recorder')
            self.handle = path.open('a', encoding='utf-8')
            self.get_logger().info('recording /navi/intent to %s' % path)
            self.last = None
            self.count = 0
            qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
            self.create_subscription(String, args.topic, self.on_intent, qos)

        def on_intent(self, message: String) -> None:
            try:
                intent = json.loads(message.data)
            except (ValueError, json.JSONDecodeError):
                return
            wall_s = time.time()
            try:
                self.handle.write(json.dumps(
                    {'wall_s': wall_s, 'intent': intent},
                    ensure_ascii=True, allow_nan=False) + '\n')
            except (ValueError, OSError):
                return
            self.count += 1
            if self.count % 20 == 0:
                self.handle.flush()
            key = _fields(intent)
            if key != self.last:
                self.last = key
                print('[%s] #%d valid=%s reason=%s planner_reason=%s vx=%.3f wz=%.3f' % (
                    time.strftime('%H:%M:%S'), self.count,
                    intent.get('valid'), intent.get('reason'),
                    intent.get('planner_reason'),
                    float(intent.get('vx_mps') or 0.),
                    float(intent.get('wz_rps') or 0.)), flush=True)

    path = Path(args.output if args.output
                else 'intent_log_%s.jsonl' % time.strftime('%Y%m%d_%H%M%S'))
    rclpy.init()
    node = Recorder(path)
    deadline = time.monotonic() + args.duration if args.duration > 0 else None
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if deadline is not None and time.monotonic() >= deadline:
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.handle.flush()
        node.handle.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        print('wrote %d records to %s' % (node.count, path))
    return 0


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.


def analyze(args) -> int:
    records = []
    with Path(args.analyze).open(encoding='utf-8') as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except (ValueError, json.JSONDecodeError):
                continue
            intent = row.get('intent') or {}
            records.append((float(row.get('wall_s') or 0.), intent))
    if not records:
        print('no records in %s' % args.analyze)
        return 1
    segments = []
    for wall_s, intent in records:
        key = _fields(intent)
        if segments and segments[-1][0] == key:
            segments[-1][2] = wall_s
            segments[-1][3] += 1
            segments[-1][4] = max(segments[-1][4], abs(_number(intent.get('vx_mps'))))
        else:
            segments.append([key, wall_s, wall_s, 1, abs(_number(intent.get('vx_mps')))])
    zero_total = 0.
    print('=== intent timeline: %d records, %d segments, %.1f s ===' % (
        len(records), len(segments), segments[-1][2]-segments[0][1]))
    print('%-8s %-7s %-7s %-6s %-34s %s' % (
        'start', 'dur_s', 'frames', 'valid', 'reason', 'planner_reason'))
    for (valid, reason, planner_reason), t0, t1, n, vmax in segments:
        duration = t1-t0
        moving = valid and vmax < 0.005
        if moving:
            zero_total += duration
        print('%-8s %-7.2f %-7d %-6s %-34s %s%s' % (
            time.strftime('%H:%M:%S', time.localtime(t0)), duration, n,
            valid, reason, planner_reason, '   <-- zero speed' if moving else ''))
    print('total time at valid-but-zero-speed: %.1f s' % zero_total)
    last_key, last_t0, last_t1, last_n, _ = segments[-1]
    print('FINAL STATE (why it stopped): reason=%s planner_reason=%s valid=%s' % (
        last_key[1], last_key[2], last_key[0]))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--topic', default='/navi/intent')
    parser.add_argument('--output', default=None, help='JSONL output path')
    parser.add_argument('--duration', type=float, default=0.,
                        help='stop after N seconds (0 = until Ctrl-C)')
    parser.add_argument('--analyze', default=None,
                        help='analyse a recorded JSONL instead of recording')
    args = parser.parse_args()
    if args.analyze:
        return analyze(args)
    return record(args)


if __name__ == '__main__':
    sys.exit(main())
