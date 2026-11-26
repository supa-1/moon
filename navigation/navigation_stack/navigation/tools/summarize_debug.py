#!/usr/bin/env python3
"""Summarize a retained debug session without ROS or hardware access."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_ros.debug_log import motion_kind


def log_files(directory):
    backups = []
    for path in Path(directory).glob('debug.jsonl.*'):
        suffix = path.name.rsplit('.', 1)[-1]
        if suffix.isdigit():
            backups.append((int(suffix), path))
    result = [path for _, path in sorted(backups, reverse=True)]
    current = Path(directory)/'debug.jsonl'
    if current.exists():
        result.append(current)
    return result


def summarize(directory):
    directory = Path(directory)
    files = log_files(directory)
    if not files:
        raise ValueError('no debug.jsonl files found; check logger process, directory and disk status')
    kinds, reasons, strategies, motions = Counter(), Counter(), Counter(), Counter()
    localization_reasons = Counter()
    timeline, errors, commands = [], [], []
    invalid_lines = truncated = sequence_gaps = intent_gaps = 0
    first = last = previous = None
    last_status = last_health = last_localization_status = last_motion_status = None
    max_ages = {}
    for path in files:
        with path.open(encoding='utf-8', errors='replace') as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict) or row.get('schema') != 'navi-debug-v1':
                        raise ValueError('unsupported row')
                    payload = row.get('payload')
                    if not isinstance(payload, dict):
                        raise ValueError('payload must be object')
                    elapsed = float(row['elapsed_s'])
                    if not math.isfinite(elapsed):
                        raise ValueError('invalid time')
                    sequence = row['sequence']
                    if type(sequence) is not int:
                        raise ValueError('invalid sequence')
                except (KeyError, TypeError, ValueError):
                    invalid_lines += 1
                    continue
                if previous is not None and sequence != previous+1:
                    sequence_gaps += 1
                previous = sequence
                first = elapsed if first is None else min(first, elapsed)
                last = elapsed if last is None else max(last, elapsed)
                kind = row.get('kind')
                kinds[kind] += 1
                truncated += bool(row.get('truncated'))
                if row.get('truncated'):
                    continue
                if kind == 'intent':
                    reasons[str(payload.get('reason'))] += 1
                    strategies[str(payload.get('planner_reason'))] += 1
                    motions[motion_kind(payload)] += 1
                    for name in ('plan_age_s', 'pose_age_s', 'decision_receipt_age_s'):
                        value = payload.get(name)
                        if isinstance(value, (float, int)) and math.isfinite(value):
                            max_ages[name] = max(max_ages.get(name, value), value)
                elif kind == 'state_change':
                    timeline.append(dict(elapsed_s=elapsed, channel=payload.get('channel'),
                                         state=payload.get('current')))
                    if payload.get('channel') == 'status':
                        last_status = payload.get('snapshot')
                elif kind == 'status':
                    last_status = payload
                elif kind == 'localization_status':
                    # Preserve unknown estimator fields for future diagnoses.
                    last_localization_status = payload
                    localization_reasons[str(payload.get('reason'))] += 1
                elif kind == 'motion_status':
                    last_motion_status = payload
                elif kind == 'heartbeat':
                    last_health = payload
                    if payload.get('writer', {}).get('error'):
                        errors.append(dict(elapsed_s=elapsed, writer=payload['writer']))
                elif kind == 'command_observed':
                    commands.append(dict(elapsed_s=elapsed, **payload))
                elif kind == 'intent_sequence_gap':
                    intent_gaps += 1
    return dict(scope='retained observer logs only; no claim of actual actuator movement',
        session=str(directory), files=[p.name for p in files], first_elapsed_s=first,
        last_elapsed_s=last, retained_span_s=None if first is None else last-first,
        record_counts=dict(kinds), advice_motion_counts=dict(motions), intent_reasons=dict(reasons),
        planner_reasons=dict(strategies), max_reported_age_s=max_ages,
        malformed_lines=invalid_lines, truncated_records=truncated,
        log_sequence_discontinuities=sequence_gaps, intent_sequence_gap_events=intent_gaps,
        observed_commands=commands, timeline=timeline, last_planner_status=last_status,
        last_localization_status=last_localization_status,
        last_motion_status=last_motion_status,
        localization_sample_reasons=dict(localization_reasons),
        last_heartbeat=last_health, writer_errors=errors,
        retention_note='rotation removes old segments; gaps/timing do not prove a robot stopped')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--json', type=Path, help='write full machine-readable summary')
    args = parser.parse_args()
    try:
        result = summarize(args.session)
    except (ValueError, OSError) as exc:
        parser.exit(2, str(exc)+'\n')
    if args.json:
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Session:', result['session'])
    print('Retained seconds:', result['retained_span_s'])
    print('Advice (not actual motion):', result['advice_motion_counts'])
    print('Intent reasons:', result['intent_reasons'])
    print('Planner strategies:', result['planner_reasons'])
    print('Sampled localization reasons (not source frame counts):', result['localization_sample_reasons'])
    print('Last localization status:', json.dumps(result['last_localization_status'], ensure_ascii=False))
    print('Last motion status (source-defined fields):', json.dumps(result['last_motion_status'], ensure_ascii=False))
    print('Malformed/truncated/log gaps:', result['malformed_lines'], result['truncated_records'], result['log_sequence_discontinuities'])
    print('Last heartbeat:', json.dumps(result['last_heartbeat'], ensure_ascii=False))
    print('Last 30 state changes:')
    for entry in result['timeline'][-30:]:
        print('%.3f %s %s' % (entry['elapsed_s'], entry['channel'], json.dumps(entry['state'], ensure_ascii=False)))


if __name__ == '__main__':
    main()
