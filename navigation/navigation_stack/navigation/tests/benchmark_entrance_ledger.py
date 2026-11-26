#!/usr/bin/env python3
"""Portable same-input entrance-ledger CPU replay; no ROS or robot commands."""
import argparse
from copy import deepcopy
import cProfile
import hashlib
import json
from pathlib import Path
import pstats
import sys
import time

import numpy as np

from benchmark_observed_field import core_dir, mission_modules, read_profile, restore_mission


def behavior(explorer, decision):
    return dict(decision=None if decision is None else dict(
        state=decision.state.value, reason=decision.reason, stop=decision.should_stop,
        mode=decision.motion_mode, waypoint=decision.waypoint_xy,
        path=np.asarray(decision.path_xy).tolist(), target_yaw=decision.target_yaw_rad,
        direction=decision.turn_direction), selected=explorer._selected_id,
        ledger=deepcopy(explorer._ledger), commitment=deepcopy(explorer._branch_commitment),
        returning=explorer._auto_return, explicit_return=explorer._explicit_return,
        actual_trail=deepcopy(explorer._actual_trail))


def stats(values):
    return dict(min_s=min(values), p50_s=float(np.median(values)), max_s=max(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-root', type=Path, required=True)
    parser.add_argument('--baseline-core-root', type=Path)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--poses', type=Path, required=True)
    parser.add_argument('--profile', type=Path, help='Same flat planner ROS YAML for both sides.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    source = core_dir(args.core_root)
    baseline = core_dir(args.baseline_core_root) if args.baseline_core_root else source
    sys.path.insert(0, str(source.parents[1]))
    from navi_intent_core.types import Pose2D
    with np.load(args.fixture, allow_pickle=False) as file:
        raw = {key: file[key].copy() for key in file.files}
    metadata = json.loads(str(raw['metadata_json']))
    mission, stamp = metadata['mission'], metadata['scan_stamp_s']
    poses = [json.loads(line) for line in args.poses.read_text('utf8').splitlines() if line.strip()]
    poses = [row for row in poses if row['stamp_s'] <= stamp]
    profile_path = args.profile or source.parents[3].parent / 'profiles/continuous_explore.yaml'
    if not profile_path.is_file() and args.profile is None:
        profile_path = source.parents[3] / 'src/navi_intent_ros/config/continuous_explore.yaml'
    profile = read_profile(profile_path)
    modules = [mission_modules(baseline, 'navi_intent_core._entrance_baseline'),
               mission_modules(source, 'navi_intent_core._entrance_modified')]
    pose = Pose2D(*mission['last_pose_xy_yaw'])

    def restore(side):
        explorer = restore_mission(modules[side], raw, mission, poses, profile)
        explorer._branch_commitment = deepcopy(mission.get('branch_commitment'))
        if len(explorer._actual_trail) != mission['recorded_actual_pose_count']:
            raise ValueError('Recorded pose trail could not be reconstructed exactly.')
        return explorer

    keys = ('global_layers', 'refresh_ledger', 'choose_pending', 'combined', 'full_update')
    timing = [{key: [] for key in keys} for _ in range(2)]
    outputs = [dict(refresh=[], full=[]) for _ in range(2)]
    stages, entrance_metrics = [{}, {}], [{}, {}]
    unchanged = [True, True]
    roi_shapes = []
    for iteration in range(args.repeats):
        for side in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            explorer = restore(side)
            t0 = time.perf_counter()
            snapshot, mask, inflated = explorer._global_layers()
            t1 = time.perf_counter()
            explorer._refresh_ledger(pose, snapshot, mask, inflated=inflated)
            t2 = time.perf_counter()
            decision = explorer._choose_pending(pose, snapshot, mask)
            t3 = time.perf_counter()
            roi_shapes.append(list(snapshot.shape))
            for key, elapsed in (('global_layers', t1-t0), ('refresh_ledger', t2-t1),
                                 ('choose_pending', t3-t2), ('combined', t3-t0)):
                timing[side][key].append(elapsed)
            outputs[side]['refresh'].append(behavior(explorer, decision))
            for key, value in explorer._planning_metrics.items():
                if key.startswith('ledger_'):
                    entrance_metrics[side].setdefault(key, []).append(value)
            explorer = restore(side)
            scan = modules[side]['types'].LaserScan2D(np.full(360, np.nan),
                np.deg2rad(np.arange(-180., 180.)), 8., stamp)
            started = time.perf_counter()
            decision = explorer.update(pose, scan)
            timing[side]['full_update'].append(time.perf_counter()-started)
            outputs[side]['full'].append(behavior(explorer, decision))
            for key, value in explorer.last_update_timing_s.items():
                stages[side].setdefault(key, []).append(value)
            unchanged[side] &= (np.array_equal(explorer.grid._log_odds, raw['log_odds'])
                and np.array_equal(explorer.grid._observed, raw['observed'])
                and explorer.grid.origin_xy == tuple(raw['origin_xy']))

    # Profiling overhead is kept OUTSIDE timing samples above. Use a fresh
    # mission again so counters cannot depend on warmed path/proof caches.
    profiles = []
    for side in (0, 1):
        explorer = restore(side)
        snapshot, mask, inflated = explorer._global_layers()
        profile_run = cProfile.Profile()
        profile_run.runcall(explorer._refresh_ledger, pose, snapshot, mask, inflated=inflated)
        records = []
        for (file, line, name), (primitive, calls, self_s, cumulative_s, _) in pstats.Stats(profile_run).stats.items():
            if 'exploration' in file:
                records.append(dict(function=name, file=Path(file).name, line=line,
                    calls=calls, self_s=self_s, cumulative_s=cumulative_s))
        profiles.append(sorted(records, key=lambda item: -item['cumulative_s'])[:25])

    checks = {kind+'_all_outputs_equal': all(value == outputs[0][kind][0]
        for side in outputs for value in side[kind]) for kind in ('refresh', 'full')}
    checks.update(raw_evidence_unchanged=all(unchanged),
                  roi_shapes_equal=all(shape == roi_shapes[0] for shape in roi_shapes))
    report = dict(scope='Offline exact same-input replay; no Jetson/ROS deadline claim.',
        baseline_root=str(baseline), core_root=str(source),
        source_sha256=[hashlib.sha256((root/'continuous_mission.py').read_bytes()).hexdigest()
                       for root in (baseline, source)],
        ledger_refresh_policy=getattr(modules[1]['continuous_mission'], 'LEDGER_REFRESH_POLICY', None),
        fixture_sha256=hashlib.sha256(args.fixture.read_bytes()).hexdigest(),
        poses_sha256=hashlib.sha256(args.poses.read_bytes()).hexdigest(),
        config_source=str(profile_path), repeats=args.repeats, normalized_clock_s=1000.,
        restored_pose_rows=len(poses), restored_trail_count=mission['recorded_actual_pose_count'],
        input_ledger_count=len(mission['branch_ledger']), selected_input_branch=mission['selected_branch_id'],
        original_map_shape=list(raw['observed'].shape), working_map_shape=roi_shapes[0],
        timings={key: dict(baseline=stats(timing[0][key]), modified=stats(timing[1][key]),
            median_speedup=float(np.median(timing[0][key])/np.median(timing[1][key]))) for key in keys},
        full_update_stages=[{key: stats(values) for key, values in item.items()} for item in stages],
        ledger_metrics=[{key: (stats(values) if key.endswith('_s') else sorted(set(values)))
                         for key, values in item.items()} for item in entrance_metrics],
        profiled_refresh_functions=profiles, checks=checks, success=all(checks.values()),
        output_summary={kind: {key: value for key, value in outputs[1][kind][0].items()
            if key not in ('ledger', 'actual_trail')} for kind in ('refresh', 'full')},
        limitations=['Recorded final map and pose trail; not complete original scan history.',
            'The same profile is used on both sides; branch commitment and ledger restored. '
            'Unserialized route/recovery caches are cold, clock fixed to 1000, refresh forced.',
            'NaN scan is a no-new-evidence computation probe, not valid live navigation input.',
            'Local Python timings cannot prove the Jetson 0.8-second deadline.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', 'utf8')
    print(json.dumps({key: report[key] for key in ('success', 'checks', 'timings', 'ledger_metrics')}, indent=2))
    if not report['success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
