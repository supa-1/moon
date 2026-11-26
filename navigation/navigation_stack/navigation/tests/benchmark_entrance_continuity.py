#!/usr/bin/env python3
"""Reproduce the recorded ledger replay and 20-query entrance benchmark.

Run with the same Python environment as the navigation tests. Defaults point
to this task's immutable pre-centering reference, recorded fixture and current
workspace. All operations are offline; no ROS, SDK or robot is contacted.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np

from benchmark_observed_field import core_dir, mission_modules


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def production_hashes(core):
    """Bind both isolated production trees, including config and shared types."""
    navigation = core.parents[3]
    return {path.relative_to(navigation).as_posix(): sha256(path)
            for path in sorted((navigation / 'src/navi_intent_ros').rglob('*'))
            if path.is_file() and path.suffix in ('.py', '.yaml', '.yml')}


def synthetic_benchmark(source, baseline, repeats):
    modules = [mission_modules(baseline, 'navi_intent_core._twenty_baseline'),
               mission_modules(source, 'navi_intent_core._twenty_modified')]
    mask = np.ones((31, 81), dtype=bool)
    resolution, origin, start = .1, (-4.05, -1.55), (15, 70)
    goals = [(row, 5) for row in range(5, 25)]
    snapshots, distances = [], []
    for module in modules:
        types = module['types']
        snapshots.append(types.GridMapSnapshot(np.full(mask.shape, .1), mask.copy(),
            np.full(mask.shape, types.FREE, np.int8), resolution, origin))
        planning = importlib.import_module(module['continuous_mission'].__package__ + '.planning')
        distances.append(planning.dijkstra_grid(mask, start, resolution)[0])
    np.testing.assert_array_equal(distances[0], distances[1])
    timings, outputs, astar_calls = [[], []], [[], []], [[], []]
    summary_flags = None
    for iteration in range(repeats):
        for side in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            module, snapshot = modules[side], snapshots[side]
            base = SimpleNamespace(config=module['types'].ExplorerConfig(),
                                   grid=SimpleNamespace(origin_xy=origin))
            explorer = module['continuous_mission'].ContinuousExplorer(base, clock=lambda: 1000.)
            explorer._home, explorer._initial_yaw = (0., 0.), 0.
            explorer.last_pose_xy_yaw = (*snapshot.cell_to_world(start), 0.)
            explorer._planning_metrics.update(ledger_entrance_queries=0, ledger_entrance_s=0.,
                ledger_entrance_build_s=0., ledger_entrance_proofs=0,
                ledger_entrance_astar_calls=0, ledger_entrance_component_cells=0)
            context = dict(snapshot=snapshot, mask=mask, start=start, home=(0., 0.),
                initial_yaw=0., pose=tuple(explorer.last_pose_xy_yaw),
                reachable=np.isfinite(distances[side]), topology=None,
                distances=distances[side], departure_flags=None, results={})
            # Include the old topology build or new departure summary and all
            # 20 real production queries. Shared ledger Dijkstra is excluded
            # on both sides; neither side has a warmed classification cache.
            started = time.perf_counter()
            result = [bool(explorer._leaves_home_backwards(snapshot.cell_to_world(goal),
                snapshot, mask, context=context)) for goal in goals]
            timings[side].append(time.perf_counter() - started)
            outputs[side].append(result)
            astar_calls[side].append(explorer._planning_metrics['ledger_entrance_astar_calls'])
            if side == 1:
                summary_flags = context['departure_flags']
    old, new = outputs[0][0], outputs[1][0]
    checks = dict(no_new_exclusions=all(not b or a for a, b in zip(old, new)),
        identical_repeated_results=all(value == outputs[side][0]
            for side in (0, 1) for value in outputs[side]),
        expected_conservative_ties=(sum(old) == 20 and sum(new) == 9),
        no_modified_astar_calls=all(count == 0 for count in astar_calls[1]))
    return dict(scope='Synthetic mixed-exit graph with 20 entrance queries; shared ledger '
        'Dijkstra excluded equally from both timing samples. Development CPU, no Jetson deadline claim.',
        shape=list(mask.shape), resolution_m=resolution, origin_xy=origin, start_cell=start,
        home_xy=(0., 0.), initial_yaw_rad=0., reachable_cells=int(np.count_nonzero(np.isfinite(distances[0]))),
        queries=len(goals), repeats=repeats, baseline_astar_calls=astar_calls[0],
        modified_astar_calls=astar_calls[1], baseline_samples_s=timings[0], modified_samples_s=timings[1],
        baseline_median_s=statistics.median(timings[0]), modified_median_s=statistics.median(timings[1]),
        median_speedup=statistics.median(timings[0])/statistics.median(timings[1]),
        old_excluded=sum(old), new_excluded=sum(new), conservatively_retained=sum(a and not b for a, b in zip(old, new)),
        semantic_difference='The baseline excludes 20 goals using one A* predecessor tie; the new '
        'summary excludes 9 and retains 11 with an equal-shortest nonrear or home-avoiding alternative. '
        'This deliberate conservative difference preserves branch obligations; it is not exact tie parity.',
        query_results=[dict(cell=goal, world_xy=snapshots[1].cell_to_world(goal),
            old_excluded=a, new_excluded=b, shortest_departure_flags=int(summary_flags[goal]))
            for goal, a, b in zip(goals, old, new)], checks=checks, success=all(checks.values()))


def main():
    script = Path(__file__).resolve()
    navigation, task = script.parents[1], script.parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--core-root', type=Path, default=navigation)
    parser.add_argument('--baseline-core-root', type=Path, default=task / 'precenter_reference/navi_before_centerline_backup_20261104/navigation')
    parser.add_argument('--fixture', type=Path, default=script.parent / 'fixtures/navi_left_bend_20261103_final.npz')
    parser.add_argument('--poses', type=Path, default=script.parent / 'fixtures/navi_left_bend_20261103_poses.jsonl')
    parser.add_argument('--profile', type=Path, default=navigation.parent / 'profiles/continuous_explore.yaml')
    parser.add_argument('--output-dir', type=Path, default=task / 'analysis')
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    source, baseline = core_dir(args.core_root), core_dir(args.baseline_core_root)
    hashes = dict(baseline=production_hashes(baseline), modified=production_hashes(source))
    inputs = {str(path.resolve()): sha256(path) for path in (args.fixture, args.poses, args.profile)}
    scripts = {path.name: sha256(path) for path in (script, script.parent / 'benchmark_entrance_ledger.py',
                                                 script.parent / 'benchmark_observed_field.py')}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixture_report = args.output_dir / 'entrance_departure_benchmark.json'
    command = [sys.executable, str(script.parent / 'benchmark_entrance_ledger.py'),
        '--core-root', str(source), '--baseline-core-root', str(baseline),
        '--fixture', str(args.fixture), '--poses', str(args.poses), '--profile', str(args.profile),
        '--output', str(fixture_report), '--repeats', str(args.repeats)]
    subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
    sys.path.insert(0, str(source.parents[1]))
    synthetic = synthetic_benchmark(source, baseline, args.repeats)
    if hashes != dict(baseline=production_hashes(baseline), modified=production_hashes(source)):
        raise RuntimeError('Production source changed during the benchmark; rerun after source freeze.')
    recorded = json.loads(fixture_report.read_text('utf8'))
    provenance = dict(production_sha256=hashes, input_sha256=inputs, benchmark_script_sha256=scripts,
        production_unchanged_during_run=True, reproduction_command=[sys.executable, str(script),
            '--core-root', str(source), '--baseline-core-root', str(baseline),
            '--fixture', str(args.fixture), '--poses', str(args.poses), '--profile', str(args.profile),
            '--output-dir', str(args.output_dir.resolve()), '--repeats', str(args.repeats)])
    reports = [('entrance_departure_benchmark.json', recorded),
               ('entrance_departure_20_query_benchmark.json', synthetic)]
    for name, report in reports:
        report.update(provenance)
        (args.output_dir / name).write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', 'utf8')
    manifest = dict(success=recorded['success'] and synthetic['success'], **provenance,
        reports_sha256={name: sha256(args.output_dir / name) for name, _ in reports})
    (args.output_dir / 'entrance_departure_benchmark_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)+'\n', 'utf8')
    print(json.dumps(dict(success=manifest['success'], recorded_checks=recorded['checks'],
        recorded_timings=recorded['timings'], synthetic={key: synthetic[key] for key in
        ('checks', 'baseline_median_s', 'modified_median_s', 'median_speedup',
         'old_excluded', 'new_excluded', 'conservatively_retained')}), indent=2))
    if not manifest['success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
