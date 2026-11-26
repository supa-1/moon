#!/usr/bin/env python3
"""Offline comparison with an unmodified package; no ROS or robot commands."""
import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/navi_intent_ros'))
from navi_intent_core.exploration import continuous_mission as current
from navi_intent_core.exploration import planning
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.types import ExplorerConfig, GridMapSnapshot, FREE, UNKNOWN


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed(call, repeats=5):
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        value = call()
        samples.append(time.perf_counter()-start)
    return value, float(np.median(samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.baseline_root/'src/navi_intent_ros/navi_intent_core/exploration'
    old_planning = load('navi_intent_core.exploration._perf_old_planning', source/'planning.py')
    old = load('navi_intent_core.exploration._perf_old_continuous', source/'continuous_mission.py')
    old.path_clearance_cost_multiplier = old_planning.path_clearance_cost_multiplier
    old.dijkstra_grid = old_planning.dijkstra_grid
    rows = []
    for density in (.007, .05, 1.):
        mask = np.random.default_rng(28).random((480, 480)) < density
        a, before = timed(lambda: old_planning.path_clearance_cost_multiplier(mask, .05, .5, 1.))
        b, after = timed(lambda: planning.path_clearance_cost_multiplier(mask, .05, .5, 1.))
        rows.append(dict(shape=list(mask.shape), active_cells=int(mask.sum()),
            density=density, baseline_median_s=before, modified_median_s=after,
            speedup=before/after, bitwise_equal=bool(np.array_equal(a, b))))
    mask = np.zeros((480, 480), dtype=bool)
    mask[240:245, 0:350] = True
    goals = []
    for col in range(20, 240, 20):
        mask[220:225, col:col+5] = True
        goals.append((222, col+2))
    goals.append((242, 345))
    cells = np.where(mask, FREE, UNKNOWN).astype(np.int8)
    snapshot = GridMapSnapshot(np.where(mask, .1, .5), mask.copy(), cells, .05, (0., 0.))
    config = ExplorerConfig()
    config = replace(config, planner=replace(config.planner, path_clearance_weight=1.))
    pose = Pose2D(*snapshot.cell_to_world((242, 5)), 0.)
    def make(module):
        base = SimpleNamespace(config=config, grid=SimpleNamespace(known_fraction=snapshot.known_fraction),
                               mission_phase='exploring')
        ex = module.ContinuousExplorer(base)
        ex._remember_pose(pose)
        for i, goal in enumerate(goals):
            ex._add_branch(str(i), snapshot.cell_to_world(goal), 'observed_frontier')
        ex._selected_id = '0'
        return ex
    old_ex, new_ex = make(old), make(current)
    def select(ex):
        ex._selected_id = '0'
        return ex._choose_pending(pose, snapshot, mask)
    a, before = timed(lambda: select(old_ex), repeats=3)
    b, after = timed(lambda: select(new_ex), repeats=3)
    comparison = dict(candidate_count=len(goals), reachable_goal_count=1,
        baseline_median_s=before, modified_median_s=after, speedup=before/after,
        selected_branch_equal=old_ex._selected_id == new_ex._selected_id,
        path_bitwise_equal=bool(np.array_equal(a.path_xy, b.path_xy)),
        waypoint_equal=a.waypoint_xy == b.waypoint_xy)
    report = dict(scope='Offline same-host synthetic workload; no Jetson, ROS, DDS or hardware timing claim.',
        clearance=rows, disconnected_candidates=comparison,
        success=all(row['bitwise_equal'] for row in rows) and comparison['selected_branch_equal']
            and comparison['path_bitwise_equal'] and comparison['waypoint_equal'])
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not report['success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
