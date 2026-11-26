#!/usr/bin/env python3
"""Offline same-host ledger benchmark against an immutable source package."""
import argparse
from copy import deepcopy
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
from navi_intent_core.exploration import planning, traversability
from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration.types import (
    FREE, OCCUPIED, UNKNOWN, ExplorerConfig, GridMapSnapshot)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def timed(call, repeats=5):
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        result = call()
        samples.append(time.perf_counter()-started)
    return result, float(np.median(samples))


def fixture(kind):
    cells = np.full((480, 480), UNKNOWN, dtype=np.int8)
    cells[220:250, 160:370] = FREE
    cells[160:320, 260:285] = FREE
    cells[219, 160:370] = OCCUPIED
    cells[250, 160:370] = OCCUPIED
    if kind == 'many_small_frontiers':
        cells[210:270, 150:390] = FREE
        for row in range(216, 264, 9):
            for col in range(156, 384, 12):
                cells[row:row+2, col:col+2] = UNKNOWN
    return GridMapSnapshot(np.where(cells == FREE, .1, np.where(cells == OCCUPIED, .9, .5)),
        cells != UNKNOWN, cells, .05, (-12., -12.))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.baseline_root/'src/navi_intent_ros/navi_intent_core/exploration'
    old_trav = load('navi_intent_core.exploration._ledger_old_trav', source/'traversability.py')
    old_planning = load('navi_intent_core.exploration._ledger_old_plan', source/'planning.py')
    old_frontier = load('navi_intent_core.exploration._ledger_old_frontier', source/'frontier.py')
    old = load('navi_intent_core.exploration._ledger_old', source/'continuous_mission.py')
    old_frontier.local_clearance_m = old_trav.local_clearance_m
    old.extract_frontier_clusters = old_frontier.extract_frontier_clusters
    old.dijkstra_grid = old_planning.dijkstra_grid
    old.inflate_occupied = old_trav.inflate_occupied
    config = ExplorerConfig()
    config = replace(config, traversability=replace(config.traversability,
        robot_radius_m=.25, safety_margin_m=.03))
    rows = []
    for kind in ('cross_corridor', 'many_small_frontiers'):
        snapshot = fixture(kind)
        pose = Pose2D(0., 0., 0.)
        mask = (snapshot.classification == FREE) & ~old_trav.inflate_occupied(snapshot, config.traversability)
        def run(module):
            base = SimpleNamespace(config=config,
                grid=SimpleNamespace(known_fraction=snapshot.known_fraction), mission_phase='exploring')
            ex = module.ContinuousExplorer(base)
            ex._remember_pose(pose)
            ex._refresh_ledger(pose, snapshot, mask)
            # A second snapshot refresh exercises matching, already-travelled
            # evidence and persistent pending/visited entries as well.
            ex._time += 1.1
            ex._remember_pose(Pose2D(.10, 0., 0.))
            ex._refresh_ledger(Pose2D(.10, 0., 0.), snapshot, mask)
            return deepcopy(ex._ledger)
        before_ledger, before = timed(lambda: run(old), 3)
        after_ledger, after = timed(lambda: run(current), 3)
        rows.append(dict(fixture=kind, shape=list(snapshot.shape), traversable_cells=int(mask.sum()),
            ledger_entries=len(after_ledger), refreshes=2, baseline_median_s=before,
            modified_median_s=after, speedup=before/after, exact_ledger_equal=before_ledger == after_ledger))
    rng = np.random.default_rng(28)
    grid = rng.random((480,480)) < .8
    queries = [(240+i, 240-i) for i in range(20)]
    a, before = timed(lambda: [old_trav.local_clearance_m(grid, cell, .05, 2.) for cell in queries])
    b, after = timed(lambda: [traversability.local_clearance_m(grid, cell, .05, 2.) for cell in queries])
    report = dict(scope='Offline Windows comparison, not Jetson/ROS timing or a guarantee of upstream latency.',
        branch_ledger=rows, local_clearance=dict(queries=len(queries), baseline_median_s=before,
            modified_median_s=after, speedup=before/after, exact_equal=a == b),
        success=all(row['exact_ledger_equal'] for row in rows) and a == b)
    args.output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    if not report['success']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
