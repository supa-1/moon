#!/usr/bin/env python3
"""Same-machine subprocess comparison of repeated scans on retained missions.

This is offline CPU timing, not ROS scheduling or Jetson end-to-end latency.
The full corridor and distant ledger goal grow; every current local check keeps
the configured physical footprint. Global planning is included when due.
"""
import argparse
from dataclasses import fields, replace
import json
from pathlib import Path
import subprocess
import sys
import time


def measure(package_root, samples):
    sys.path.insert(0, str(package_root/'navigation/src/navi_intent_ros'))
    import numpy as np
    from navi_intent_core.exploration import Pose2D
    from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
    from navi_intent_core.exploration.turn_return import TurnReturnExplorer
    from navi_intent_core.exploration.types import ExplorerConfig, OccupancyMapConfig, LaserScan2D
    from navi_intent_core.exploration.planning import traversable_line_of_sight
    rows = []
    for size in (20., 60., 100.):
        config = ExplorerConfig(map=OccupancyMapConfig(size_x_m=size, size_y_m=size,
            resolution_m=.1, auto_expand=False), return_home_enabled=True,
            exit_detection_enabled=False)
        config = replace(config, traversability=replace(config.traversability,
            robot_radius_m=.25, safety_margin_m=.03),
            planner=replace(config.planner, waypoint_lookahead_m=.35))
        base = TurnReturnExplorer(config)
        base.grid._log_odds.fill(4.)
        base.grid._observed.fill(True)
        row = base.grid.world_to_cell((0., 0.))[0]
        base.grid._log_odds[row-6:row+7, 2:-2] = -4.
        now = [0.]
        explorer = ContinuousExplorer(base, ContinuousConfig(startup_gate_enabled=False,
            known_unvisited_routes_enabled=False), clock=lambda: now[0])
        explorer._last_refresh = 1.e6
        explorer._add_branch('retained_far_branch', (size/2.-1., .05), 'observed_frontier')
        explorer._selected_id = 'retained_far_branch'
        times, cold_times, local_times, safe, goals = [], [], [], True, []
        previous_searches = 0
        for index in range(samples+1):
            now[0] = index*.05
            pose = Pose2D(index*.005, .05, 0.)
            scan = LaserScan2D(np.full(12, np.nan), np.linspace(-3.14, 3.14, 12), 4., 100.+now[0])
            started = time.perf_counter()
            result = explorer.update(pose, scan)
            elapsed = time.perf_counter()-started
            searches = getattr(explorer, '_planning_metrics', {}).get('global_searches', index+1)
            if index:
                times.append(elapsed)
                (cold_times if searches != previous_searches else local_times).append(elapsed)
            previous_searches = searches
            # Verification cost is intentionally outside timing.
            snapshot, mask = explorer._layers()
            start, goal = snapshot.world_to_cell((pose.x, pose.y)), snapshot.world_to_cell(result.waypoint_xy)
            safe &= result.motion_mode == 'track' and not result.should_stop
            safe &= start is not None and goal is not None and traversable_line_of_sight(mask, start, goal)
            goals.append(list(result.waypoint_xy))
        summary = explorer.mission_metadata()
        rows.append(dict(size_m=size, map_cells=base.grid.width*base.grid.height,
            samples=samples, p50_s=float(np.median(times)), p95_s=float(np.percentile(times, 95)),
            max_s=max(times), all_current_commands_safe=bool(safe), scans=base.grid.scan_count,
            includes_periodic_global_replans=True, ledger_discovery_disabled=True,
            cold_samples=len(cold_times), cold_p95_s=(float(np.percentile(cold_times, 95)) if cold_times else None),
            local_only_samples=len(local_times),
            retained_ledger_count=len(summary['branch_ledger']),
            retained_goal_xy=summary['branch_ledger'][0]['target_xy'],
            planning_metrics=summary.get('planning_metrics'), waypoints=goals))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-root', type=Path)
    parser.add_argument('--package-root', type=Path)
    parser.add_argument('--samples', type=int, default=40)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.package_root:
        print(json.dumps(measure(args.package_root, args.samples)))
        return
    current = Path(__file__).resolve().parents[2]
    results = {}
    for label, package in (('baseline', args.baseline_root), ('modified', current)):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
            '--package-root', str(package), '--samples', str(args.samples)],
            check=True, capture_output=True, text=True)
        results[label] = json.loads(result.stdout)
    comparisons = []
    for old, new in zip(results['baseline'], results['modified']):
        comparisons.append(dict(map_cells=new['map_cells'], p50_speedup=old['p50_s']/new['p50_s'],
            p95_speedup=old['p95_s']/new['p95_s'],
            same_distant_ledger_goal=old['retained_goal_xy'] == new['retained_goal_xy'],
            both_current_commands_safe=old['all_current_commands_safe'] and new['all_current_commands_safe']))
    report = dict(scope=__doc__, packages=dict(baseline=str(args.baseline_root), modified=str(current)),
                  results=results, comparisons=comparisons)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(comparisons, indent=2))


if __name__ == '__main__':
    main()
