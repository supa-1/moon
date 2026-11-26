#!/usr/bin/env python3
"""Measure complete finite-scan updates at entry and after entry, without ROS.

Run this script in a separate Python process for each --package-root. The
selected package's all_branches_probe supplies both the real core construction
and physical ray caster. This is a stationary, initially empty-map cost probe;
it is not a target-CPU/DDS/TF benchmark or a coverage/real-motion certificate.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np


def distribution(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return dict(count=0, p50=None, p95=None, maximum=None)
    return dict(count=int(values.size), p50=float(np.percentile(values, 50)),
                p95=float(np.percentile(values, 95)), maximum=float(values.max()))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_probe(package_root):
    path = package_root / 'navigation/tools/all_branches_probe.py'
    spec = importlib.util.spec_from_file_location('selected_all_branches_probe', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def direction(decision, pose):
    if decision.should_stop or decision.motion_mode != 'track' or decision.waypoint_xy is None:
        return None
    dx, dy = decision.waypoint_xy[0] - pose.x, decision.waypoint_xy[1] - pose.y
    angle = math.atan2(dy, dx) - pose.yaw
    angle = math.atan2(math.sin(angle), math.cos(angle))
    if abs(angle) <= math.radians(1.):
        return 0
    return 1 if angle > 0 else -1


def run_case(probe, scenario, frames, dt):
    clock = [0.]
    explorer, _ = probe.make_explorer(lambda: clock[0])
    explorer.set_control_active(False)
    profile = probe.read_profile()
    scan_config = profile['navi_intent_scan']
    scanner = probe.Scanner(probe.PhysicalCave(scenario), max_range=scan_config['range_max'])
    # Keep the physical ray caster, with production angular density and range.
    scanner.angles = np.arange(scan_config['angle_min'], scan_config['angle_max'],
                               scan_config['angle_increment'])
    scanner.body_x = np.cos(scanner.angles)[:, None] * scanner.distances
    scanner.body_y = np.sin(scanner.angles)[:, None] * scanner.distances
    case = dict(scenario=scenario, rays_per_scan=len(scanner.angles),
                scan_range_max_m=scanner.max_range, control_active=False,
                map_resolution_m=explorer.config.map.resolution_m,
                initial_map_size_m=[explorer.config.map.size_x_m, explorer.config.map.size_y_m],
                frontier_refresh_s=explorer.continuous_config.frontier_refresh_s,
                phases={})
    for phase, pose in (('entry_stationary', probe.Pose2D(0., 0., 0.)),
                        ('post_entry_stationary', probe.Pose2D(.6, 0., 0.))):
        before = explorer.mission_metadata(include_ledger=False)
        before_metrics = before['planning_metrics']
        scan_count_before = explorer.grid.scan_count
        rows, reasons, states = [], Counter(), Counter()
        previous_nonzero_direction, switches = None, 0
        for frame in range(frames):
            clock[0] += dt
            scan = scanner.scan(pose, 100. + clock[0])
            finite = int(np.count_nonzero(np.isfinite(scan.ranges_m)))
            if finite == 0:
                raise AssertionError('Cost probe requires actual finite physical rays on every update')
            wall_start, cpu_start = time.perf_counter(), time.process_time()
            decision = explorer.update(pose, scan)
            cpu_s, wall_s = time.process_time() - cpu_start, time.perf_counter() - wall_start
            metadata = explorer.mission_metadata(include_ledger=False)
            if phase == 'post_entry_stationary' and metadata.get('entry_commitment_active'):
                raise AssertionError('Post-entry sample still has the entry gate active')
            sign = direction(decision, pose)
            if sign not in (None, 0):
                if previous_nonzero_direction is not None and sign != previous_nonzero_direction:
                    switches += 1
                previous_nonzero_direction = sign
            rows.append(dict(frame=frame, scan_stamp_s=scan.stamp_s,
                finite_rays=finite, update_wall_s=wall_s, update_cpu_s=cpu_s,
                integrated_scan_count=explorer.grid.scan_count,
                stages_s=dict(explorer.last_update_timing_s),
                reason=decision.reason, state=decision.state.value,
                waypoint_xy=decision.waypoint_xy, route_lateral_sign=sign,
                entry_active=metadata.get('entry_commitment_active'),
                ledger_size=sum(metadata.get(name, 0) for name in (
                    'pending_count', 'visited_count', 'deferred_count', 'resolved_observation_count')),
                metrics=dict(metadata['planning_metrics'])))
            reasons[decision.reason] += 1
            states[decision.state.value] += 1
        after = explorer.mission_metadata()
        metrics = after['planning_metrics']
        stage_names = sorted(set().union(*(row['stages_s'].keys() for row in rows)))
        refreshes = metrics.get('ledger_refreshes', 0) - before_metrics.get('ledger_refreshes', 0)
        if explorer.grid.scan_count - scan_count_before != frames:
            raise AssertionError('Not every measured finite scan was integrated')
        if phase == 'post_entry_stationary' and frames * dt >= case['frontier_refresh_s'] and refreshes <= 0:
            raise AssertionError('Post-entry global ledger refresh did not run')
        summary = dict(frames=frames, pose_xy_yaw=[pose.x, pose.y, pose.yaw],
            update_wall_s=distribution([row['update_wall_s'] for row in rows]),
            update_cpu_s=distribution([row['update_cpu_s'] for row in rows]),
            stages_s={name: distribution([row['stages_s'][name] for row in rows
                                         if name in row['stages_s']]) for name in stage_names},
            finite_rays=distribution([row['finite_rays'] for row in rows]),
            state_counts=dict(states), reason_counts=dict(reasons),
            route_sign_switches=switches,
            route_sign_deadband_deg=1.,
            ledger_size=len(after.get('branch_ledger', [])),
            ledger_status_counts=dict(Counter(item['status'] for item in after.get('branch_ledger', []))),
            ledger_refreshes=refreshes, planning_metrics_final=metrics,
            integrated_scans=explorer.grid.scan_count - scan_count_before,
            counter_deltas={key: metrics.get(key, 0) - before_metrics.get(key, 0)
                            for key in ('global_searches', 'global_layer_builds', 'route_cache_hits',
                                        'mapping_only_updates', 'entry_searches', 'entry_retargets',
                                        'entry_invalidations', 'ledger_refreshes')},
            entry_active_final=after.get('entry_commitment_active'),
            map_shape=[explorer.grid.height, explorer.grid.width],
            rows=rows)
        case['phases'][phase] = summary
        print(json.dumps(dict(scenario=scenario, phase=phase,
            update_wall_s=summary['update_wall_s'], ledger_refreshes=refreshes,
            ledger_size=summary['ledger_size'], route_sign_switches=switches)), flush=True)
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frames', type=int, default=100)
    parser.add_argument('--dt', type=float, default=.1)
    parser.add_argument('--scenarios', nargs='+', choices=('short_side', 'nested'),
                        default=['short_side', 'nested'])
    args = parser.parse_args()
    if args.frames <= 0 or not math.isfinite(args.dt) or args.dt <= 0:
        parser.error('frames and dt must be positive')
    package_root = args.package_root.resolve()
    probe = load_probe(package_root)
    core_path = package_root / 'navigation/src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py'
    imported_core = Path(sys.modules[probe.ContinuousExplorer.__module__].__file__).resolve()
    if imported_core != core_path:
        raise AssertionError('Selected package does not match imported core module')
    result = dict(schema_version=1, package_root=str(package_root),
        core_sha256=digest(core_path),
        imported_core_module=str(imported_core),
        exploration_source_sha256={path.name: digest(path) for path in sorted(core_path.parent.glob('*.py'))},
        production_profile_sha256=digest(package_root / 'navigation/src/navi_intent_ros/config/continuous_explore.yaml'),
        process_id=os.getpid(), python=sys.version, platform=platform.platform(),
        cpu_count=os.cpu_count(), numpy_version=np.__version__,
        elapsed_sensor_step_s=args.dt,
        scope='Full core.update only, including scan mapping, local/global layers, ledger and decision; physical ray casting and metadata collection are outside timing.',
        limitations=['Stationary synthetic physical scenes; no ROS/DDS/TF, worker scheduling, publishing or robot dynamics.',
                     'Desktop CPU timings do not certify target robot CPU latency.',
                     'Post-entry keeps preview control inactive to avoid artificial stuck recovery; full production ledger refresh remains enabled.',
                     'Each phase includes all frames and initial transitions; no discarded warm-up.'],
        cases=[run_case(probe, name, args.frames, args.dt) for name in args.scenarios])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')
    print(str(args.output.resolve()), flush=True)


if __name__ == '__main__':
    main()
