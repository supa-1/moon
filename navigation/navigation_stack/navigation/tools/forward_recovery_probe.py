#!/usr/bin/env python3
"""Empty-map, forward-LiDAR-only recovery regression; no ROS or robot calls.

The physical fixture is visible only to a ray caster and an independent
trajectory/footprint oracle. The real mapper, continuous planner and intent
engine receive poses and scans. A missing rear 180-degree sector is NaN,
never free space. Exact poses and ideal planar motion are simulation inputs;
this is not a hardware, localization or dynamics acceptance test.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, fields, replace
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from all_branches_probe import ROOT, SCENARIOS, PhysicalCave, Scanner, Pose2D
from navi_intent_core.exploration import GridMapSnapshot, ExplorerConfig, FREE, UNKNOWN, OCCUPIED
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.turn_return import TurnReturnExplorer
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


DEPLOYMENT_PROFILE = ROOT.parent / 'profiles/continuous_explore.yaml'


def read_deployment_profile():
    """Read the shipped scalar-only profile, including the BPX output limits."""
    result, section = {}, None
    for raw in DEPLOYMENT_PROFILE.read_text(encoding='utf-8').splitlines():
        line = raw.split('#', 1)[0].rstrip()
        if line and not line.startswith(' ') and line.endswith(':'):
            section = line[:-1]
            result[section] = {}
        elif line.startswith('    ') and ':' in line:
            key, value = line.strip().split(':', 1)
            value = value.strip()
            if value in ('true', 'false'):
                value = value == 'true'
            else:
                try:
                    value = float(value)
                except ValueError:
                    pass
            result[section][key] = value
    return result


def configured_values(defaults, source, prefix=''):
    result = {}
    for field in fields(defaults):
        key = prefix + field.name
        if key in source:
            value = source[key]
            result[field.name] = int(value) if type(getattr(defaults, field.name)) is int else value
    return result


def make_explorer(clock):
    data = read_deployment_profile()
    p, out = data['navi_intent_planner'], data['navi_intent_output']
    cfg = ExplorerConfig()
    direct = configured_values(cfg, p)
    # The deployed zero-size setting means unrestricted planning.
    direct['planning_window_size_m'] = None if p['planning_window_size_m'] <= 0 else p['planning_window_size_m']
    direct['return_replan_period_s'] = p['planning_period_s']
    map_cfg = replace(cfg.map, resolution_m=p['map_resolution_m'],
        size_x_m=p['map_size_x_m'], size_y_m=p['map_size_y_m'],
        center_xy=(p['map_center_x_m'], p['map_center_y_m']),
        miss_log_odds=p['map_miss_log_odds'])
    planner = configured_values(cfg.planner, p, 'planner_')
    for name in ('waypoint_lookahead_m', 'waypoint_reached_m', 'minimum_waypoint_distance_m'):
        planner[name] = p[name]
    planner['replan_interval_updates'] = int(round(p['planning_period_s'] * p['nominal_scan_rate_hz']))
    cfg = replace(cfg, **direct, map=map_cfg,
        frontier=replace(cfg.frontier, **configured_values(cfg.frontier, p, 'frontier_')),
        planner=replace(cfg.planner, **planner), traversability=replace(cfg.traversability,
            robot_radius_m=p['robot_radius_m'], safety_margin_m=p['safety_margin_m']))
    options = configured_values(ContinuousConfig(), p, 'continuous_')
    return (ContinuousExplorer(TurnReturnExplorer(cfg), ContinuousConfig(**options), clock=clock),
            IntentEngine(IntentConfig(**configured_values(IntentConfig(), out))))


def make_fixture(name):
    """Register only physical oracle geometry, never a planner map or goal."""
    if name == 'branches':
        return PhysicalCave('short_side')
    if name == 'curve':
        angles = np.linspace(-math.pi / 2., 0., 17)
        points = [(0., 0.), (1., 0.)]
        points += [(1. + .8 * math.cos(a), .8 + .8 * math.sin(a))
                   for a in angles[1:]]
        points += [(1.8, 3.)]
    else:
        points = [(0., 0.), (4., 0.)]
    nodes = {'home': points[0]}
    nodes.update({'p' + str(i): point for i, point in enumerate(points[1:], 1)})
    ids = list(nodes)
    fixture_name = 'forward_recovery_' + name
    SCENARIOS[fixture_name] = dict(nodes=nodes,
        edges=list(zip(ids, ids[1:])), terminals=[ids[-1]])
    return PhysicalCave(fixture_name, width=.9)


def add_physical_wall(cave, x=.9):
    """Change the ray-casting fixture; the planner must learn from new rays."""
    old = cave.snapshot
    rows, cols = np.indices(old.shape)
    xx = old.origin_xy[0] + (cols + .5) * old.resolution_m
    yy = old.origin_xy[1] + (rows + .5) * old.resolution_m
    cells = old.classification.copy()
    cells[(xx >= x) & (xx < x + .1)] = OCCUPIED
    cave.snapshot = GridMapSnapshot(np.where(cells == FREE, .1, .9),
        np.ones(old.shape, dtype=bool), cells, old.resolution_m, old.origin_xy)
    cave.obstacle_centers = np.column_stack((xx[cells == OCCUPIED], yy[cells == OCCUPIED]))


def source_hashes():
    paths = ('src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py',
             'src/navi_intent_ros/navi_intent_core/exploration/forward_escape.py',
             '../profiles/continuous_explore.yaml',
             'src/navi_intent_ros/navi_intent_ros/intent_core.py')
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def feed_intent(engine, explorer, decision, pose, elapsed, stamp):
    meta = explorer.mission_metadata(include_ledger=False)
    engine.ingest(dict(state=decision.state.value, reason=decision.reason,
        should_stop=decision.should_stop, scan_stamp_s=stamp,
        global_plan_stamp_s=meta.get('global_plan_stamp_s', stamp),
        route_revalidated=meta.get('route_revalidated', False),
        revalidation_stamp_s=meta.get('revalidation_stamp_s'),
        revalidation_pose_stamp_s=stamp, global_frame='odom', base_frame='base_link',
        decision_pose_xy_yaw=[pose.x, pose.y, pose.yaw],
        waypoint_xy=decision.waypoint_xy, motion_mode=decision.motion_mode,
        target_yaw_rad=decision.target_yaw_rad,
        target_yaw_tolerance_rad=decision.target_yaw_tolerance_rad,
        turn_direction=decision.turn_direction), elapsed)
    return engine.sample(stamp, elapsed, Pose(pose.x, pose.y, pose.yaw, stamp)), meta


def run_case(name, wall_limit=180.):
    cave, clock = make_fixture(name), [0.]
    scanner = Scanner(cave)
    explorer, engine = make_explorer(lambda: clock[0])
    initial = explorer.grid.snapshot()
    initial_observed = int(np.count_nonzero(initial.observed))
    hashes = source_hashes()
    duration = dict(entry=60., curve=450., wall=150., stalled=100., branches=1200.)[name]
    dt = .1
    x, y, yaw = 0., 0., 0.
    trace = [[x, y, yaw]]
    reasons, modes, phases, intents = Counter(), Counter(), Counter(), Counter()
    events, updates_s = [], []
    first_translation = first_entry_complete = None
    min_reserve = cave.grid_reserve((x, y))
    previous = None
    stop_reason = 'simulation_time_limit'
    wall_inserted = False
    startup_rear_unknown = None
    all_rear_beams_unknown = True
    first_scan_finite_front = 0
    recovery_targets = set()
    all_turn_targets = []
    nonroute_turn_targets = []
    clearance_alignments = invalid_clearance_alignments = 0
    stationary_wait_frames = 0
    planner_recovery_turn_frames = 0
    max_active_unvisited = 0
    max_visited = 0
    first_return_after_visit = None
    wall0 = last_report = time.monotonic()
    for step in range(int(duration / dt)):
        elapsed = step * dt
        clock[0] = elapsed
        if time.monotonic() - wall0 > wall_limit:
            stop_reason = 'wall_time_limit'
            break
        if name == 'wall' and elapsed >= 2. and not wall_inserted:
            add_physical_wall(cave)
            scanner = Scanner(cave)
            wall_inserted = True
        pose = Pose2D(x, y, yaw)
        stamp = 100. + elapsed
        scan = scanner.scan(pose, stamp, rear_occluded=True)
        rear = np.abs(scan.angles_rad) > math.pi / 2.
        all_rear_beams_unknown &= bool(np.all(np.isnan(scan.ranges_m[rear])))
        if step == 0:
            first_scan_finite_front = int(np.count_nonzero(np.isfinite(scan.ranges_m[~rear])))
        began = time.perf_counter()
        decision = explorer.update(pose, scan)
        updates_s.append(time.perf_counter() - began)
        advice, meta = feed_intent(engine, explorer, decision, pose, elapsed, stamp)
        if step == 2:
            observed = explorer.grid.snapshot()
            rear_cell = observed.world_to_cell((-.35, 0.))
            startup_rear_unknown = bool(observed.classification[rear_cell] == UNKNOWN)
        reasons[decision.reason] += 1
        modes[decision.motion_mode] += 1
        phases[str(meta.get('recovery_phase'))] += 1
        intents[advice['reason']] += 1
        max_active_unvisited = max(max_active_unvisited,
                                  meta.get('pending_count', 0) + meta.get('deferred_count', 0))
        max_visited = max(max_visited, meta.get('visited_count', 0))
        if (first_return_after_visit is None and max_visited and
                ('return' in decision.reason or meta.get('continuous_returning_home'))):
            first_return_after_visit = elapsed
        target = meta.get('recovery_target_xy')
        if target is not None:
            recovery_targets.add(tuple(round(float(v), 4) for v in target))
        if decision.target_yaw_rad is not None:
            all_turn_targets.append(float(decision.target_yaw_rad))
            if decision.reason == 'continuous_forward_clearance_align':
                clearance_alignments += 1
                target = meta.get('recovery_target_xy')
                if target is None:
                    invalid_clearance_alignments += 1
                else:
                    observed = explorer.grid.snapshot()
                    target_cell = observed.world_to_cell(target)
                    expected = math.atan2(target[1] - pose.y, target[0] - pose.x)
                    error = math.atan2(math.sin(decision.target_yaw_rad - expected),
                                       math.cos(decision.target_yaw_rad - expected))
                    if (target_cell is None or observed.classification[target_cell] != FREE
                            or abs(error) > 1.e-8):
                        invalid_clearance_alignments += 1
            else:
                nonroute_turn_targets.append(float(decision.target_yaw_rad))
        if (decision.motion_mode == 'turn_in_place' and
                ('recover' in decision.reason or 'scan' in decision.reason or 'sweep' in decision.reason)):
            planner_recovery_turn_frames += 1
        v, w = advice['vx_mps'], advice['wz_rps']
        if name == 'stalled' and elapsed > 20. and abs(v) + abs(w) < 1.e-9:
            stationary_wait_frames += 1
        if first_translation is None and abs(v) > .001:
            first_translation = elapsed
        if first_entry_complete is None and not meta.get('entry_commitment_active', True):
            first_entry_complete = elapsed
        signature = (decision.reason, decision.motion_mode, meta.get('recovery_phase'),
                     meta.get('selected_branch_id'))
        if signature != previous:
            events.append(dict(t=round(elapsed, 3), pose=[x, y, yaw], reason=decision.reason,
                mode=decision.motion_mode, phase=meta.get('recovery_phase'),
                waypoint_xy=decision.waypoint_xy, target_yaw_rad=decision.target_yaw_rad,
                selected_branch_id=meta.get('selected_branch_id'), vx=v, wz=w))
            previous = signature
        if decision.should_stop and decision.state.value == 'complete':
            stop_reason = 'planner_complete'
            break
        if name != 'stalled':
            if abs(w) > 1.e-12:
                x += v / w * (math.sin(yaw + w * dt) - math.sin(yaw))
                y += v / w * (-math.cos(yaw + w * dt) + math.cos(yaw))
            else:
                x += v * dt * math.cos(yaw)
                y += v * dt * math.sin(yaw)
            yaw = math.atan2(math.sin(yaw + w * dt), math.cos(yaw + w * dt))
        trace.append([x, y, yaw])
        min_reserve = min(min_reserve, cave.grid_reserve((x, y)))
        if min_reserve < 0.:
            stop_reason = 'physical_occupied_square_footprint_overlap'
            break
        if name == 'entry' and x >= 1.:
            stop_reason = 'entry_and_one_metre_progress'
            break
        if name == 'curve' and y >= 1.5:
            stop_reason = 'curved_corridor_progress'
            break
        if time.monotonic() - last_report > 20.:
            print(json.dumps(dict(case=name, sim_s=elapsed, wall_s=time.monotonic() - wall0,
                pose=[x, y, yaw], reason=decision.reason)), flush=True)
            last_report = time.monotonic()
    coverage = cave.coverage(trace)
    home_error = math.hypot(x, y)
    hashes_end = source_hashes()
    checks = dict(empty_initial_map=initial_observed == 0,
        rear_beams_remained_unobserved=all_rear_beams_unknown,
        rear_cell_unknown_after_startup=startup_rear_unknown is True,
        exactly_once_scan_fusion=explorer.grid.scan_count == len(updates_s),
        source_unchanged_during_run=hashes == hashes_end,
        no_fixed_recovery_scan=planner_recovery_turn_frames == 0 and
            not any('sweep' in reason or 'scan_sweep' in reason for reason in reasons),
        no_unrequested_back_up=modes.get('back_up', 0) == 0,
        clearance_alignment_follows_observed_route=invalid_clearance_alignments == 0,
        physical_wall_clearance_preserved=min_reserve >= 0.,
        finished_within_wall_limit=stop_reason != 'wall_time_limit')
    if name == 'entry':
        checks.update(advanced_at_least_one_metre=x >= 1.,
            measured_entry_completed=first_entry_complete is not None,
            stayed_in_straight_corridor=abs(y) < .15,
            no_entry_turn_toward_blind_rear=max(abs(point[2]) for point in trace) < .5)
    elif name == 'curve':
        checks.update(progressed_beyond_curve=y >= 1.5,
            direction_followed_observed_bend=yaw > 1.,
            no_turn_toward_opposite_bend=min(point[2] for point in trace) > -.5,
            no_planner_yaw_sweep_target=not nonroute_turn_targets)
    elif name == 'wall':
        checks.update(wall_added_only_to_ray_fixture=wall_inserted,
            trajectory_did_not_cross_wall=max(point[0] for point in trace) < .9,
            approached_wall_region=max(point[0] for point in trace) > .25)
    elif name == 'stalled':
        checks.update(no_fictitious_odometry_progress=max(math.hypot(p[0], p[1]) for p in trace) == 0.,
            recovery_has_wait_frames=stationary_wait_frames > 0,
            no_planner_rotation_targets=not all_turn_targets)
    elif name == 'branches':
        checks.update(all_physical_edges_covered=coverage['all_edges_covered'],
            all_terminals_physically_visited=coverage['all_terminals_visited'],
            returned_home=home_error <= .3,
            planner_completed=stop_reason == 'planner_complete',
            ledger_recorded_unvisited_branch=max_active_unvisited > 0,
            ledger_recorded_actual_visit=max_visited > 0,
            return_after_branch_visit=first_return_after_visit is not None)
    return dict(case=name, success=all(checks.values()), checks=checks,
        scope='empty-map synthetic forward rays, real mapper/planner/intent, ideal planar motion',
        profile_path='../profiles/continuous_explore.yaml',
        settings=dict(scan_hz=1. / dt, intent_hz=1. / dt, scan_angular_resolution_deg=2.,
            scan_max_range_m=scanner.max_range, rear_unobserved_deg=180.,
            maximum_output_speed_mps=engine.config.max_speed_mps,
            maximum_output_yaw_rate_rps=engine.config.max_yaw_rate_rps,
            oracle_footprint_radius_m=.28, collision_reserve_tolerance_m=0.),
        explorer_config=asdict(explorer.config), continuous_config=asdict(explorer.continuous_config),
        intent_config=asdict(engine.config),
        physical_map_fed_to_planner=False, initial_observed_cells=initial_observed,
        first_scan_finite_forward_beams=first_scan_finite_front,
        stop_reason=stop_reason, simulated_s=elapsed, wall_s=time.monotonic() - wall0,
        first_translation_s=first_translation, first_entry_complete_s=first_entry_complete,
        final_pose=[x, y, yaw], maximum_x_m=max(point[0] for point in trace), home_error_m=home_error,
        yaw_range_rad=[min(point[2] for point in trace), max(point[2] for point in trace)],
        minimum_occupied_square_footprint_reserve_m=min_reserve,
        scanned_frames=explorer.grid.scan_count, reason_counts=dict(reasons),
        mode_counts=dict(modes), recovery_phase_counts=dict(phases), intent_counts=dict(intents),
        unique_recovery_targets=sorted(recovery_targets),
        clearance_route_alignment_frames=clearance_alignments,
        invalid_clearance_route_alignment_frames=invalid_clearance_alignments,
        stationary_wait_frames_after_20s=stationary_wait_frames,
        independent_coverage=coverage, first_return_after_branch_visit_s=first_return_after_visit,
        maximum_pending_or_deferred_branches=max_active_unvisited, maximum_visited_branches=max_visited,
        update_wall_seconds=dict(samples=len(updates_s), p50=float(np.percentile(updates_s, 50)),
            p95=float(np.percentile(updates_s, 95)), maximum=float(max(updates_s))),
        source_sha256_start=hashes, source_sha256_end=hashes_end,
        mission=explorer.mission_metadata(), events=events, trace=trace[::5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', nargs='+', choices=('entry', 'curve', 'wall', 'stalled', 'branches'),
                        default=['entry', 'curve', 'wall', 'stalled', 'branches'])
    parser.add_argument('--wall-limit', type=float, default=180.)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports = []
    for name in args.cases:
        report = run_case(name, args.wall_limit)
        reports.append(report)
        print(json.dumps({key: report[key] for key in
            ('case', 'success', 'checks', 'stop_reason', 'simulated_s', 'final_pose')}, indent=2), flush=True)
    result = dict(probe_version='forward-recovery-forward-scan-v1',
        limitations=['No ROS, BPX SDK, hardware, FAST-LIO, point clouds, odometry error or body dynamics.',
            'Rear beams are modeled as unobserved NaN; structure reflection filtering is not simulated.',
            'Collision margin uses an ideal 0.28 m disk against the synthetic occupied grid squares.',
            'Physical coverage is a finite fixture oracle, never a claim about unobserved real branches.'],
        same_sources_for_all_scenarios=all(report['source_sha256_start'] == reports[0]['source_sha256_start']
            and report['source_sha256_end'] == reports[0]['source_sha256_start'] for report in reports),
        success=all(report['success'] for report in reports), scenarios=reports)
    result['success'] &= result['same_sources_for_all_scenarios']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                           encoding='utf-8')
    raise SystemExit(0 if result['success'] else 1)


if __name__ == '__main__':
    main()
