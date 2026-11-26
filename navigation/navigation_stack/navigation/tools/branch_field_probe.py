#!/usr/bin/env python3
"""Independent final-map geometry and ideal forward-scan branch validation.

The recorded NPZ is the LAST map, not the earlier branch reversal frame.
Synthetic physical maps are visible only to the scanner and trajectory oracle.
No ROS, device, or robot interface is used.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import asdict
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration import GridMapSnapshot, FREE, UNKNOWN, OCCUPIED, Pose2D
from navi_intent_core.exploration.traversability import inflate_occupied, TraversabilityConfig
from all_branches_probe import PhysicalCave, Scanner, SCENARIOS
from forward_recovery_probe import make_explorer, feed_intent

FIXTURE = ROOT / 'tests/fixtures/navi_branch_20261103_final.npz'


def source_hashes():
    paths = ('src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py',
        'src/navi_intent_ros/navi_intent_core/exploration/occupancy.py',
        'src/navi_intent_ros/navi_intent_core/exploration/observed_snapshot.py',
        'src/navi_intent_ros/navi_intent_core/exploration/traversability.py',
        'src/navi_intent_ros/navi_intent_core/exploration/frontier.py',
        'src/navi_intent_ros/navi_intent_core/exploration/planning.py',
        'src/navi_intent_ros/navi_intent_core/exploration/forward_escape.py',
        'src/navi_intent_ros/navi_intent_ros/intent_core.py',
        '../profiles/continuous_explore.yaml', 'tools/branch_field_probe.py',
        'tools/all_branches_probe.py', 'tools/forward_recovery_probe.py')
    return {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def recorded_snapshot(path=FIXTURE):
    with np.load(path, allow_pickle=False) as archive:
        odds, observed = archive['log_odds'], archive['observed']
        probability = 1. / (1. + np.exp(-odds))
        cells = np.full(odds.shape, UNKNOWN, dtype=np.int8)
        cells[observed] = 2
        cells[observed & (probability <= .35)] = FREE
        cells[observed & (probability >= .65)] = OCCUPIED
        value = GridMapSnapshot(probability, observed, cells,
            float(archive['resolution_m']), tuple(archive['origin_xy']))
        return value, json.loads(str(archive['metadata_json']))


def neighbors(mask, cell):
    """Independent eight-neighbor grid oracle, refusing diagonal corner cuts."""
    row, col = cell
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            rr, cc = row+dr, col+dc
            if not (dr or dc) or rr < 0 or cc < 0 or rr >= mask.shape[0] or cc >= mask.shape[1]:
                continue
            if mask[rr, cc] and (not dr or not dc or (mask[row, cc] and mask[rr, col])):
                yield rr, cc


def connected(mask, start):
    visited = np.zeros(mask.shape, dtype=bool)
    if start is None or not mask[start]:
        return visited
    visited[start] = True
    todo = deque([start])
    while todo:
        for cell in neighbors(mask, todo.popleft()):
            if not visited[cell]:
                visited[cell] = True
                todo.append(cell)
    return visited


def square_clearance(snapshot):
    """Exact center-to-occupied-square distance, independent of dilation code."""
    free = np.argwhere(snapshot.classification == FREE)
    occupied = np.argwhere(snapshot.classification == OCCUPIED)
    result = np.zeros(snapshot.shape, dtype=float)
    for offset in range(0, len(free), 128):
        cells = free[offset:offset+128]
        gap = np.maximum(np.abs(cells[:, None, :] - occupied[None, :, :])
                         * snapshot.resolution_m - snapshot.resolution_m/2., 0.)
        result[cells[:, 0], cells[:, 1]] = np.linalg.norm(gap, axis=2).min(axis=1)
    return result


def widest_grid_path(snapshot, clearance, start, goal):
    """Maximum nodal bottleneck; segment interiors can only reduce this bound."""
    free = snapshot.classification == FREE
    scores = np.zeros(snapshot.shape)
    scores[start] = clearance[start]
    queue = [(-float(clearance[start]), start)]
    while queue:
        negative, cell = heapq.heappop(queue)
        score = -negative
        if score < scores[cell]:
            continue
        if cell == goal:
            return score
        for nxt in neighbors(free, cell):
            value = min(score, clearance[nxt])
            if value > scores[nxt]:
                scores[nxt] = value
                heapq.heappush(queue, (-float(value), nxt))
    return 0.


def field_report():
    snapshot, metadata = recorded_snapshot()
    mission = metadata['mission']
    pose = mission['last_pose_xy_yaw']
    start = snapshot.world_to_cell(pose[:2])
    observed = np.argwhere(snapshot.observed)
    low, high = observed.min(axis=0), observed.max(axis=0)+1
    size = high-low
    free = snapshot.classification == FREE
    inflated = inflate_occupied(snapshot, TraversabilityConfig(.25, .01))
    traversable = free & ~inflated
    reachable = connected(traversable, start)
    raw_reachable = connected(free, start)
    clearance = square_clearance(snapshot)
    physical_reachable = connected(free & (clearance >= .25-1.e-10), start)
    tasks = {item['id']: item for item in mission['branch_ledger']}
    targets = {}
    for name in ('route_14', 'route_20', 'route_28', 'route_33', 'route_41',
                 'route_44', 'route_50', 'route_57', 'route_58', 'route_59'):
        task = tasks[name]
        point = task['target_xy']
        cell = snapshot.world_to_cell(point)
        targets[name] = dict(target_xy=point, recorded_status=task['status'],
            classification=int(snapshot.classification[cell]),
            observed=bool(snapshot.observed[cell]), inflated=bool(inflated[cell]),
            reachable=bool(reachable[cell]), raw_free_reachable=bool(raw_reachable[cell]),
            exact_physical_disk_reachable=bool(physical_reachable[cell]),
            nearest_occupied_square_distance_m=float(clearance[cell]),
            physical_disk_reserve_m=float(clearance[cell]-.25),
            traversable_component_cells=int(connected(traversable, cell).sum()))
    deepest = snapshot.world_to_cell(tasks['route_41']['target_xy'])
    turn_pose = (3.12905107, -.23616494, -1.46461750)
    turn_start = snapshot.world_to_cell(turn_pose[:2])
    turn_component = connected(traversable, turn_start)
    approach = tasks['route_58']['target_xy']
    approach_cell = snapshot.world_to_cell(approach)
    approach_forward = ((approach[0]-turn_pose[0])*math.cos(turn_pose[2])
                        + (approach[1]-turn_pose[1])*math.sin(turn_pose[2]))
    return dict(scope='recorded FINAL map geometry; not a replay of the earlier reversal',
        limitations=['No earlier occupancy snapshot exists here; this cannot identify the obstacle at the reversal frame.',
            'An unsafe mapped passage does not establish whether the physical scene is narrow or the map is erroneous.',
            'A raw FREE cell path is not a collision-free path for a 0.25 m body.',
            'Widest-path value bounds grid-node clearance; it is not a continuous-geometry certificate.'],
        fixture='tests/fixtures/navi_branch_20261103_final.npz',
        fixture_sha256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        scan_stamp_s=metadata['scan_stamp_s'], final_pose_xy_yaw=pose,
        control_active=mission['control_active'], is_turnaround_frame=False,
        allocated_cells=int(snapshot.observed.size), observed_cells=int(observed.shape[0]),
        observed_bbox=dict(row_start=int(low[0]), row_stop=int(high[0]),
            col_start=int(low[1]), col_stop=int(high[1]), cells=int(np.prod(size)),
            world_edges_xy=[snapshot.origin_xy[0]+low[1]*snapshot.resolution_m,
                snapshot.origin_xy[1]+low[0]*snapshot.resolution_m,
                snapshot.origin_xy[0]+high[1]*snapshot.resolution_m,
                snapshot.origin_xy[1]+high[0]*snapshot.resolution_m]),
        classification_counts={str(value): int(np.sum(snapshot.classification == value))
            for value in (UNKNOWN, FREE, OCCUPIED, 2)},
        physical_radius_m=.25, safety_margin_m=.01, resolution_m=snapshot.resolution_m,
        grid_inflation_radius_m=.26+snapshot.resolution_m/math.sqrt(2.),
        traversable_cells=int(traversable.sum()), reachable_cells=int(reachable.sum()),
        raw_free_reachable_cells=int(raw_reachable.sum()), final_pose_traversable=bool(traversable[start]),
        historical_turn_pose_evaluated_only_on_final_map=dict(
            pose_xy_yaw=turn_pose, historical_decision_id=754,
            historical_elapsed_s=85.918586, map_is_historical_turn_frame=False,
            start_traversable=bool(traversable[turn_start]),
            observed_approach_target_xy=approach,
            observed_approach_reachable=bool(turn_component[approach_cell]),
            approach_forward_projection_m=approach_forward,
            route33_reachable=bool(turn_component[snapshot.world_to_cell(tasks['route_33']['target_xy'])]),
            route41_reachable=bool(turn_component[deepest])),
        deepest_route_maximum_nodal_clearance_m=widest_grid_path(snapshot, clearance, start, deepest),
        targets=targets, source_sha256=source_hashes())


def closed_loop(name, wall_limit=240., simulated_limit=1800.):
    cave = PhysicalCave(name)
    scanner = Scanner(cave)
    clock = [0.]
    explorer, engine = make_explorer(lambda: clock[0])
    initial_observed = int(explorer.grid.snapshot().observed.sum())
    hashes = source_hashes()
    pose, dt, trace = Pose2D(0., 0., 0.), .1, [[0., 0., 0.]]
    reasons, modes, events = Counter(), Counter(), []
    minimum = cave.grid_reserve((0., 0.), .26)
    first_home_return, early_completion, last_signature = None, False, None
    stop = 'simulated_time_limit'
    rear_unknown = True
    invalid_frames = 0
    wall_start = last_print = time.monotonic()
    for index in range(int(simulated_limit/dt)):
        elapsed = index*dt
        clock[0] = elapsed
        if time.monotonic()-wall_start > wall_limit:
            stop = 'wall_time_limit'
            break
        scan = scanner.scan(pose, 100.+elapsed, rear_occluded=True)
        rear_unknown &= bool(np.all(np.isnan(scan.ranges_m[np.abs(scan.angles_rad)>math.pi/2.])))
        result = explorer.update(pose, scan)
        advice, metadata = feed_intent(engine, explorer, result, pose, elapsed, 100.+elapsed)
        # Model the output gate feeding a paused/valid controller state back to
        # the planner. Observation confirmation must progress while stopped;
        # a stopped controller must not accrue fictitious motion-stall debt.
        explorer.set_control_active(bool(advice['valid']))
        invalid_frames += not advice['valid']
        reasons[result.reason] += 1
        modes[result.motion_mode] += 1
        signature = (result.reason, metadata.get('selected_branch_id'))
        if signature != last_signature:
            events.append(dict(t=elapsed, reason=result.reason, selected_id=signature[1],
                pose=[pose.x, pose.y, pose.yaw], waypoint=result.waypoint_xy,
                branch_switch=metadata.get('branch_switch')))
            last_signature = signature
        if first_home_return is None and metadata.get('continuous_returning_home'):
            first_home_return = dict(t=elapsed, physical_coverage=cave.coverage(trace))
        if result.should_stop and result.state.value == 'complete':
            stop = 'planner_complete'
            coverage = cave.coverage(trace)
            early_completion = not (coverage['all_edges_covered'] and coverage['all_terminals_visited'])
            break
        v, w = advice['vx_mps'], advice['wz_rps']
        x, y, yaw = pose.x, pose.y, pose.yaw
        if abs(w) > 1.e-12:
            x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
            y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
        else:
            x += v*dt*math.cos(yaw)
            y += v*dt*math.sin(yaw)
        yaw = math.atan2(math.sin(yaw+w*dt), math.cos(yaw+w*dt))
        pose = Pose2D(x, y, yaw)
        trace.append([x, y, yaw])
        minimum = min(minimum, cave.grid_reserve((x, y), .26))
        if minimum < 0.:
            stop = 'physical_disk_and_margin_violation'
            break
        if time.monotonic()-last_print > 20.:
            print(json.dumps(dict(case=name, simulated_s=elapsed, reason=result.reason,
                pose=trace[-1], wall_s=time.monotonic()-wall_start)), flush=True)
            last_print = time.monotonic()
    coverage = cave.coverage(trace)
    checks = dict(empty_initial_map=initial_observed == 0, rear_beams_unobserved=rear_unknown,
        real_disk_and_margin_preserved=minimum >= 0., no_unrequested_reverse=modes['back_up'] == 0,
        all_physical_edges_covered=coverage['all_edges_covered'],
        all_physical_terminals_visited=coverage['all_terminals_visited'],
        planner_completed=stop == 'planner_complete', no_false_completion=not early_completion,
        returned_home=math.hypot(pose.x, pose.y) <= .3,
        source_unchanged=hashes == source_hashes())
    return dict(case=name, success=all(checks.values()), checks=checks,
        scope='empty mapper, synthetic forward 180-degree scans, real planner/intent, ideal motion',
        physical_map_fed_to_planner=False, physical_radius_m=.25, margin_m=.01,
        output_speed_mps=engine.config.max_speed_mps, output_yaw_rate_rps=engine.config.max_yaw_rate_rps,
        control_active_follows_intent_valid=True, invalid_intent_frames=invalid_frames,
        explorer_config=asdict(explorer.config), continuous_config=asdict(explorer.continuous_config),
        intent_config=asdict(engine.config), stop_reason=stop, simulated_s=elapsed,
        wall_s=time.monotonic()-wall_start, final_pose=trace[-1], independent_coverage=coverage,
        minimum_square_disk_margin_reserve_m=minimum, first_home_return=first_home_return,
        reason_counts=dict(reasons), mode_counts=dict(modes), events=events, trace=trace[::10],
        mission=explorer.mission_metadata(), source_sha256_start=hashes, source_sha256_end=source_hashes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='*', choices=tuple(SCENARIOS), default=[])
    parser.add_argument('--wall-limit', type=float, default=240.)
    parser.add_argument('--simulated-limit', type=float, default=1800.)
    args = parser.parse_args()
    if args.cases:
        reports = [closed_loop(name, args.wall_limit, args.simulated_limit) for name in args.cases]
        report = dict(success=all(item['success'] for item in reports), scenarios=reports,
            limitations=['Ideal offline planar motion, no ROS, BPX hardware, FAST-LIO, estimator error or dynamics.',
                'Finite fixture coverage does not certify all real or unseen branches.'])
    else:
        report = field_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(dict(output=str(args.output), success=report.get('success')), ensure_ascii=False))
    return 0 if report.get('success', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
