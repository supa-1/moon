#!/usr/bin/env python3
"""Independent unknown-cave coverage oracle; offline, no ROS or robot calls.

The physical graph is used only to cast rays and score the ACTUAL simulated
trajectory. The planner receives an initially empty map, poses and scans. This
does not certify hardware, SLAM, physical clearances, dynamics or hidden caves.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import fields, replace
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from navi_intent_core.exploration import (
    FrontierExplorer, ExplorerConfig, GridMapSnapshot, LaserScan2D, Pose2D,
    FREE, OCCUPIED)
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.turn_return import TurnReturnExplorer
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


SCENARIOS = {
    'short_side': {
        'nodes': {'home': (0., 0.), 'j': (1.5, 0.), 'side': (1.5, .65), 'front': (3., 0.)},
        'edges': [('home', 'j'), ('j', 'side'), ('j', 'front')],
        'terminals': ['side', 'front'],
    },
    'short_cave': {
        'nodes': {'home': (0., 0.), 'tip': (.6, 0.)},
        'edges': [('home', 'tip')], 'terminals': ['tip'],
    },
    'trident': {
        'nodes': {'home': (0., 0.), 'j': (2., 0.), 'left': (2., 2.),
                  'right': (2., -2.), 'front': (4., 0.)},
        'edges': [('home', 'j'), ('j', 'left'), ('j', 'right'), ('j', 'front')],
        'terminals': ['left', 'right', 'front'],
    },
    'nested': {
        'nodes': {'home': (0., 0.), 'j1': (2., 0.), 'j2': (4., 0.),
                  'left': (2., 2.), 'j3': (4., -2.), 'front': (6., 0.),
                  'deep_left': (6., -2.), 'deep_right': (4., -4.)},
        'edges': [('home', 'j1'), ('j1', 'left'), ('j1', 'j2'), ('j2', 'front'),
                  ('j2', 'j3'), ('j3', 'deep_left'), ('j3', 'deep_right')],
        'terminals': ['left', 'front', 'deep_left', 'deep_right'],
    },
    'loop_with_spur': {
        'nodes': {'home': (0., 0.), 'a': (2., 0.), 'b': (4., 0.),
                  'c': (4., 2.), 'd': (2., 2.), 'spur': (6., 2.)},
        'edges': [('home', 'a'), ('a', 'b'), ('b', 'c'), ('c', 'd'),
                  ('d', 'a'), ('c', 'spur')],
        'terminals': ['spur'],
    },
}


class PhysicalCave:
    """Closed unit-width tube graph, with entrance apron behind P0."""

    def __init__(self, name, width=1., resolution=.05):
        self.name, self.width = name, width
        fixture = SCENARIOS[name]
        self.nodes = fixture['nodes']
        self.edges = fixture['edges']
        self.terminals = fixture['terminals']
        segments = [(self.nodes[a], self.nodes[b]) for a, b in self.edges]
        segments.append(((-.8, 0.), self.nodes['home']))
        self.a = np.asarray([a for a, _ in segments])
        self.b = np.asarray([b for _, b in segments])
        self.ab = self.b - self.a
        self.denominator = np.sum(self.ab**2, axis=1)
        lower = np.minimum(self.a.min(axis=0), self.b.min(axis=0)) - 1.
        upper = np.maximum(self.a.max(axis=0), self.b.max(axis=0)) + 1.
        shape = tuple(np.ceil((upper-lower)[::-1]/resolution).astype(int))
        rows, cols = np.indices(shape)
        points = np.column_stack((lower[0]+(cols.ravel()+.5)*resolution,
                                  lower[1]+(rows.ravel()+.5)*resolution))
        distance = self.distance_to_segments(points)
        cells = np.where(distance.reshape(shape) <= width/2., FREE, OCCUPIED).astype(np.int8)
        self.snapshot = GridMapSnapshot(np.where(cells == FREE, .1, .9),
            np.ones(shape, dtype=bool), cells, resolution, tuple(lower))
        self.obstacle_centers = points[cells.ravel() == OCCUPIED]
        self.edge_samples = {}
        for a, b in self.edges:
            start, end = np.asarray(self.nodes[a]), np.asarray(self.nodes[b])
            n = max(3, int(math.ceil(np.linalg.norm(end-start)/.2))+1)
            self.edge_samples[a+'--'+b] = np.linspace(start, end, n)

    def distance_to_segments(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        delta = points[:, None, :]-self.a[None, :, :]
        fraction = np.clip(np.sum(delta*self.ab, axis=2)/self.denominator, 0., 1.)
        return np.linalg.norm(delta-fraction[:, :, None]*self.ab, axis=2).min(axis=1)

    def coverage(self, trajectory, radius=.40):
        trace = np.asarray(trajectory, dtype=float)[:, :2]
        def min_distances(points):
            result = np.full(len(points), np.inf)
            for start in range(0, len(trace), 256):
                distances = np.linalg.norm(points[:, None, :]-trace[None, start:start+256, :], axis=2)
                result = np.minimum(result, distances.min(axis=1))
            return result
        edges = {}
        for name, points in self.edge_samples.items():
            minimum = min_distances(points)
            edges[name] = dict(covered_samples=int(np.sum(minimum <= radius)),
                samples=len(points), complete=bool(np.all(minimum <= radius)),
                largest_uncovered_distance_m=float(minimum.max()))
        ends = {name: float(min_distances(np.asarray([self.nodes[name]]))[0])
                for name in self.terminals}
        terminal_radius = min(radius, .25) if self.name == 'short_cave' else radius
        return dict(radius_m=radius, terminal_radius_m=terminal_radius,
            edges=edges, terminal_min_distance_m=ends,
            all_edges_covered=all(edge['complete'] for edge in edges.values()),
            all_terminals_visited=all(distance <= terminal_radius for distance in ends.values()))

    def grid_reserve(self, point, radius=.28):
        # Distance to occupied squares (not to one nearest centerline): unions
        # of intersecting corridor tubes have extra space at their junction.
        gaps = np.maximum(np.abs(self.obstacle_centers-np.asarray(point))
                          -self.snapshot.resolution_m/2., 0.)
        return float(np.linalg.norm(gaps, axis=1).min())-radius


class Scanner:
    def __init__(self, cave, max_range=4.):
        self.snapshot = cave.snapshot
        self.angles = np.deg2rad(np.arange(-180., 180., 2.))
        self.distances = np.arange(.05, max_range+.001, .025)
        self.body_x = np.cos(self.angles)[:, None]*self.distances
        self.body_y = np.sin(self.angles)[:, None]*self.distances
        self.max_range = max_range

    def scan(self, pose, stamp, stage='normal', rear_occluded=False):
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x = pose.x+c*self.body_x-s*self.body_y
        y = pose.y+s*self.body_x+c*self.body_y
        cols = np.floor((x-self.snapshot.origin_xy[0])/self.snapshot.resolution_m).astype(int)
        rows = np.floor((y-self.snapshot.origin_xy[1])/self.snapshot.resolution_m).astype(int)
        inside = (rows >= 0) & (cols >= 0) & (rows < self.snapshot.shape[0]) & (cols < self.snapshot.shape[1])
        hits = np.ones(rows.shape, dtype=bool)
        hits[inside] = self.snapshot.classification[rows[inside], cols[inside]] == OCCUPIED
        found = np.any(hits, axis=1)
        ranges = np.full(len(self.angles), np.inf)
        ranges[found] = self.distances[np.argmax(hits[found], axis=1)]
        if rear_occluded:
            ranges[np.abs(self.angles) > math.pi/2.] = np.nan
        if stage == 'missing':
            ranges[:] = np.nan
        elif stage == 'sparse':
            selected = np.abs(self.angles) <= math.radians(2.)
            ranges[~selected] = np.nan
        elif stage == 'self_occluded':
            ranges[np.abs(self.angles) > math.pi/2.] = np.nan
            ranges[np.abs(self.angles) < math.radians(20.)] = .15
        return LaserScan2D(ranges, self.angles, self.max_range, stamp)


def read_profile():
    result, section = {}, None
    for raw in (ROOT/'src/navi_intent_ros/config/continuous_explore.yaml').read_text('utf-8').splitlines():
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


def make_explorer(clock, resolution=.05):
    data = read_profile()
    p, out = data['navi_intent_planner'], data['navi_intent_output']
    cfg = ExplorerConfig()
    direct = {f.name: p[f.name] for f in fields(cfg) if f.name in p}
    direct['planning_window_size_m'] = None
    direct['return_replan_period_s'] = p['planning_period_s']
    map_cfg = replace(cfg.map, resolution_m=resolution, size_x_m=12., size_y_m=12.,
        miss_log_odds=p['map_miss_log_odds'])
    planner = {f.name: p['planner_'+f.name] for f in fields(cfg.planner) if 'planner_'+f.name in p}
    for name in ('waypoint_lookahead_m', 'waypoint_reached_m', 'minimum_waypoint_distance_m'):
        planner[name] = p[name]
    planner['replan_interval_updates'] = int(round(p['planning_period_s']*p['nominal_scan_rate_hz']))
    frontier = {f.name: p['frontier_'+f.name] for f in fields(cfg.frontier) if 'frontier_'+f.name in p}
    cfg = replace(cfg, **direct, map=map_cfg, frontier=replace(cfg.frontier, **frontier),
        planner=replace(cfg.planner, **planner), traversability=replace(cfg.traversability,
            robot_radius_m=p['robot_radius_m'], safety_margin_m=p['safety_margin_m']))
    options = {f.name: p['continuous_'+f.name] for f in fields(ContinuousConfig) if 'continuous_'+f.name in p}
    defaults = ContinuousConfig()
    for name in options:
        if type(getattr(defaults, name)) is int:
            options[name] = int(options[name])
    return (ContinuousExplorer(TurnReturnExplorer(cfg), ContinuousConfig(**options), clock=clock),
            IntentEngine(IntentConfig(**{f.name: out[f.name] for f in fields(IntentConfig) if f.name in out})))


def run(name='trident', duration=600., wall_limit=180., startup=True,
        resolution=.05, rear_occluded=False, self_occlusion=False):
    cave, clock = PhysicalCave(name), [0.]
    scanner = Scanner(cave)
    explorer, engine = make_explorer(lambda: clock[0], resolution)
    dt = .1
    x, y, yaw = 0., 0., 0.
    trace, events, reasons = [[x, y, yaw]], [], Counter()
    update_timings, stage_timings = [], {}
    stages = Counter()
    startup_requests, first_translation, previous, stop_reason = 0, None, None, 'simulation_time_limit'
    wall0, last_report = time.monotonic(), time.monotonic()
    source = ROOT/'src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    minimum_center_reserve = minimum_grid_reserve = math.inf
    for step in range(max(1, int(duration/dt))):
        elapsed = step*dt
        clock[0] = elapsed
        if time.monotonic()-wall0 > wall_limit:
            stop_reason = 'wall_time_limit'
            break
        stage = ('missing' if startup and elapsed < 2. else 'sparse' if startup and elapsed < 4.
                 else 'self_occluded' if self_occlusion and 4. <= elapsed < 6. else 'normal')
        stages[stage] += 1
        stamp = 100.+elapsed
        pose = Pose2D(x, y, yaw)
        scan = scanner.scan(pose, stamp, stage, rear_occluded)
        update_started = time.perf_counter()
        result = explorer.update(pose, scan)
        update_timings.append(time.perf_counter()-update_started)
        for key, value in explorer.last_update_timing_s.items():
            stage_timings.setdefault(key, []).append(value)
        summary = explorer.mission_metadata(include_ledger=False)
        reasons[result.reason] += 1
        engine.ingest(dict(state=result.state.value, reason=result.reason,
            should_stop=result.should_stop, scan_stamp_s=stamp,
            # This simulator supplies the exact pose at the scan timestamp.
            global_plan_stamp_s=summary.get('global_plan_stamp_s', stamp),
            route_revalidated=summary.get('route_revalidated', False),
            revalidation_stamp_s=summary.get('revalidation_stamp_s'),
            revalidation_pose_stamp_s=stamp,
            global_frame='odom', base_frame='base_link', waypoint_xy=result.waypoint_xy,
            motion_mode=result.motion_mode, target_yaw_rad=result.target_yaw_rad,
            target_yaw_tolerance_rad=result.target_yaw_tolerance_rad,
            turn_direction=result.turn_direction), elapsed)
        advice = engine.sample(stamp, elapsed, Pose(x, y, yaw, stamp))
        v, w = advice['vx_mps'], advice['wz_rps']
        if stage in ('missing', 'sparse') and abs(v)+abs(w) > 1.e-9:
            startup_requests += 1
        signature = (result.reason, explorer.mission_metadata().get('selected_branch_id'), stage)
        if signature != previous:
            events.append(dict(t=round(elapsed, 3), pose=[x, y, yaw], reason=result.reason,
                selected_branch=signature[1], stage=stage, vx=v, wz=w))
            previous = signature
        if result.should_stop and result.state.value == 'complete':
            stop_reason = 'planner_complete'
            break
        if first_translation is None and abs(v) > .001:
            first_translation = elapsed
        # Do not pretend startup commands were physically executed: this phase
        # models the stationary observation before enabling the body controller.
        if stage not in ('missing', 'sparse'):
            if abs(w) > 1.e-12:
                x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
                y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
            else:
                x += v*dt*math.cos(yaw)
                y += v*dt*math.sin(yaw)
            yaw = math.atan2(math.sin(yaw+w*dt), math.cos(yaw+w*dt))
        trace.append([x, y, yaw])
        reserve = cave.width/2.-float(cave.distance_to_segments([[x, y]])[0])-.28
        minimum_center_reserve = min(minimum_center_reserve, reserve)
        grid_reserve = cave.grid_reserve((x, y))
        minimum_grid_reserve = min(minimum_grid_reserve, grid_reserve)
        if grid_reserve < -.05:
            stop_reason = 'occupied_grid_footprint_overlap'
            break
        if time.monotonic()-last_report > 15.:
            print(json.dumps(dict(sim_s=elapsed, wall_s=time.monotonic()-wall0,
                pose=[x, y, yaw], reason=result.reason,
                ledger_size=len(explorer.mission_metadata().get('branch_ledger', [])))), flush=True)
            last_report = time.monotonic()
    coverage = cave.coverage(trace)
    home_error = math.hypot(x, y)
    return dict(probe_version='all-branches-independent-oracle-v1', scenario=name,
        scope='empty-map synthetic planar scans with ideal pose and unicycle integration',
        limitations=['No ROS, SDK, hardware, point clouds, FAST-LIO drift or dynamics tested.',
            'Coverage is independently scored against the finite synthetic fixture, not planner labels.',
            'Tube reserve is a conservative geometry flag, not a measured collision.',
            'Missing/sparse startup has stationary body, while any requested motion is counted.'],
        settings=dict(map_resolution_m=resolution, scan_hz=10., intent_hz=10.,
            rear_occluded=rear_occluded, self_occlusion=self_occlusion, startup=startup),
        source_sha256_start=source_hash, source_sha256_end=hashlib.sha256(source.read_bytes()).hexdigest(),
        stop_reason=stop_reason, simulated_s=elapsed, wall_s=time.monotonic()-wall0,
        full_core_update_s=dict(samples=len(update_timings),
            p50=float(np.percentile(update_timings, 50)),
            p95=float(np.percentile(update_timings, 95)), maximum=float(max(update_timings))),
        core_stage_s={key: dict(p50=float(np.percentile(values, 50)),
            p95=float(np.percentile(values, 95)), maximum=float(max(values)))
            for key, values in stage_timings.items()},
        startup_motion_requests=startup_requests, first_translation_s=first_translation,
        home_error_m=home_error, final_pose=[x, y, yaw],
        minimum_conservative_tube_reserve_m=minimum_center_reserve,
        minimum_occupied_square_reserve_m=minimum_grid_reserve,
        independent_coverage=coverage,
        success=(stop_reason == 'planner_complete' and coverage['all_edges_covered']
                 and coverage['all_terminals_visited'] and home_error <= .3 and startup_requests == 0),
        reason_counts=dict(reasons), stage_counts=dict(stages),
        mission=explorer.mission_metadata(), events=events, trace=trace[::5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario', choices=tuple(SCENARIOS), default='trident')
    parser.add_argument('--duration', type=float, default=600.)
    parser.add_argument('--wall-limit', type=float, default=180.)
    parser.add_argument('--resolution', type=float, default=.05)
    parser.add_argument('--no-startup', action='store_true')
    parser.add_argument('--rear-occluded', action='store_true')
    parser.add_argument('--self-occlusion', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.scenario, args.duration, args.wall_limit, not args.no_startup,
        args.resolution, args.rear_occluded, args.self_occlusion)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({key: report[key] for key in ('success', 'stop_reason', 'simulated_s',
        'startup_motion_requests', 'first_translation_s', 'home_error_m', 'independent_coverage')}, indent=2))


if __name__ == '__main__':
    main()
