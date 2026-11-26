#!/usr/bin/env python3
"""Synthetic half-view ray scans + real mapper and advisory closed loop.

This is an ideal planar software probe, not a hardware, dynamics, point-cloud
SLAM, localization-drift or physical-footprint certification test.
"""
from collections import Counter
from dataclasses import fields, replace
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/navi_intent_ros'))
from course_geometry_probe import Course
from navi_intent_core.exploration import ExplorerConfig, LaserScan2D, Pose2D
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose


def profile():
    """Read this package's scalar-only profile without requiring PyYAML."""
    result, node = {}, None
    for raw in (ROOT / 'src/navi_intent_ros/config/continuous_course.yaml').read_text(encoding='utf-8').splitlines():
        line = raw.split('#', 1)[0].rstrip()
        if line and not line.startswith(' ') and line.endswith(':'):
            node = line[:-1]
            result[node] = {}
        elif line.startswith('    ') and ':' in line:
            key, value = line.strip().split(':', 1)
            value = value.strip()
            if value in ('true', 'false'):
                value = value == 'true'
            else:
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        pass
            result[node][key] = value
    return result


def make_explorer(clock):
    data = profile()
    p = data['navi_intent_planner']
    cfg = ExplorerConfig()
    direct = {field.name: p[field.name] for field in fields(cfg) if field.name in p}
    direct['bootstrap_scans'] = 1
    direct['planning_window_size_m'] = None
    direct['return_replan_period_s'] = p['planning_period_s']
    map_cfg = replace(cfg.map, resolution_m=p['map_resolution_m'],
        size_x_m=p['map_size_x_m'], size_y_m=p['map_size_y_m'],
        center_xy=(p['map_center_x_m'], p['map_center_y_m']),
        miss_log_odds=p['map_miss_log_odds'])
    planner_values = {field.name: p['planner_'+field.name] for field in fields(cfg.planner)
                      if 'planner_'+field.name in p}
    for name in ('waypoint_lookahead_m', 'waypoint_reached_m', 'minimum_waypoint_distance_m'):
        planner_values[name] = p[name]
    planner_values['replan_interval_updates'] = int(round(p['planning_period_s']*p['nominal_scan_rate_hz']))
    cfg = replace(cfg, **direct, map=map_cfg,
        planner=replace(cfg.planner, **planner_values),
        traversability=replace(cfg.traversability, robot_radius_m=p['robot_radius_m'],
                               safety_margin_m=p['safety_margin_m']))
    course = CourseConfig(**{field.name: p['course_'+field.name] for field in fields(CourseConfig)
                            if 'course_'+field.name in p})
    options = {field.name: p['continuous_'+field.name] for field in fields(ContinuousConfig)
               if 'continuous_'+field.name in p}
    ex = ContinuousExplorer(CourseExplorer(cfg, course), ContinuousConfig(**options), clock=clock)
    output = data['navi_intent_output']
    intent = IntentEngine(IntentConfig(**{field.name: output[field.name] for field in fields(IntentConfig)
                                         if field.name in output}))
    return ex, intent


class RayScanner:
    def __init__(self, physical, full_view=False):
        self.snapshot = physical.snapshot
        self.angles = np.deg2rad(np.arange(-180., 180.))
        self.visible = np.ones(360, dtype=bool) if full_view else np.abs(self.angles) <= math.pi/2
        self.distances = np.arange(.05, 8.001, .025)
        # The sensor geometry is fixed in the body; rotate these precomputed
        # samples for each pose. The occupancy mapper never sees this fixture.
        self.body_x = np.cos(self.angles[self.visible])[:, None]*self.distances
        self.body_y = np.sin(self.angles[self.visible])[:, None]*self.distances

    def scan(self, pose, stamp):
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        x = pose.x+c*self.body_x-s*self.body_y
        y = pose.y+s*self.body_x+c*self.body_y
        col = np.floor((x-self.snapshot.origin_xy[0])/self.snapshot.resolution_m).astype(int)
        row = np.floor((y-self.snapshot.origin_xy[1])/self.snapshot.resolution_m).astype(int)
        inside = (row >= 0) & (col >= 0) & (row < self.snapshot.shape[0]) & (col < self.snapshot.shape[1])
        hit = np.zeros(row.shape, dtype=bool)
        hit[inside] = self.snapshot.classification[row[inside], col[inside]] == 1
        any_hit = np.any(hit, axis=1)
        measurements = np.full(len(self.body_x), np.inf)
        measurements[any_hit] = self.distances[np.argmax(hit[any_hit], axis=1)]
        ranges = np.full(360, np.nan)
        ranges[self.visible] = measurements
        return LaserScan2D(ranges, self.angles, 8., stamp)


def run(duration=600., wall_limit=900., full_view=False):
    physical = Course(.9, mirror_lateral=True)
    sensor = RayScanner(physical, full_view)
    clock = [0.]
    ex, engine = make_explorer(lambda: clock[0])
    x, y, yaw = 2.1, 0., math.pi/2
    dt, stamp0 = .05, 100.
    wall0, last_report = time.monotonic(), time.monotonic()
    strategies, intents, phases, events = Counter(), Counter(), Counter(), []
    source = ROOT / 'src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py'
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    minimum_reserve = math.inf
    max_home_distance = 0.
    first_motion = None
    stop_reason = 'simulation_time_limit'
    last_decision = None
    previous_signature = None
    invalid = zero = frames = 0
    timings = {name: [] for name in ('raycast', 'planner_update', 'clearance', 'intent_sample')}
    endpoint_takeover_started = None
    for step in range(int(duration/dt)):
        elapsed = step*dt
        clock[0] = elapsed
        if time.monotonic()-wall0 > wall_limit:
            stop_reason = 'wall_time_limit'
            break
        # Collection owns the body for four seconds and turns 0.4 rad in place.
        if (endpoint_takeover_started is None and last_decision is not None
                and last_decision.reason == 'turnaround_fixed_180'):
            endpoint_takeover_started = elapsed
        endpoint_takeover = (endpoint_takeover_started is not None
                             and endpoint_takeover_started <= elapsed < endpoint_takeover_started+4.)
        takeover = 12. <= elapsed < 16. or endpoint_takeover
        ex.set_control_active(not takeover)
        if step % 2 == 0:
            began = time.perf_counter()
            scan = sensor.scan(Pose2D(x, y, yaw), stamp0+elapsed)
            timings['raycast'].append(time.perf_counter()-began)
            began = time.perf_counter()
            last_decision = ex.update(Pose2D(x, y, yaw), scan)
            timings['planner_update'].append(time.perf_counter()-began)
            strategies[last_decision.reason] += 1
            phases[ex.mission_metadata().get('course_stage', '')] += 1
            signature = (last_decision.reason, ex.mission_metadata().get('course_stage'), takeover)
            if signature != previous_signature:
                events.append(dict(t=round(elapsed, 2), xy=[round(x, 4), round(y, 4)],
                                   yaw=round(yaw, 4), reason=last_decision.reason,
                                   stage=signature[1], takeover=takeover))
                previous_signature = signature
            summary = ex.mission_metadata(include_ledger=False)
            engine.ingest(dict(state=last_decision.state.value, reason=last_decision.reason,
                should_stop=last_decision.should_stop, scan_stamp_s=stamp0+elapsed,
                # Exact simulated pose is evaluated at each fused scan.
                global_plan_stamp_s=summary.get('global_plan_stamp_s', stamp0+elapsed),
                route_revalidated=summary.get('route_revalidated', False),
                revalidation_stamp_s=summary.get('revalidation_stamp_s'),
                revalidation_pose_stamp_s=stamp0+elapsed,
                global_frame='odom', base_frame='base_link', waypoint_xy=last_decision.waypoint_xy,
                motion_mode=last_decision.motion_mode, target_yaw_rad=last_decision.target_yaw_rad,
                target_yaw_tolerance_rad=last_decision.target_yaw_tolerance_rad,
                turn_direction=last_decision.turn_direction), elapsed)
            began = time.perf_counter()
            _, reserve = physical.reserves(np.array((x, y)))
            timings['clearance'].append(time.perf_counter()-began)
            minimum_reserve = min(minimum_reserve, reserve)
            if reserve < 0:
                stop_reason = 'conservative_grid_footprint_reserve_exhausted'
                break
            if last_decision.should_stop and last_decision.state.value == 'complete':
                stop_reason = 'mission_complete'
                break
        began = time.perf_counter()
        advice = engine.sample(stamp0+elapsed, elapsed, Pose(x, y, yaw, stamp0+elapsed))
        timings['intent_sample'].append(time.perf_counter()-began)
        frames += 1
        intents[advice['reason']] += 1
        invalid += not advice['valid']
        zero += abs(advice['vx_mps'])+abs(advice['wz_rps']) < 1.e-9
        v, w = advice['vx_mps'], advice['wz_rps']
        if takeover:
            v, w = 0., .10
        if first_motion is None and abs(v) > 1.e-4:
            first_motion = elapsed
        if abs(w) > 1.e-12:
            x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
            y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
        else:
            x += v*dt*math.cos(yaw)
            y += v*dt*math.sin(yaw)
        yaw = math.atan2(math.sin(yaw+w*dt), math.cos(yaw+w*dt))
        max_home_distance = max(max_home_distance, math.hypot(x-2.1, y))
        if time.monotonic()-last_report > 20.:
            print(json.dumps(dict(sim_s=elapsed, wall_s=time.monotonic()-wall0,
                xy=[x, y], strategy=last_decision.reason, stage=ex.mission_metadata().get('course_stage'),
                mean_update_s=float(np.mean(timings['planner_update'])),
                map_shape=ex.grid.snapshot().shape)), flush=True)
            last_report = time.monotonic()
    return dict(scope='synthetic grid ray scans, real occupancy mapper and ideal planar closed loop only',
        limitations=['No hardware, ROS scheduling, point clouds, FAST-LIO, localization drift or body dynamics.',
                     'Rear half beams are NaN; no self-return points or measurement noise are simulated.',
                     'Conservative grid reserve is a review flag, not a measured collision.',
                     'Nominal scan rate 10 Hz and intent 20 Hz; exact synthetic pose is supplied.'],
        full_view=full_view, width_m=.9, mirror_lateral=True,
        physical_map_fed_to_planner=False, source_sha256_start=source_hash,
        source_sha256_end=hashlib.sha256(source.read_bytes()).hexdigest(),
        stop_reason=stop_reason, simulated_s=round(elapsed, 3), wall_s=round(time.monotonic()-wall0, 3),
        first_translation_s=first_motion, final_pose=[x, y, yaw],
        endpoint_takeover_started_s=endpoint_takeover_started,
        timing_seconds={name: dict(samples=len(values), total=float(sum(values)),
            mean=float(np.mean(values)), p95=float(np.percentile(values, 95)),
            maximum=float(max(values))) for name, values in timings.items() if values},
        final_map_shape=ex.grid.snapshot().shape,
        maximum_distance_from_home_m=max_home_distance,
        minimum_conservative_grid_reserve_m=minimum_reserve,
        actual_fused_scans=ex.grid.scan_count, advice_frames=frames,
        invalid_advice_frames=invalid, zero_motion_advice_frames=zero,
        strategies=dict(strategies), intents=dict(intents), stages=dict(phases),
        mission=ex.mission_metadata(), events=events)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--duration', type=float, default=600.)
    parser.add_argument('--wall-limit', type=float, default=900.)
    parser.add_argument('--full-view', action='store_true')
    parser.add_argument('--output', default=str(ROOT / 'CONTINUOUS_SENSOR_PROBE.json'))
    args = parser.parse_args()
    result = run(args.duration, args.wall_limit, args.full_view)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key not in ('events', 'mission')}, ensure_ascii=False), flush=True)
