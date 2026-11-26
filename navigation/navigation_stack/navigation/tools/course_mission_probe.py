#!/usr/bin/env python3
"""Run the real course FSM/guard against a fully preobserved ideal static map.

No ROS/hardware. Planar constant-twist integration supplies the next pose; no
teleporting to stages. This does not simulate scans, localization or dynamics.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace as NS

import numpy as np

from course_geometry_probe import Course, FOOTPRINT_RADIUS
from navi_intent_core.exploration import (ExplorerConfig, OccupancyMapConfig,
    PlannerConfig, TraversabilityConfig, Pose2D, LaserScan2D, FREE)
from navi_intent_core.exploration.course_mission import CourseExplorer, CourseConfig
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose
from navi_intent_ros.guarded_intent_core import GuardedIntentEngine
from navi_intent_ros.motion_guard import MotionGuard


class IdealObservedMap:
    """Test-only preobserved geometry, deliberately not LiDAR raycasting."""
    def __init__(self, snapshot):
        self.value = snapshot
        self.scan_count = 0

    def snapshot(self):
        return self.value

    def update_scan(self, pose, scan):
        self.scan_count += 1

    @property
    def known_fraction(self):
        return self.value.known_fraction


def payload(explorer, decision, stamp):
    return dict(state=decision.state.value, reason=decision.reason,
        should_stop=decision.should_stop, waypoint_xy=decision.waypoint_xy,
        scan_stamp_s=stamp, revalidation_pose_stamp_s=stamp,
        global_frame='odom', base_frame='base_link',
        motion_mode=decision.motion_mode, target_yaw_rad=decision.target_yaw_rad,
        target_yaw_tolerance_rad=decision.target_yaw_tolerance_rad,
        turn_direction=decision.turn_direction, **explorer.mission_metadata())


def map_message(snapshot):
    return NS(header=NS(frame_id='odom', stamp=NS(sec=100, nanosec=0)),
        info=NS(resolution=snapshot.resolution_m, width=snapshot.shape[1],
            height=snapshot.shape[0], origin=NS(
                position=NS(x=snapshot.origin_xy[0], y=snapshot.origin_xy[1], z=0.),
                orientation=NS(x=0., y=0., z=0., w=1.))),
        data=np.where(snapshot.classification == FREE, 10, 90).ravel())


def run(dt=.2, duration_s=600., wall_limit_s=230., width=.9, mirror_lateral=False,
        unguarded=False):
    started = time.monotonic()
    geometry = Course(width, mirror_lateral=mirror_lateral)
    cfg = ExplorerConfig(map=OccupancyMapConfig(resolution_m=.05),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5,
            path_clearance_weight=.75),
        bootstrap_scans=1, return_home_enabled=True, turnaround_fixed_180=True,
        turnaround_tolerance_deg=3., resume_unexplored_branches=True)
    explorer = CourseExplorer(cfg, CourseConfig(width_m=width, goal_tolerance_m=.1,
        mirror_lateral=mirror_lateral, require_observed_turn_space=not unguarded))
    explorer.grid = IdealObservedMap(geometry.snapshot)
    guard = MotionGuard(radius_m=FOOTPRINT_RADIUS, horizon_s=2., max_map_age_s=1.)
    intent_config = IntentConfig(goal_tolerance_m=.05, max_plan_age_s=.5, max_pose_age_s=.3)
    engine = (IntentEngine(intent_config) if unguarded
              else GuardedIntentEngine(intent_config, guard))
    message = map_message(geometry.snapshot)
    x, y, yaw = 2.1, 0., math.pi/2
    traces, transitions = [], []
    reasons = Counter()
    last_phase = None
    stationary_zero_s = 0.
    length = 0.
    lowest_reserve = math.inf
    out_of_bounds = 0
    result_reason = 'simulation_time_limit'
    scan_angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    for step in range(int(duration_s/dt)):
        elapsed = step*dt
        if time.monotonic()-started > wall_limit_s:
            result_reason = 'wall_time_limit'
            break
        stamp = 100.+elapsed
        scan = LaserScan2D(np.full(360, 8.), scan_angles, 8., stamp)
        decision = explorer.update(Pose2D(x, y, yaw), scan)
        ns = round(stamp*1.e9)
        message.header.stamp = NS(sec=ns//1_000_000_000, nanosec=ns%1_000_000_000)
        error = guard.ingest(message)
        if error is not None:
            raise RuntimeError(error)
        engine.ingest(payload(explorer, decision, stamp), elapsed)
        advice = engine.sample(stamp, elapsed, Pose(x, y, yaw, stamp))
        reasons[advice['reason']] += 1
        metadata = explorer.mission_metadata()
        phase = (metadata['course_stage'], explorer.mission_phase)
        if phase != last_phase:
            transitions.append(dict(elapsed_s=round(elapsed, 3), stage=phase[0],
                phase=phase[1], pose=[x, y, yaw], planner_reason=decision.reason))
            last_phase = phase
        if step % max(1, round(1./dt)) == 0:
            traces.append(dict(elapsed_s=round(elapsed, 3), pose=[x, y, yaw],
                stage=phase[0], phase=phase[1], planner_reason=decision.reason,
                intent_reason=advice['reason'], valid=advice['valid'],
                vx_mps=advice['vx_mps'], wz_rps=advice['wz_rps'],
                waypoint_xy=decision.waypoint_xy))
        if explorer.mission_phase == 'home_reached':
            result_reason = 'home_reached'
            break
        vx, wz = advice['vx_mps'], advice['wz_rps']
        if abs(vx) < 1.e-9 and abs(wz) < 1.e-9:
            stationary_zero_s += dt
        else:
            stationary_zero_s = 0.
        if stationary_zero_s >= 12.:
            result_reason = 'stationary_zero_for_12s'
            break
        if abs(wz) > 1.e-12:
            x += vx/wz*(math.sin(yaw+wz*dt)-math.sin(yaw))
            y += vx/wz*(-math.cos(yaw+wz*dt)+math.cos(yaw))
        else:
            x += vx*dt*math.cos(yaw)
            y += vx*dt*math.sin(yaw)
        yaw += wz*dt
        length += abs(vx)*dt
        lowest_reserve = min(lowest_reserve, geometry.reserves(np.asarray((x, y)))[1])
        if not explorer.point_allowed(x, y):
            out_of_bounds += 1
            result_reason = 'integrated_pose_out_of_course_bounds'
            break
        if step % max(1, round(30./dt)) == 0:
            print(f'probe simulated {elapsed:.1f}s, wall {time.monotonic()-started:.1f}s, '
                  f'{phase[0]}, {advice["reason"]}', flush=True)
    completed = list(explorer._course_completed)
    return dict(scope='fully preobserved ideal static map; real CourseExplorer and selected intent engine; '
                'exact constant-twist planar integration; no LiDAR/localization/dynamics simulation',
        settings=dict(width_m=width, mirror_lateral=mirror_lateral, unguarded=unguarded,
            intent_engine=type(engine).__name__,
            guard_enabled=not unguarded,
            integration_dt_s=dt, guard_radius_m=FOOTPRINT_RADIUS,
            guard_horizon_s=2., guard_max_map_age_s=1., course_goal_tolerance_m=.1,
            output_goal_tolerance_m=.05, max_plan_age_s=.5, max_pose_age_s=.3, initial_pose=[2.1, 0., math.pi/2]),
        result=dict(success=result_reason == 'home_reached' and completed == ['right', 'left']
                and out_of_bounds == 0,
            stop_reason=result_reason, completed_terminals=completed,
            final_stage=explorer.mission_metadata()['course_stage'],
            final_phase=explorer.mission_phase, final_pose=[x, y, yaw],
            simulated_s=elapsed, wall_s=round(time.monotonic()-started, 3),
            distance_m=length, out_of_bounds_count=out_of_bounds,
            min_conservative_grid_reserve_m=lowest_reserve,
            last_planner_reason=decision.reason, last_intent_reason=advice['reason'],
            last_waypoint_xy=decision.waypoint_xy),
        reason_counts=dict(reasons), transitions=transitions, one_second_trace=traces)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dt', type=float, default=.2)
    parser.add_argument('--duration', type=float, default=600.)
    parser.add_argument('--wall-limit', type=float, default=230.)
    parser.add_argument('--width', type=float, default=.9)
    parser.add_argument('--mirror', action='store_true', help='Mirror physical layout and mission about the starting forward axis')
    parser.add_argument('--unguarded', action='store_true', help='Use occlusion-debug original intent engine without rollout or observed turn-space guard')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.dt <= .2 or args.duration <= 0 or args.wall_limit <= 0:
        parser.error('positive durations required, with dt <= 0.2s')
    result = run(args.dt, args.duration, args.wall_limit, args.width, args.mirror, args.unguarded)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result['result'], indent=2, allow_nan=False))
