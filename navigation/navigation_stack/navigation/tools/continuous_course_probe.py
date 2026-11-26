#!/usr/bin/env python3
"""Actual CourseExplorer + ContinuousExplorer + IntentEngine, ideal known map.

The fixture is preobserved. This probe models constant body twist integration,
not LiDAR, localization, dynamics or real actuator response. No robot commands
are published. The complementary continuous sensor probe starts from an empty
map and tests scan integration separately.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from course_mission_probe import (Course, CourseExplorer, CourseConfig, ExplorerConfig,
    OccupancyMapConfig, TraversabilityConfig, PlannerConfig, IdealObservedMap,
    Pose2D, LaserScan2D, IntentConfig, IntentEngine, Pose, payload)
from navi_intent_core.exploration.continuous_mission import ContinuousExplorer
from navi_intent_core.exploration.types import ExplorationState


def source_hashes():
    root = Path(__file__).resolve().parents[1]
    names = ['tools/continuous_course_probe.py',
        'src/navi_intent_ros/navi_intent_core/exploration/continuous_mission.py',
        'src/navi_intent_ros/navi_intent_core/exploration/course_mission.py',
        'src/navi_intent_ros/navi_intent_core/exploration/planning.py',
        'src/navi_intent_ros/navi_intent_ros/intent_core.py']
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def run(duration_s=600., dt=.2, turn_enter_deg=60., center_waypoints=True,
        takeover_start_s=55., takeover_end_s=65., wall_limit_s=180.):
    sources_at_start = source_hashes()
    geometry = Course(.9, mirror_lateral=True)
    config = ExplorerConfig(map=OccupancyMapConfig(resolution_m=.05),
        traversability=TraversabilityConfig(.25, .03),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5,
            path_clearance_weight=1.), bootstrap_scans=1, return_home_enabled=True,
        turnaround_fixed_180=True, turnaround_tolerance_deg=3., resume_unexplored_branches=True)
    base = CourseExplorer(config, CourseConfig(width_m=.9, mirror_lateral=True,
        require_observed_turn_space=False, center_waypoints=center_waypoints))
    base.grid = IdealObservedMap(geometry.snapshot)
    clock = [0.]
    explorer = ContinuousExplorer(base, clock=lambda: clock[0])
    engine = IntentEngine(IntentConfig(goal_tolerance_m=.05, slowdown_distance_m=.25,
                                      turn_in_place_enter_deg=turn_enter_deg))
    x, y, yaw = 2.1, 0., math.pi/2.
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    started, last_phase, stationary_s = time.monotonic(), None, 0.
    transitions, trace, events = [], [], []
    reasons, out_of_bounds, total_distance = Counter(), 0, 0.
    lowest_grid_reserve = math.inf
    occupied = np.argwhere(geometry.snapshot.classification != 0)
    centers = np.column_stack((geometry.snapshot.origin_xy[0]+(occupied[:, 1]+.5)*.05,
                               geometry.snapshot.origin_xy[1]+(occupied[:, 0]+.5)*.05))
    result_reason = 'simulation_duration_limit'
    for step in range(int(duration_s/dt)):
        elapsed, stamp = step*dt, 100.+step*dt
        clock[0] = elapsed
        active = not takeover_start_s <= elapsed < takeover_end_s
        if active != explorer.control_active:
            explorer.set_control_active(active)
            events.append(dict(elapsed_s=elapsed, control_active=active,
                               pose=[x, y, yaw], scan_count=base.grid.scan_count))
        decision = explorer.update(Pose2D(x, y, yaw),
            LaserScan2D(np.full(360, 8.), angles, 8., stamp))
        engine.ingest(payload(explorer, decision, stamp), elapsed)
        advice = engine.sample(stamp, elapsed, Pose(x, y, yaw, stamp))
        reasons[decision.reason] += 1
        phase = base.mission_phase
        if phase != last_phase:
            transitions.append(dict(elapsed_s=elapsed, phase=phase,
                reason=decision.reason, pose=[x, y, yaw]))
            print(f'{elapsed:.1f}s {phase}: {decision.reason}', flush=True)
            last_phase = phase
        if step % max(1, round(1./dt)) == 0:
            trace.append(dict(elapsed_s=elapsed, pose=[x, y, yaw],
                planner_reason=decision.reason, intent_reason=advice['reason'],
                control_active=active, vx_mps=advice['vx_mps'], wz_rps=advice['wz_rps']))
        # Startup and completion confirmation are zero-output waiting states,
        # not a finished mission. A transient planning failure also must not be
        # reported as an immediate terminal result. The existing no-motion and
        # wall-clock limits below bound a persistent wait/failure.
        if decision.should_stop and decision.state == ExplorationState.COMPLETE:
            result_reason = decision.reason
            break
        if active:
            vx, wz = ((0., 0.) if decision.should_stop else
                      (advice['vx_mps'], advice['wz_rps']))
            stationary_s = stationary_s+dt if abs(vx)+abs(wz) < 1.e-7 else 0.
            if stationary_s >= 12.:
                result_reason = 'no_motion_strategy_for_12s'
                break
            if abs(wz) > 1.e-12:
                x += vx/wz*(math.sin(yaw+wz*dt)-math.sin(yaw))
                y += vx/wz*(-math.cos(yaw+wz*dt)+math.cos(yaw))
            else:
                x += vx*dt*math.cos(yaw)
                y += vx*dt*math.sin(yaw)
            yaw += wz*dt
            total_distance += abs(vx)*dt
        # Occupied cells represent squares; this is conservative map geometry,
        # not a measurement of the physical robot's swept rectangular envelope.
        gaps = np.maximum(np.abs(centers-(x, y))-.025, 0.)
        clearance = float(np.min(np.linalg.norm(gaps, axis=1)))
        lowest_grid_reserve = min(lowest_grid_reserve, clearance-.28)
        if not base.point_allowed(x, y):
            out_of_bounds += 1
            result_reason = 'outside_course_limit'
            break
        if time.monotonic()-started > wall_limit_s:
            result_reason = 'wall_time_limit'
            break
    metadata = explorer.mission_metadata()
    complete = metadata['mission_result'] == 'all_known_branches_visited'
    home_error = math.dist((x, y), explorer._home)
    sources_at_end = source_hashes()
    return dict(scope=__doc__, source_sha256_at_start=sources_at_start,
        source_sha256_at_end=sources_at_end,
        source_files_changed_during_run=[name for name in sources_at_start
            if sources_at_start[name] != sources_at_end[name]],
        settings=dict(width_m=.9, mirror_lateral=True,
        robot_radius_m=.25, safety_margin_m=.03, integration_dt_s=dt,
        turn_enter_deg=turn_enter_deg, center_waypoints=center_waypoints,
        max_speed_mps=.2, max_yaw_rate_rps=.1,
        takeover_interval_s=[takeover_start_s, takeover_end_s],
        known_map_resolution_m=.05), result=dict(
            success=complete and home_error <= .1 and out_of_bounds == 0,
            result_reason=result_reason, simulated_s=elapsed,
            wall_s=time.monotonic()-started, home_error_m=home_error,
            final_pose=[x, y, yaw], out_of_bounds_count=out_of_bounds,
            min_grid_footprint_reserve_m=lowest_grid_reserve,
            distance_m=total_distance, scan_count=base.grid.scan_count,
            update_count=step+1, completed_terminals=base._course_completed),
        mission_metadata=metadata, takeover_events=events,
        planner_reason_counts=dict(reasons), transitions=transitions, trace=trace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--turn-enter', type=float, default=60.)
    parser.add_argument('--no-centering', action='store_true')
    parser.add_argument('--duration', type=float, default=600.)
    args = parser.parse_args()
    result = run(args.duration, turn_enter_deg=args.turn_enter,
                 center_waypoints=not args.no_centering)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2,
                                       allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(result['result'], ensure_ascii=False, indent=2, allow_nan=False))
