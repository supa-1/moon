#!/usr/bin/env python3
"""Synthetic 180-degree occlusion, real scan fusion/planning/intent; no motion."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration import (
    ExplorerConfig, OccupancyMapConfig, PlannerConfig, TraversabilityConfig,
    Pose2D, LaserScan2D, FREE, UNKNOWN, OCCUPIED)
from navi_intent_core.exploration.course_mission import CourseConfig, CourseExplorer
from navi_intent_core.exploration.scan_filters import sanitize_scan_ranges
from navi_intent_ros.intent_core import IntentConfig, IntentEngine, Pose, public_intent_record
from navi_intent_ros.guarded_intent_core import GuardedIntentEngine
from navi_intent_ros.motion_guard import MotionGuard


def blind_scan(stamp, rear_blind=True, front_wall=2.):
    """90cm corridor; valid return only in the unoccluded 180-degree sector."""
    angles = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    # Synthetic side walls and forward/back wall: finite measured returns.
    side = .45/np.maximum(np.abs(np.sin(angles)), 1.e-9)
    end = front_wall/np.maximum(np.abs(np.cos(angles)), 1.e-9)
    ranges = np.minimum(side, end)
    rear = np.abs(angles) > math.pi/2
    ranges[rear if rear_blind else ~rear] = np.inf
    ranges = sanitize_scan_ranges(ranges, .05, 8., unobserved_bins_are_unknown=True)
    return LaserScan2D(ranges, angles, 8., stamp)


def live_course(rear_blind=True, front_wall=2.):
    cfg = ExplorerConfig(map=OccupancyMapConfig(resolution_m=.05,
        size_x_m=12., size_y_m=6., center_xy=(0., 0.)),
        traversability=TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03),
        planner=PlannerConfig(waypoint_lookahead_m=.45, waypoint_reached_m=.15,
            minimum_waypoint_distance_m=.25, replan_interval_updates=5,
            path_clearance_weight=.75), bootstrap_scans=1,
        return_home_enabled=True, turnaround_fixed_180=True,
        turnaround_tolerance_deg=3., resume_unexplored_branches=True)
    explorer = CourseExplorer(cfg, CourseConfig(mirror_lateral=True,
        require_observed_turn_space=False))
    for i in range(30):
        stamp = 100.+i*.1
        decision = explorer.update(Pose2D(0., 0., 0.),
            blind_scan(stamp, rear_blind=rear_blind, front_wall=front_wall))
    return explorer, decision, stamp


def payload(explorer, decision, stamp):
    return dict(state=decision.state.value, reason=decision.reason,
        should_stop=decision.should_stop, waypoint_xy=decision.waypoint_xy,
        scan_stamp_s=stamp, global_frame='odom', base_frame='base_link',
        motion_mode=decision.motion_mode, target_yaw_rad=decision.target_yaw_rad,
        target_yaw_tolerance_rad=decision.target_yaw_tolerance_rad,
        turn_direction=decision.turn_direction, **explorer.mission_metadata())


def map_message(snapshot, stamp):
    values = np.full(snapshot.shape, -1, dtype=np.int16)
    values[snapshot.observed] = np.rint(snapshot.probability[snapshot.observed]*100).astype(np.int16)
    ns = round(stamp*1.e9)
    return NS(header=NS(frame_id='odom', stamp=NS(sec=ns//1_000_000_000, nanosec=ns%1_000_000_000)),
        info=NS(resolution=snapshot.resolution_m, width=snapshot.shape[1], height=snapshot.shape[0],
            origin=NS(position=NS(x=snapshot.origin_xy[0], y=snapshot.origin_xy[1], z=0.),
                orientation=NS(x=0., y=0., z=0., w=1.))), data=values.ravel())


def run():
    explorer, decision, stamp = live_course()
    snapshot = explorer.grid.snapshot()
    rr, cc = np.indices(snapshot.shape)
    distance = np.hypot(snapshot.origin_xy[0]+(cc+.5)*snapshot.resolution_m,
                        snapshot.origin_xy[1]+(rr+.5)*snapshot.resolution_m)
    near = distance <= .28+snapshot.resolution_m/math.sqrt(2.)
    guard = MotionGuard()
    guard.ingest(map_message(snapshot, stamp))
    results = {}
    for label, engine in (('previous_guarded', GuardedIntentEngine(IntentConfig(goal_tolerance_m=.05), guard)),
                          ('occlusion_debug', IntentEngine(IntentConfig(goal_tolerance_m=.05)))):
        engine.ingest(payload(explorer, decision, stamp), stamp)
        record = engine.sample(stamp, stamp, Pose(0., 0., 0., stamp))
        results[label] = public_intent_record(record)
    return dict(scope='Synthetic rear 180-degree no-return sector, 30 stationary scans; '
                'actual occupancy fusion, course planner and intent; no hardware or motion simulation',
        scan_frames=explorer.grid.scan_count, planner_reason=decision.reason,
        near_body_unknown_cells=int(np.sum(near & (snapshot.classification == UNKNOWN))),
        near_body_occupied_cells=int(np.sum(near & (snapshot.classification == OCCUPIED))),
        outputs=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = run()
    content = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.output:
        args.output.write_text(content, encoding='utf-8')
    print(content)
