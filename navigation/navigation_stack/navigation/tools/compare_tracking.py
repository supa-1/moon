#!/usr/bin/env python3
"""Deterministic kinematic comparison, NOT a robot/collision simulator."""
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.intent_core import IntentEngine, Pose


def legacy_velocity(x, y, yaw, goal):
    """Exact numerical law delivered in the original 2026-10-04 archive."""
    dx, dy = goal[0]-x, goal[1]-y
    bx = math.cos(yaw)*dx + math.sin(yaw)*dy
    by = -math.sin(yaw)*dx + math.cos(yaw)*dy
    distance, bearing = math.hypot(bx, by), math.atan2(by, bx)
    if distance <= .1:
        return 0., 0.
    alignment = max(0., math.cos(bearing)) if abs(bearing) < math.pi/2 else 0.
    approach = min(1., max(0., (distance-.1)/.3))
    return .2*alignment*approach, max(-.1, min(.1, bearing))


def simulate(angle_deg, legacy=False, duration_s=60.):
    angle = math.radians(angle_deg)
    goal = (.45*math.cos(angle), .45*math.sin(angle))
    engine = IntentEngine()
    x = y = yaw = 0.
    dt = .05
    max_distance = .45
    travel = 0.
    capture = None
    initial = None
    for step in range(int(duration_s/dt)):
        elapsed = step*dt
        if legacy:
            v, w = legacy_velocity(x, y, yaw, goal)
        else:
            now = 100.+elapsed
            engine.ingest(dict(state='track', reason='simulation', should_stop=False,
                               global_frame='odom', base_frame='base_link',
                               scan_stamp_s=now, waypoint_xy=goal), elapsed)
            out = engine.sample(now, elapsed, Pose(x, y, yaw, now))
            assert out['valid']
            v, w = out['vx_mps'], out['wz_rps']
        if initial is None:
            initial = dict(vx_mps=v, wz_rps=w)
        assert 0 <= v <= .2 and abs(w) <= .10000000001
        # Exact constant-twist integration per 20Hz output interval.
        if abs(w) > 1e-12:
            x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
            y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
        else:
            x += v*dt*math.cos(yaw)
            y += v*dt*math.sin(yaw)
        yaw += w*dt
        travel += v*dt
        distance = math.hypot(goal[0]-x, goal[1]-y)
        max_distance = max(max_distance, distance)
        # Slowdown is asymptotic at 0.10m; measure first arrival within 0.11m.
        if distance <= .11:
            capture = elapsed+dt
            break
    return dict(angle_deg=angle_deg, controller='legacy' if legacy else 'fixed',
                initial=initial, capture_011m_s=capture,
                max_distance_to_goal_m=max_distance, travel_m=travel,
                final_distance_m=distance, total_yaw_deg=math.degrees(yaw))


if __name__ == '__main__':
    print(json.dumps([simulate(a, old) for a in (0, 45, -45, 70, 120, 180)
                      for old in (True, False)], indent=2, allow_nan=False))
