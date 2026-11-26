#!/usr/bin/env python3
"""Offline ideal-map geometry probe; no ROS, robot, or sensor connection.

Dimensions use the drawing's explicit coordinates/radii (metres). The two
outlets and entrance are OPEN: their tubes extend past the drawing/map boundary,
with no artificial end wall. This is a connectivity / known-goal kinematic probe,
NOT an exploration mission, localization, sensor, dynamics or hardware test.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_core.exploration.planning import (
    dijkstra_grid, path_clearance_cost_multiplier, reconstruct_path,
    traversable_lookahead_waypoint,
)
from navi_intent_core.exploration.traversability import traversable_mask
from navi_intent_core.exploration.types import (
    FREE, OCCUPIED, GridMapSnapshot, TraversabilityConfig,
)
from navi_intent_ros.intent_core import IntentEngine, Pose


RESOLUTION = .05
FOOTPRINT_RADIUS = .25 + .03
GRID_HALF_DIAGONAL = RESOLUTION / math.sqrt(2.)


def arc(center, radius, first_deg, last_deg):
    # 180 subdivisions per quarter turn; chord sagitta below 8 micrometres.
    angles = np.linspace(math.radians(first_deg), math.radians(last_deg), 181)
    return np.column_stack((center[0] + radius*np.cos(angles),
                            center[1] + radius*np.sin(angles)))


def drawing_centerlines():
    common = np.vstack(([(2.1, -1.5), (2.1, .8)],
        arc((2.9, .8), .8, 180., 90.)[1:], [(3.9, 1.6)],
        arc((3.9, 2.3), .7, -90., 0.)[1:], [(4.6, 5.5)]))
    branch = np.vstack(([(3.4, 1.6), (3.4, 2.8)],
        arc((2.8, 2.8), .6, 0., 90.)[1:], [(-1.2, 3.4)]))
    return common, branch


class Course:
    def __init__(self, width_m, mirror_lateral=False):
        self.width_m = width_m
        lines = drawing_centerlines()
        if mirror_lateral:
            # Reflect the independent physical fixture, not the mission mask.
            # The initial P0 -> P1 axis is x=2.1 in drawing coordinates.
            for line in lines:
                line[:, 0] = 4.2-line[:, 0]
        self.a = np.vstack([line[:-1] for line in lines])
        self.b = np.vstack([line[1:] for line in lines])
        self.ab = self.b-self.a
        self.denominator = np.sum(self.ab*self.ab, axis=1)
        origin = (-.6, -1.)
        if mirror_lateral:
            origin = (4.2-(origin[0]+124*RESOLUTION), origin[1])
        rows, columns = np.indices((120, 124))
        points = np.column_stack((origin[0]+(columns.ravel()+.5)*RESOLUTION,
                                  origin[1]+(rows.ravel()+.5)*RESOLUTION))
        inside = self.centerline_distance(points) <= width_m/2.
        cells = np.where(inside.reshape(rows.shape), FREE, OCCUPIED).astype(np.int8)
        self.snapshot = GridMapSnapshot(
            probability=np.where(cells == FREE, .1, .9),
            observed=np.ones(cells.shape, dtype=bool), classification=cells,
            resolution_m=RESOLUTION, origin_xy=origin)
        self.mask = traversable_mask(self.snapshot,
            TraversabilityConfig(robot_radius_m=.25, safety_margin_m=.03))
        self.cost = path_clearance_cost_multiplier(self.mask, RESOLUTION, .50, .75)
        self.obstacle_centers = points[~inside]

    def centerline_distance(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        answer = np.empty(len(points))
        for offset in range(0, len(points), 256):
            delta = points[offset:offset+256, None, :]-self.a[None, :, :]
            fraction = np.clip(np.sum(delta*self.ab, axis=2)/self.denominator, 0., 1.)
            distance = np.linalg.norm(delta-fraction[:, :, None]*self.ab, axis=2)
            answer[offset:offset+256] = distance.min(axis=1)
        return answer

    def reserves(self, point):
        """Conservative tube and occupied-cell reserves outside 0.28m disk.

        The union-of-tubes clearance may be greater at a junction; subtracting
        centreline offset is a lower bound. The grid estimate additionally
        subtracts an occupied cell's half diagonal, unlike raw centre distances.
        """
        tube = self.width_m/2.-float(self.centerline_distance([point])[0])-FOOTPRINT_RADIUS
        occupied = float(np.linalg.norm(self.obstacle_centers-point, axis=1).min())
        grid = occupied-GRID_HALF_DIAGONAL-FOOTPRINT_RADIUS
        return tube, grid

    def route(self, start, goal):
        a, b = self.snapshot.world_to_cell(start), self.snapshot.world_to_cell(goal)
        distance, parents = dijkstra_grid(self.mask, a, RESOLUTION, self.cost)
        path = reconstruct_path(parents, a, b)
        return path, float(distance[b])


def known_goal_tracking(course, name, start, yaw, goal, duration_s=160.):
    """Actual graph/LOS waypoint functions and IntentEngine; ideal unicycle.

    Uses fixed fully known map/goal, 0.5s replanning, 20Hz intent integration,
    current 0.45m lookahead / 0.25m minimum waypoint. No full mission claim.
    """
    snapshot = course.snapshot
    destination = snapshot.world_to_cell(goal)
    # Exploration frontiers are cell-centre targets. Avoid combining the
    # original drawing target with a graph endpoint in a different location.
    goal = snapshot.cell_to_world(destination)
    distances, parents = dijkstra_grid(course.mask, destination, RESOLUTION, course.cost)
    engine = IntentEngine()
    x, y = start
    dt = .05
    min_tube, min_grid = course.reserves(np.array([x, y]))
    max_speed = max_yaw_rate = 0.
    waypoint = None
    reason = 'time_limit'
    elapsed = 0.
    for step in range(int(duration_s/dt)):
        elapsed = step*dt
        if math.hypot(x-goal[0], y-goal[1]) <= .25:
            reason = 'goal_within_025m'
            break
        if step % 10 == 0:
            cell = snapshot.world_to_cell((x, y))
            if cell is None or not course.mask[cell] or not math.isfinite(distances[cell]):
                reason = 'pose_outside_connected_traversable_space'
                break
            path = reconstruct_path(parents, destination, cell)[::-1].copy()
            waypoint = traversable_lookahead_waypoint(snapshot, course.mask, path, .45,
                robot_xy=(x, y), minimum_distance_m=.25)
            if waypoint is None:
                reason = 'no_safe_lookahead'
                break
        now = 100.+elapsed
        engine.ingest(dict(state='track', reason='ideal_known_goal_probe',
            should_stop=False, global_frame='odom', base_frame='base_link',
            scan_stamp_s=now, waypoint_xy=waypoint), elapsed)
        output = engine.sample(now, elapsed, Pose(x, y, yaw, now))
        if not output['valid']:
            reason = 'invalid_intent:'+output['reason']
            break
        v, w = output['vx_mps'], output['wz_rps']
        max_speed, max_yaw_rate = max(max_speed, abs(v)), max(max_yaw_rate, abs(w))
        if abs(w) > 1e-12:
            x += v/w*(math.sin(yaw+w*dt)-math.sin(yaw))
            y += v/w*(-math.cos(yaw+w*dt)+math.cos(yaw))
        else:
            x += v*dt*math.cos(yaw)
            y += v*dt*math.sin(yaw)
        yaw += w*dt
        tube, grid = course.reserves(np.array([x, y]))
        min_tube, min_grid = min(min_tube, tube), min(min_grid, grid)
        # A negative union-of-tubes lower bound alone is inconclusive near a
        # junction, where overlapping tubes have more room than either tube.
        if grid < 0.:
            reason = 'footprint_reserve_exhausted'
            break
    return dict(name=name, reached=reason == 'goal_within_025m', reason=reason,
        supplied_goal_cell_center_xy=goal,
        elapsed_s=round(elapsed, 3), final_xy=[round(x, 5), round(y, 5)],
        max_offset_from_nearest_course_centerline_m=round(course.width_m/2.-FOOTPRINT_RADIUS-min_tube, 5),
        min_continuous_tube_reserve_lower_bound_m=round(min_tube, 5),
        min_conservative_grid_reserve_m=round(min_grid, 5),
        max_vx_mps=round(max_speed, 5), max_abs_wz_rps=round(max_yaw_rate, 5))


def probe(width, include_tracking=True):
    course = Course(width)
    entry, left, right = (2.1, .0), (1.1, 3.4), (4.6, 3.5)
    routes = []
    for name, start, goal in (('entry_to_left_turn_point', entry, left),
                             ('entry_to_right_turn_point', entry, right),
                             ('left_to_right_turn_point', left, right)):
        path, _ = course.route(start, goal)
        reserves = [course.reserves(np.asarray(course.snapshot.cell_to_world(cell)))
                    for cell in path]
        routes.append(dict(name=name, reachable=bool(len(path)), cells=len(path),
            length_m=round(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())*RESOLUTION, 5),
            min_continuous_tube_reserve_lower_bound_m=round(min((p[0] for p in reserves), default=-1.), 5),
            min_conservative_grid_reserve_m=round(min((p[1] for p in reserves), default=-1.), 5)))
    rotations = []
    for name, point in (('left_05m_before_open_end', left), ('right_05m_before_open_end', right)):
        tube, grid = course.reserves(np.asarray(point))
        rotations.append(dict(name=name, center_xy=point, rotation_disk_radius_m=FOOTPRINT_RADIUS,
            continuous_tube_reserve_m=round(tube, 5),
            conservative_grid_reserve_m=round(grid, 5),
            model_disk_fits=bool(tube > 0. and grid > 0.)))
    tracking = []
    if include_tracking:
        for values in (('R1_080m', (2.1, .3), math.pi/2, (3.4, 1.6)),
                       ('R2_070m', (3.5, 1.6), 0., (4.6, 3.0)),
                       ('R3_060m', (3.4, 2.1), math.pi/2, (2.1, 3.4))):
            tracking.append(known_goal_tracking(course, *values))
    return dict(width_m=width, grid_resolution_m=RESOLUTION, routes=routes,
                endpoint_rotation_checks=rotations, known_goal_tracking=tracking)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=float, nargs='+', default=[.9, 1.0])
    parser.add_argument('--geometry-only', action='store_true')
    args = parser.parse_args()
    if any(not math.isfinite(w) or w <= 0 for w in args.width):
        parser.error('--width must contain positive finite values')
    result = dict(scope='ideal known-map geometry and kinematic probes only',
        assumptions=[
            'Coordinates/radii control construction; centreline arcs are sampled into polylines.',
            'The two outlets and entrance are open and extended beyond map bounds; no end walls.',
            'Known free floor inside union of offset tubes, occupied outside, no unknown cells.',
            'Current circular footprint is 0.25m plus 0.03m margin; actual swept dog envelope unknown.',
            'Negative tube lower bound at overlapping junctions is inconclusive, not proof of collision.',
            'Conservative grid reserve subtracts occupied-cell half diagonal; negative is a review flag.',
            'Tracking uses actual graph/LOS/intent functions on supplied goals, not the exploration FSM.',
            'No localization error, sensing, point cloud, velocity delay, slip, terrain or dynamics.',
        ], drawing_dimension_notes=[
            'Drawing specifies net width 1000mm; 900mm is the narrower check requested in discussion.',
            'B1=1200mm is consistent with J(3400,1600) to (3400,2800).',
            'R2=700 and P4=(4600,2300) determine C2=(3900,2300), used in this model.',
            'The diagram is a curved T-like split at J, rather than a symmetric Y.',
            'Open outlets have no obstacle wall to trigger a dead-end detector by themselves.',
        ], results=[probe(w, not args.geometry_only) for w in args.width])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
