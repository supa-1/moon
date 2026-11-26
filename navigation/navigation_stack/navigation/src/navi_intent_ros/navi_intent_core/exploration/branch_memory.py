"""Find unvisited branches from actual trajectory and global frontier geometry.

Junctions are the last departure of a candidate route from the visited-trail
tube, not degree counts on a pixel graph. No artificial local-window frontier
is introduced. This is geometric exploration, not semantic cave recognition.
"""
from dataclasses import dataclass
import math

import numpy as np

from .frontier import extract_frontier_clusters, frontier_mask
from .planning import dijkstra_grid, reconstruct_path, path_to_world, traversable_line_of_sight


@dataclass(frozen=True)
class BranchTarget:
    junction_xy: tuple[float, float]
    frontier_xy: tuple[float, float]
    backtrack_distance_m: float


def distance_to_trail(points, trail):
    """Distance and nearest projection onto the actual sampled polyline.

    Chunking bounds temporary memory on long missions. Map growth does not
    invalidate the world-coordinate trail.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    trail = np.asarray(trail, dtype=float).reshape(-1, 2)
    if len(trail) == 0:
        raise ValueError('a recorded trail is required')
    nearest = np.broadcast_to(trail[0], points.shape).copy()
    best = np.sum((points-nearest)**2, axis=1)
    if len(trail) > 1:
        for offset in range(0, len(trail)-1, 128):
            a = trail[offset:min(offset+128, len(trail)-1)]
            delta = trail[offset+1:min(offset+129, len(trail))]-a
            length2 = np.sum(delta*delta, axis=1)
            for begin in range(0, len(points), 256):
                p = points[begin:begin+256]
                t = np.sum((p[:, None, :]-a)*delta, axis=2)/np.maximum(length2, 1e-12)
                projection = a + np.clip(t, 0., 1.)[:, :, None]*delta
                distance2 = np.sum((p[:, None, :]-projection)**2, axis=2)
                index = np.argmin(distance2, axis=1)
                values = distance2[np.arange(len(p)), index]
                better = values < best[begin:begin+len(p)]
                best[begin:begin+len(p)][better] = values[better]
                nearest[begin:begin+len(p)][better] = projection[np.arange(len(p)), index][better]
    return np.sqrt(best), nearest


def choose_branch(snapshot, mask, pose, trail, home_xy, initial_yaw, config):
    start = snapshot.world_to_cell((pose.x, pose.y))
    if start is None or not mask[start] or len(trail) < 2:
        return None
    distances, parents = dijkstra_grid(mask, start, snapshot.resolution_m)
    frontier_cells = np.argwhere(frontier_mask(snapshot, np.isfinite(distances)))
    if not len(frontier_cells):
        return None
    points = np.asarray([snapshot.cell_to_world(c) for c in frontier_cells])
    away, _ = visible_trail_distance(snapshot, mask, points, trail, config.branch_visit_radius_m)
    eligible = np.zeros(snapshot.shape, dtype=bool)
    unvisited = frontier_cells[away >= config.branch_visit_radius_m]
    if not len(unvisited):
        return None
    eligible[unvisited[:, 0], unvisited[:, 1]] = True
    clusters = extract_frontier_clusters(snapshot, eligible, mask, config.frontier)
    candidates = []
    for cluster in clusters:
        cells = reconstruct_path(parents, start, cluster.representative_cell)
        path = path_to_world(snapshot, cells)
        if not len(path):
            continue
        off_trail, projection = visible_trail_distance(snapshot, mask, path, trail,
                                                       config.branch_visit_radius_m)
        shared = np.flatnonzero(off_trail <= config.branch_trail_radius_m)
        if not len(shared) or shared[-1] == len(path)-1:
            continue
        leave = int(shared[-1])
        junction = tuple(map(float, projection[leave]))
        junction_cell = snapshot.world_to_cell(junction)
        if junction_cell is None or not mask[junction_cell]:
            continue
        frontier = tuple(map(float, path[-1]))
        # The unknown apron behind the starting entrance is not a new cave
        # branch. Side branches at the start are retained; only rear exits
        # whose divergence lies near home are excluded.
        if math.hypot(junction[0]-home_xy[0], junction[1]-home_xy[1]) <= .75:
            bearing = math.atan2(frontier[1]-junction[1], frontier[0]-junction[0])
            error = math.atan2(math.sin(bearing-initial_yaw), math.cos(bearing-initial_yaw))
            if abs(error) >= math.radians(120.):
                continue
        # Confirm a route to the projected junction, not merely to the frontier.
        junction_cost = float(distances[junction_cell])
        if not math.isfinite(junction_cost):
            continue
        candidates.append(BranchTarget(junction, frontier, junction_cost))
    if not candidates:
        return None
    return min(candidates, key=lambda b: (b.backtrack_distance_m, b.junction_xy, b.frontier_xy))


def visible_trail_distance(snapshot, mask, points, trail, radius):
    """A nearby parallel passage across a wall is not already visited."""
    distance, projection = distance_to_trail(points, trail)
    for index in np.flatnonzero(distance <= radius):
        point_cell = snapshot.world_to_cell(points[index])
        trail_cell = snapshot.world_to_cell(projection[index])
        if (point_cell is None or trail_cell is None
                or not traversable_line_of_sight(mask, point_cell, trail_cell)):
            distance[index] = np.inf
    return distance, projection
