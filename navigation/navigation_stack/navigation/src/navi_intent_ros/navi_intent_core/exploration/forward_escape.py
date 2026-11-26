"""A short observed route out of extra inflation, with the real disk unchanged."""
import math

import numpy as np

from .planning import traversable_line_of_sight
from .types import FREE, OCCUPIED

FORWARD_ESCAPE_RESERVE_M = .01


def _segment_square_distances(start, end, lower, upper):
    """Exact Euclidean distances from a segment to axis-aligned closed squares."""
    direction = end-start
    length2 = float(np.dot(direction, direction))
    corners = np.stack((lower, upper, np.column_stack((lower[:, 0], upper[:, 1])),
                        np.column_stack((upper[:, 0], lower[:, 1]))), axis=1)
    along = np.clip(np.sum((corners-start)*direction, axis=2)/length2, 0., 1.)
    corner_distance = np.linalg.norm(corners-(start+along[..., None]*direction), axis=2).min(axis=1)
    endpoint_distance = np.minimum(np.linalg.norm(start-np.clip(start, lower, upper), axis=1),
                                   np.linalg.norm(end-np.clip(end, lower, upper), axis=1))
    enter, leave = np.zeros(len(lower)), np.ones(len(lower))
    possible = np.ones(len(lower), dtype=bool)
    for axis in range(2):
        if abs(direction[axis]) < 1.e-12:
            possible &= (start[axis] >= lower[:, axis]) & (start[axis] <= upper[:, axis])
        else:
            a = (lower[:, axis]-start[axis])/direction[axis]
            b = (upper[:, axis]-start[axis])/direction[axis]
            enter = np.maximum(enter, np.minimum(a, b))
            leave = np.minimum(leave, np.maximum(a, b))
    result = np.minimum(corner_distance, endpoint_distance)
    result[possible & (enter <= leave)] = 0.
    return result


def observed_clearance_escape(snapshot, start_xy, target_xy, radius_m, point_allowed=None):
    """Return endpoint clearances only for an entirely safe improving segment.

    This never reduces the physical radius. It can relax only the added safety
    margin/grid inflation for a dog whose current disk is already collision-free.
    Unknown cells, including previously travelled cells, are not accepted.
    """
    start, target = np.asarray(start_xy, dtype=float), np.asarray(target_xy, dtype=float)
    distance = float(np.linalg.norm(target-start))
    if distance < .02 or distance > .25+1.e-8:
        return None
    samples = np.linspace(start, target, max(3, int(math.ceil(distance/(snapshot.resolution_m/4.)))+1))
    free = snapshot.classification == FREE
    previous = None
    for point in samples:
        cell = snapshot.world_to_cell(point)
        if (cell is None or not free[cell]
                or (point_allowed is not None and not point_allowed(point))):
            return None
        if previous is not None and not traversable_line_of_sight(free, previous, cell):
            return None
        previous = cell
    occupied = np.argwhere(snapshot.classification == OCCUPIED)
    if not len(occupied):
        return None
    lower = np.column_stack((snapshot.origin_xy[0]+occupied[:, 1]*snapshot.resolution_m,
                             snapshot.origin_xy[1]+occupied[:, 0]*snapshot.resolution_m))
    upper = lower+snapshot.resolution_m
    offset = start-np.clip(start, lower, upper)
    first = np.linalg.norm(offset, axis=1)
    last = np.linalg.norm(target-np.clip(target, lower, upper), axis=1)
    initial, final = float(first.min()), float(last.min())
    if initial < radius_m-1.e-9 or final < initial+.02-1.e-9:
        return None
    minimum = _segment_square_distances(start, target, lower, upper)
    if np.any(minimum < radius_m-1.e-9):
        return None
    # Distance to a convex square is convex along a segment. A nonnegative
    # initial directional derivative proves that square's clearance never
    # decreases. Other squares must stay above the monotone group's final
    # minimum, so they never become the limiting obstacle anywhere en route.
    decreasing = np.sum(offset*(target-start), axis=1) < -1.e-10
    if np.all(decreasing) or np.any(minimum[decreasing] < np.min(last[~decreasing])-1.e-9):
        return None
    return initial, final
