"""One current-map summary of every shortest route's last departure from home.

The ledger already computes unweighted Dijkstra distances. Reusing those
distances avoids a separate A* for every possible entrance-side frontier.
Equal-length alternatives are deliberately combined: a mixed departure keeps
the branch eligible instead of letting an arbitrary predecessor tie erase it.
This module retains no map, pose, or classification across calls.
"""
import math

import numpy as np


NO_HOME_DEPARTURE = 1
NONREAR_DEPARTURE = 2
REAR_DEPARTURE = 4
UNCERTAIN_DEPARTURE = 8

_NEIGHBORS = ((-1, -1), (-1, 0), (-1, 1), (0, -1),
              (0, 1), (1, -1), (1, 0), (1, 1))


def shortest_path_departure_flags(snapshot, mask, distances, start, home_xy, initial_yaw):
    """Return uint8 flags; ONLY ``flags[goal] == REAR_DEPARTURE`` excludes it.

    Inputs must describe the same current unweighted graph. Distances and the
    caller's Dijkstra predecessor ties are never changed. Each equal-shortest
    predecessor contributes its last-home-exit flags. A path avoiding home,
    a nonrear departure, or incomplete predecessor evidence prevents exclusion.
    Work is bounded by eight vectorized edge checks plus one distance-sorted
    pass over reachable cells; no per-goal search or persistent cache exists.
    """
    grid = np.asarray(mask, dtype=bool)
    costs = np.asarray(distances, dtype=np.float64)
    resolution = snapshot.resolution_m
    if (grid.ndim != 2 or grid.shape != costs.shape or grid.shape != snapshot.shape
            or not math.isfinite(resolution) or resolution <= 0.
            or not all(math.isfinite(v) for v in (*home_xy, initial_yaw))):
        raise ValueError('invalid entrance departure graph or geometry')
    height, width = grid.shape
    start_row, start_column = map(int, start)
    if not (0 <= start_row < height and 0 <= start_column < width):
        raise ValueError('entrance departure start lies outside the graph')
    result = np.zeros(grid.shape, dtype=np.uint8)
    if not grid[start_row, start_column]:
        return result
    reachable = grid & np.isfinite(costs) & (costs >= 0.)
    rows, columns = np.nonzero(reachable)
    nodes = rows*width+columns
    node_costs = costs[rows, columns]
    # A malformed or stale distance field must not become exclusion evidence.
    if costs[start_row, start_column] != 0.:
        result[reachable] = UNCERTAIN_DEPARTURE
        return result
    predecessors = np.zeros(len(nodes), dtype=np.uint8)
    for bit, (dy, dx) in enumerate(_NEIGHBORS):
        nr, nc = rows+dy, columns+dx
        candidates = np.flatnonzero((nr >= 0) & (nr < height) & (nc >= 0) & (nc < width))
        if not len(candidates):
            continue
        r, c, r0, c0 = nr[candidates], nc[candidates], rows[candidates], columns[candidates]
        connected = grid[r, c]
        if dx and dy:
            connected &= grid[r0+dy, c0] & grid[r0, c0+dx]
        step = resolution*(math.sqrt(2.) if dx and dy else 1.)
        previous = costs[r, c]
        current = node_costs[candidates]
        # Include near-equal alternatives conservatively. This exceeds the
        # search's 1e-12 relaxation tie only by floating arithmetic tolerance;
        # it can retain an extra route, never discard a nonrear shortest route.
        tolerance = 1.e-10*np.maximum(1., np.abs(current))
        equal_shortest = (np.isfinite(previous) & (previous >= 0.) & (previous < current)
                          & (np.abs(previous+step-current) <= tolerance))
        predecessors[candidates[connected & equal_shortest]] |= 1 << bit

    # Preserve original-grid coordinate arithmetic for ObservedMapSnapshot
    # crops, including the exact half-metre home-boundary expression.
    # Preserve cell_to_world's exact arithmetic without thousands of Python
    # method calls. Observed-map crops deliberately retain source-grid indices.
    if hasattr(snapshot, 'source_origin_xy'):
        origin_x, origin_y = snapshot.source_origin_xy
        offset_row, offset_column = snapshot.source_offset_rc
    else:
        origin_x, origin_y = snapshot.origin_xy
        offset_row = offset_column = 0
    xs = origin_x+(columns+offset_column+.5)*resolution
    ys = origin_y+(rows+offset_row+.5)*resolution
    home_x, home_y = map(float, home_xy)
    near_home = np.zeros(grid.size, dtype=bool)
    near_home[nodes] = np.hypot(xs-home_x, ys-home_y) <= .5
    near = near_home.tobytes()
    flags = bytearray(grid.size)
    start_node = start_row*width+start_column
    flags[start_node] = NO_HOME_DEPARTURE
    offsets = tuple(dy*width+dx for dy, dx in _NEIGHBORS)
    for index in np.argsort(node_costs, kind='stable').tolist():
        node = int(nodes[index])
        if node == start_node:
            continue
        bits = int(predecessors[index])
        if not bits:
            flags[node] = UNCERTAIN_DEPARTURE
            continue
        combined = 0
        departure = None
        for bit, offset in enumerate(offsets):
            if bits & (1 << bit):
                parent = node+offset
                if near[node]:
                    combined |= NO_HOME_DEPARTURE | (flags[parent] & UNCERTAIN_DEPARTURE)
                elif near[parent]:
                    if departure is None:
                        yaw = math.atan2(float(ys[index]-home_y),
                                         float(xs[index]-home_x))-initial_yaw
                        error = math.atan2(math.sin(yaw), math.cos(yaw))
                        departure = (REAR_DEPARTURE if abs(error) >= math.radians(120.)
                                     else NONREAR_DEPARTURE)
                    combined |= departure | (flags[parent] & UNCERTAIN_DEPARTURE)
                else:
                    combined |= flags[parent] or UNCERTAIN_DEPARTURE
        flags[node] = combined or UNCERTAIN_DEPARTURE
    return np.frombuffer(flags, dtype=np.uint8).reshape(grid.shape)
