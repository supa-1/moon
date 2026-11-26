# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Known-free-space graph search, frontier utility, and local path look-ahead."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from navi_intent_core.geometry import wrap_angle
from navi_intent_core.types import Pose2D

from .traversability import local_clearance_m
from .types import FrontierCluster, GridMapSnapshot, PlannerConfig


_NEIGHBORS = (
    (-1, -1, math.sqrt(2.0)),
    (-1, 0, 1.0),
    (-1, 1, math.sqrt(2.0)),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (1, -1, math.sqrt(2.0)),
    (1, 0, 1.0),
    (1, 1, math.sqrt(2.0)),
)


@dataclass(frozen=True)
class PlannedFrontier:
    cluster: FrontierCluster
    path_cells: np.ndarray
    path_length_m: float
    score: float


def dijkstra_grid(
    traversable: np.ndarray,
    start: tuple[int, int],
    resolution_m: float,
    cost_multiplier: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute least-cost known-free distance and predecessor grids.

    ``cost_multiplier`` is an optional finite value >= 1 for each traversable
    cell.  It changes route preference but never changes connectivity.
    """

    return _dijkstra_grid(traversable, start, resolution_m, cost_multiplier, True)


def dijkstra_distances(
    traversable: np.ndarray,
    start: tuple[int, int],
    resolution_m: float,
) -> np.ndarray:
    """Compute the exact unweighted distance field without a predecessor grid.

    Ledger refresh only needs reachability and distance.  Avoiding the unused
    two-channel predecessor allocation and thousands of parent writes keeps the
    search contract unchanged while reducing work on the planner hot path.
    """

    grid = _validated_grid(traversable, start, resolution_m)
    height, width = grid.shape
    allowed = grid.ravel(order="C").tobytes()
    count = height * width
    infinity = float("inf")
    flat = [infinity] * count
    origin = int(start[0]) * width + int(start[1])
    if not allowed[origin]:
        return np.asarray(flat, dtype=np.float64).reshape(grid.shape)
    flat[origin] = 0.0
    queue: list[tuple[float, int]] = [(0.0, origin)]
    diagonal = math.sqrt(2.0) * resolution_m

    push, pop = heapq.heappush, heapq.heappop
    while queue:
        distance, node = pop(queue)
        if distance > flat[node]:
            continue
        row, column = divmod(node, width)
        up = row > 0 and allowed[node-width]
        down = row+1 < height and allowed[node+width]
        left = column > 0 and allowed[node-1]
        right = column+1 < width and allowed[node+1]
        # Keep exactly the public search's predecessor order.  The ledger does
        # not retain parents, but equal-distance relaxation and floating-point
        # step construction remain identical to dijkstra_grid.
        if up and left and allowed[node-width-1]:
            neighbor, candidate = node-width-1, distance+diagonal
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if up:
            neighbor, candidate = node-width, distance+resolution_m
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if up and right and allowed[node-width+1]:
            neighbor, candidate = node-width+1, distance+diagonal
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if left:
            neighbor, candidate = node-1, distance+resolution_m
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if right:
            neighbor, candidate = node+1, distance+resolution_m
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if down and left and allowed[node+width-1]:
            neighbor, candidate = node+width-1, distance+diagonal
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if down:
            neighbor, candidate = node+width, distance+resolution_m
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
        if down and right and allowed[node+width+1]:
            neighbor, candidate = node+width+1, distance+diagonal
            if candidate+1.0e-12 < flat[neighbor]:
                flat[neighbor] = candidate
                push(queue, (candidate, neighbor))
    return np.asarray(flat, dtype=np.float64).reshape(grid.shape)


def _dijkstra_grid(
    traversable: np.ndarray,
    start: tuple[int, int],
    resolution_m: float,
    cost_multiplier: np.ndarray | None,
    keep_parents: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    grid = _validated_grid(traversable, start, resolution_m)
    if cost_multiplier is None:
        multiplier = None
    else:
        multiplier = np.asarray(cost_multiplier, dtype=np.float64)
        if multiplier.shape != grid.shape:
            raise ValueError("cost_multiplier shape must match the traversable grid")
        if not np.all(np.isfinite(multiplier[grid])) or np.any(multiplier[grid] < 1.0):
            raise ValueError(
                "cost_multiplier must be finite and at least one on traversable cells"
            )
    distances = np.full(grid.shape, np.inf, dtype=np.float64)
    parents = (np.full((*grid.shape, 2), -1, dtype=np.int32)
               if keep_parents else None)
    if not grid[start]:
        return distances, parents
    distances[start] = 0.0
    queue: list[tuple[float, int, int]] = [(0.0, int(start[0]), int(start[1]))]
    while queue:
        distance, row, column = heapq.heappop(queue)
        if distance > distances[row, column]:
            continue
        for neighbor_row, neighbor_column, step_cells in _valid_neighbors(grid, row, column):
            if multiplier is None:
                # Unit edge weights need neither a full-grid ones allocation
                # nor two NumPy scalar reads/addition for every graph edge.
                candidate = distance + step_cells * resolution_m
            else:
                step_multiplier = 0.5 * (
                    multiplier[row, column]
                    + multiplier[neighbor_row, neighbor_column]
                )
                candidate = distance + step_cells * resolution_m * step_multiplier
            if candidate + 1.0e-12 >= distances[neighbor_row, neighbor_column]:
                continue
            distances[neighbor_row, neighbor_column] = candidate
            if parents is not None:
                parents[neighbor_row, neighbor_column] = (row, column)
            heapq.heappush(queue, (candidate, neighbor_row, neighbor_column))
    return distances, parents


def path_clearance_cost_multiplier(
    traversable: np.ndarray,
    resolution_m: float,
    target_clearance_m: float,
    weight: float,
) -> np.ndarray:
    """Return a deterministic chamfer-distance soft path cost.

    Blocked/unknown cells and the planning-window boundary seed distance zero.
    Two linear passes approximate Euclidean clearance using cardinal and
    diagonal costs.  Traversable cells at or beyond ``target_clearance_m``
    keep multiplier 1; cells nearer the hard boundary receive a smooth
    quadratic penalty up to ``1 + weight``.  No cell is made impassable.
    """

    grid = np.asarray(traversable, dtype=bool)
    if grid.ndim != 2:
        raise ValueError("traversable grid must be two-dimensional")
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        raise ValueError("resolution_m must be positive and finite")
    if not math.isfinite(target_clearance_m) or target_clearance_m <= 0.0:
        raise ValueError("target_clearance_m must be positive and finite")
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("path clearance weight must be finite and non-negative")
    if weight == 0.0:
        return np.ones(grid.shape, dtype=np.float64)

    padded = np.pad(grid, 1, mode="constant", constant_values=False)
    distance_cells = np.where(padded, np.inf, 0.0)
    diagonal = math.sqrt(2.0)
    # Non-traversable cells already have their final zero distance. Iterate
    # only traversable cells, in the exact same row-major/reverse-row-major
    # order as the original two full-grid passes. A growing mostly unknown
    # global map must not make this Python loop visit every unknown cell.
    active_columns_by_row = [(row, np.flatnonzero(padded[row]).tolist())
        for row in np.flatnonzero(np.any(padded, axis=1)).tolist()]
    for row, active_columns in active_columns_by_row:
        for column in active_columns:
            distance_cells[row, column] = min(
                distance_cells[row, column],
                distance_cells[row - 1, column] + 1.0,
                distance_cells[row, column - 1] + 1.0,
                distance_cells[row - 1, column - 1] + diagonal,
                distance_cells[row - 1, column + 1] + diagonal,
            )
    for row, active_columns in reversed(active_columns_by_row):
        for column in reversed(active_columns):
            distance_cells[row, column] = min(
                distance_cells[row, column],
                distance_cells[row + 1, column] + 1.0,
                distance_cells[row, column + 1] + 1.0,
                distance_cells[row + 1, column + 1] + diagonal,
                distance_cells[row + 1, column - 1] + diagonal,
            )
    clearance_m = distance_cells[1:-1, 1:-1] * resolution_m
    deficit = np.clip(
        (target_clearance_m - clearance_m) / target_clearance_m,
        0.0,
        1.0,
    )
    multiplier = 1.0 + weight * deficit**2
    multiplier[~grid] = np.inf
    return multiplier


def astar_path(
    traversable: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    resolution_m: float,
) -> np.ndarray:
    """Return an A* path over known free cells, or an empty ``(0, 2)`` array."""

    grid = _validated_grid(traversable, start, resolution_m)
    goal = (int(goal[0]), int(goal[1]))
    if not (
        0 <= goal[0] < grid.shape[0]
        and 0 <= goal[1] < grid.shape[1]
        and grid[start]
        and grid[goal]
    ):
        return np.empty((0, 2), dtype=np.int32)
    cost = np.full(grid.shape, np.inf, dtype=np.float64)
    parents = np.full((*grid.shape, 2), -1, dtype=np.int32)
    cost[start] = 0.0
    queue: list[tuple[float, float, int, int]] = [
        (_heuristic(start, goal, resolution_m), 0.0, start[0], start[1])
    ]
    while queue:
        _, current_cost, row, column = heapq.heappop(queue)
        if current_cost > cost[row, column]:
            continue
        if (row, column) == goal:
            return reconstruct_path(parents, start, goal)
        for neighbor_row, neighbor_column, step_cells in _valid_neighbors(grid, row, column):
            candidate = current_cost + step_cells * resolution_m
            if candidate + 1.0e-12 >= cost[neighbor_row, neighbor_column]:
                continue
            cost[neighbor_row, neighbor_column] = candidate
            parents[neighbor_row, neighbor_column] = (row, column)
            priority = candidate + _heuristic(
                (neighbor_row, neighbor_column), goal, resolution_m
            )
            heapq.heappush(
                queue,
                (priority, candidate, neighbor_row, neighbor_column),
            )
    return np.empty((0, 2), dtype=np.int32)


def reconstruct_path(
    parents: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> np.ndarray:
    """Reconstruct a path from a predecessor grid returned by Dijkstra/A*."""

    start = (int(start[0]), int(start[1]))
    current = (int(goal[0]), int(goal[1]))
    if current != start and np.any(parents[current] < 0):
        return np.empty((0, 2), dtype=np.int32)
    reverse_path = [current]
    maximum_steps = parents.shape[0] * parents.shape[1]
    while current != start and len(reverse_path) <= maximum_steps:
        parent = parents[current]
        current = (int(parent[0]), int(parent[1]))
        if current[0] < 0:
            return np.empty((0, 2), dtype=np.int32)
        reverse_path.append(current)
    if current != start:
        raise RuntimeError("predecessor grid contains a cycle")
    reverse_path.reverse()
    return np.asarray(reverse_path, dtype=np.int32)


def select_frontier(
    snapshot: GridMapSnapshot,
    traversable: np.ndarray,
    pose: Pose2D,
    start_cell: tuple[int, int],
    clusters: list[FrontierCluster],
    config: PlannerConfig,
    *,
    preferred_frontier_xy: tuple[float, float] | None = None,
    heading_reference_yaw: float | None = None,
) -> PlannedFrontier | None:
    """Choose a reachable frontier without a supplied goal.

    When ``preferred_frontier_xy`` still matches a reachable cluster, retain it
    unless a challenger improves utility by more than the configured switching
    margin.  This mission-local hysteresis prevents harmless map updates from
    repeatedly reversing the local controller's PointGoal.
    """

    heading_yaw = (
        float(pose.yaw)
        if heading_reference_yaw is None
        else float(heading_reference_yaw)
    )
    if not math.isfinite(heading_yaw):
        raise ValueError("heading_reference_yaw must be finite when supplied")
    path_cost_multiplier = path_clearance_cost_multiplier(
        traversable,
        snapshot.resolution_m,
        config.path_clearance_target_m,
        config.path_clearance_weight,
    )
    distances, parents = dijkstra_grid(
        traversable,
        start_cell,
        snapshot.resolution_m,
        path_cost_multiplier,
    )
    candidates: list[PlannedFrontier] = []
    route_errors = {}
    for cluster in clusters:
        representative = cluster.representative_cell
        path_cost = float(distances[representative])
        if not math.isfinite(path_cost):
            continue
        path = reconstruct_path(parents, start_cell, representative)
        if path.size == 0:
            continue
        if config.minimum_waypoint_distance_m > 0.0 or config.prefer_forward_routes:
            # Discard only this candidate when its endpoint or LOS-shortened
            # lookahead cannot produce progress.  Other reachable frontiers
            # still take part in the normal utility/hysteresis selection.
            waypoint = traversable_lookahead_waypoint(
                snapshot,
                traversable,
                path,
                config.waypoint_lookahead_m,
                robot_xy=(pose.x, pose.y),
                minimum_distance_m=config.minimum_waypoint_distance_m,
            )
            if waypoint is None:
                continue
        path_length = float(
            np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            * snapshot.resolution_m
        )
        representative_xy = snapshot.cell_to_world(representative)
        bearing = math.atan2(representative_xy[1] - pose.y, representative_xy[0] - pose.x)
        heading_error = abs(float(wrap_angle(bearing - heading_yaw)))
        if config.prefer_forward_routes:
            # Judge the direction we can actually walk next, not a distant
            # frontier's straight-line bearing through a cave wall.
            local_bearing = math.atan2(waypoint[1] - pose.y, waypoint[0] - pose.x)
            heading_error = abs(float(wrap_angle(local_bearing - heading_yaw)))
            route_errors[id(cluster)] = heading_error
        clearance = local_clearance_m(
            traversable,
            representative,
            snapshot.resolution_m,
        )
        information_area = cluster.information_gain_cells * snapshot.resolution_m**2
        score = (
            config.information_weight * math.log1p(information_area)
            - config.distance_weight * path_cost
            + config.clearance_weight * clearance
            - config.heading_weight * heading_error
        )
        candidates.append(
            PlannedFrontier(
                cluster=cluster,
                path_cells=path,
                path_length_m=path_length,
                score=float(score),
            )
        )
    if not candidates:
        return None
    if config.prefer_forward_routes:
        forward = [c for c in candidates if route_errors[id(c.cluster)] <= math.pi / 2 + 1.e-9]
        if forward:
            # Stay with a reachable forward branch despite changes in unknown
            # area scores. Never retain a rear route over a forward alternative.
            if preferred_frontier_xy is not None:
                preferred = np.asarray(preferred_frontier_xy, dtype=np.float64)
                if preferred.shape != (2,) or not np.all(np.isfinite(preferred)):
                    raise ValueError("preferred_frontier_xy must be a finite two-vector")
                matches = [(math.hypot(c.cluster.centroid_xy[0] - preferred[0],
                                       c.cluster.centroid_xy[1] - preferred[1]), c)
                           for c in forward]
                matches = [(d, c) for d, c in matches if d <= config.active_frontier_match_radius_m]
                if matches:
                    return min(matches, key=lambda pair: (pair[0], -pair[1].score,
                               pair[1].path_length_m, pair[1].cluster.identifier))[1]
            candidates = forward
        # Similar turns compete by utility; much larger turns cannot win
        # merely because their frontier borders more unknown map cells.
        least_turn = min(route_errors[id(c.cluster)] for c in candidates)
        limit = least_turn + math.radians(config.forward_route_slack_deg)
        candidates = [c for c in candidates if route_errors[id(c.cluster)] <= limit + 1.e-9]
    # The explicit tie-breakers make repeated runs byte-for-byte deterministic.
    best = min(
        candidates,
        key=lambda candidate: (
            -candidate.score,
            candidate.path_length_m,
            candidate.cluster.identifier,
        ),
    )
    if preferred_frontier_xy is None:
        return best
    preferred = np.asarray(preferred_frontier_xy, dtype=np.float64)
    if preferred.shape != (2,) or not np.all(np.isfinite(preferred)):
        raise ValueError("preferred_frontier_xy must be a finite two-vector")
    matching = [
        candidate
        for candidate in candidates
        if math.hypot(
            candidate.cluster.centroid_xy[0] - float(preferred[0]),
            candidate.cluster.centroid_xy[1] - float(preferred[1]),
        )
        <= config.active_frontier_match_radius_m
    ]
    if not matching:
        return best
    incumbent = min(
        matching,
        key=lambda candidate: (
            math.hypot(
                candidate.cluster.centroid_xy[0] - float(preferred[0]),
                candidate.cluster.centroid_xy[1] - float(preferred[1]),
            ),
            -candidate.score,
            candidate.path_length_m,
            candidate.cluster.identifier,
        ),
    )
    if best is incumbent:
        return incumbent
    if best.score > incumbent.score + config.frontier_switch_score_margin:
        return best
    return incumbent


def path_to_world(snapshot: GridMapSnapshot, path_cells: np.ndarray) -> np.ndarray:
    cells = np.asarray(path_cells)
    if cells.ndim != 2 or cells.shape[1:] != (2,):
        raise ValueError("path_cells must have shape (N, 2)")
    if cells.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray([snapshot.cell_to_world(cell) for cell in cells], dtype=np.float64)


def lookahead_waypoint(path_xy: np.ndarray, lookahead_m: float) -> tuple[float, float] | None:
    """Select the first path point at the requested arc length, or the endpoint."""

    path = np.asarray(path_xy, dtype=np.float64)
    if path.ndim != 2 or path.shape[1:] != (2,):
        raise ValueError("path_xy must have shape (N, 2)")
    if not math.isfinite(lookahead_m) or lookahead_m <= 0.0:
        raise ValueError("lookahead_m must be positive and finite")
    if path.shape[0] == 0:
        return None
    if not np.all(np.isfinite(path)):
        raise ValueError("path_xy must be finite")
    if path.shape[0] == 1:
        return float(path[0, 0]), float(path[0, 1])
    cumulative = np.concatenate(
        ([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    )
    index = int(np.searchsorted(cumulative, lookahead_m, side="left"))
    index = min(index, path.shape[0] - 1)
    return float(path[index, 0]), float(path[index, 1])


def supercover_line_cells(
    start: tuple[int, int],
    end: tuple[int, int],
) -> tuple[tuple[int, int], ...]:
    """Return every grid cell touched by a center-to-center line segment.

    At an exact grid-corner crossing both cardinal side cells are included.
    This conservative convention matches the graph search's no-corner-cutting
    rule and keeps a PointGoal chord from squeezing diagonally between blocks.
    """

    start_row, start_column = int(start[0]), int(start[1])
    end_row, end_column = int(end[0]), int(end[1])
    row_step = 1 if end_row > start_row else -1 if end_row < start_row else 0
    column_step = 1 if end_column > start_column else -1 if end_column < start_column else 0
    row_count = abs(end_row - start_row)
    column_count = abs(end_column - start_column)
    row = start_row
    column = start_column
    row_crossings = 0
    column_crossings = 0
    cells: list[tuple[int, int]] = [(row, column)]
    while row_crossings < row_count or column_crossings < column_count:
        if column_crossings >= column_count:
            comparison = 1
        elif row_crossings >= row_count:
            comparison = -1
        else:
            next_column_numerator = (2 * column_crossings + 1) * row_count
            next_row_numerator = (2 * row_crossings + 1) * column_count
            comparison = next_column_numerator - next_row_numerator
        if comparison < 0:
            column += column_step
            column_crossings += 1
            cells.append((row, column))
        elif comparison > 0:
            row += row_step
            row_crossings += 1
            cells.append((row, column))
        else:
            # The ray touches a corner.  Include both side cells before the
            # diagonal cell so either occupied side blocks the shortcut.
            cells.append((row, column + column_step))
            cells.append((row + row_step, column))
            row += row_step
            column += column_step
            row_crossings += 1
            column_crossings += 1
            cells.append((row, column))
    return tuple(cells)


def traversable_line_of_sight(
    traversable: np.ndarray,
    start: tuple[int, int],
    end: tuple[int, int],
) -> bool:
    """Return whether a grid segment lies wholly in known traversable cells."""

    grid = np.asarray(traversable, dtype=bool)
    if grid.ndim != 2:
        raise ValueError("traversable grid must be two-dimensional")
    return all(
        0 <= row < grid.shape[0]
        and 0 <= column < grid.shape[1]
        and grid[row, column]
        for row, column in supercover_line_cells(start, end)
    )


def traversable_lookahead_waypoint(
    snapshot: GridMapSnapshot,
    traversable: np.ndarray,
    path_cells: np.ndarray,
    lookahead_m: float,
    *,
    robot_xy: tuple[float, float] | None = None,
    minimum_distance_m: float = 0.0,
) -> tuple[float, float] | None:
    """Choose the farthest requested path point with known-free direct LOS.

    A path can bend around an obstacle while its Euclidean chord cuts straight
    through it.  PointGoal locomotion follows that chord, so candidates are
    checked from farthest to nearest and shortened along the A* path until the
    complete supercover is traversable.  An optional minimum distance rejects
    near waypoints using the actual robot position.  It never extends a chord
    through unknown or obstructed cells to satisfy the requested distance.
    """

    if not math.isfinite(minimum_distance_m) or minimum_distance_m < 0.0:
        raise ValueError("minimum_distance_m must be finite and non-negative")
    if robot_xy is not None:
        position = np.asarray(robot_xy, dtype=np.float64)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("robot_xy must be a finite two-vector")
    elif minimum_distance_m > 0.0:
        raise ValueError("robot_xy is required for a positive minimum distance")
    else:
        position = None

    def enough_progress(point: np.ndarray) -> bool:
        return bool(
            minimum_distance_m == 0.0
            or np.linalg.norm(point - position) >= minimum_distance_m
        )

    cells = np.asarray(path_cells)
    if cells.ndim != 2 or cells.shape[1:] != (2,):
        raise ValueError("path_cells must have shape (N, 2)")
    if cells.shape[0] == 0:
        return None
    grid = np.asarray(traversable, dtype=bool)
    if grid.shape != snapshot.shape:
        raise ValueError("traversable mask shape must match the occupancy grid")
    path_xy = path_to_world(snapshot, cells)
    # Reuse the public validation and arc-length semantics.
    requested = lookahead_waypoint(path_xy, lookahead_m)
    assert requested is not None
    requested_index = next(
        index
        for index, point in enumerate(path_xy)
        if float(point[0]) == requested[0] and float(point[1]) == requested[1]
    )
    start = (int(cells[0, 0]), int(cells[0, 1]))
    for index in range(requested_index, 0, -1):
        candidate = (int(cells[index, 0]), int(cells[index, 1]))
        if enough_progress(path_xy[index]) and traversable_line_of_sight(grid, start, candidate):
            return float(path_xy[index, 0]), float(path_xy[index, 1])
    if not enough_progress(path_xy[0]) or not traversable_line_of_sight(grid, start, start):
        return None
    return float(path_xy[0, 0]), float(path_xy[0, 1])


def _validated_grid(
    traversable: np.ndarray,
    start: tuple[int, int],
    resolution_m: float,
) -> np.ndarray:
    grid = np.asarray(traversable, dtype=bool)
    if grid.ndim != 2:
        raise ValueError("traversable grid must be two-dimensional")
    if not math.isfinite(resolution_m) or resolution_m <= 0.0:
        raise ValueError("resolution_m must be positive and finite")
    if not (0 <= start[0] < grid.shape[0] and 0 <= start[1] < grid.shape[1]):
        raise ValueError("search start lies outside the grid")
    return grid


def _valid_neighbors(
    grid: np.ndarray,
    row: int,
    column: int,
):
    # Each cardinal cell participates in its own edge and two diagonal tests.
    # Evaluate it once, then reuse it. Yield in exactly the original row-major
    # order so equally costly Dijkstra/A* paths retain their predecessor ties.
    up = row > 0 and grid[row-1, column]
    down = row+1 < grid.shape[0] and grid[row+1, column]
    left = column > 0 and grid[row, column-1]
    right = column+1 < grid.shape[1] and grid[row, column+1]
    diagonal = _NEIGHBORS[0][2]
    if up and left and grid[row-1, column-1]:
        yield row-1, column-1, diagonal
    if up:
        yield row-1, column, 1.
    if up and right and grid[row-1, column+1]:
        yield row-1, column+1, diagonal
    if left:
        yield row, column-1, 1.
    if right:
        yield row, column+1, 1.
    if down and left and grid[row+1, column-1]:
        yield row+1, column-1, diagonal
    if down:
        yield row+1, column, 1.
    if down and right and grid[row+1, column+1]:
        yield row+1, column+1, diagonal


def _heuristic(
    cell: tuple[int, int],
    goal: tuple[int, int],
    resolution_m: float,
) -> float:
    return math.hypot(goal[0] - cell[0], goal[1] - cell[1]) * resolution_m


__all__ = [
    "PlannedFrontier",
    "astar_path",
    "dijkstra_grid",
    "dijkstra_distances",
    "lookahead_waypoint",
    "path_clearance_cost_multiplier",
    "path_to_world",
    "reconstruct_path",
    "select_frontier",
    "supercover_line_cells",
    "traversable_line_of_sight",
    "traversable_lookahead_waypoint",
]
