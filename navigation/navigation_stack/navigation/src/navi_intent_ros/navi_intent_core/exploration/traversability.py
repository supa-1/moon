# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Footprint-aware traversability layers derived from occupancy snapshots."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .types import FREE, OCCUPIED, GridMapSnapshot, TraversabilityConfig


_NEIGHBORS_8 = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


def inflate_occupied(snapshot: GridMapSnapshot, config: TraversabilityConfig) -> np.ndarray:
    """Return occupied cells dilated by the circular robot footprint."""

    occupied = snapshot.classification == OCCUPIED
    # Occupied values represent square cells, not point obstacles. Include
    # their half-diagonal so diagonal routes cannot shave a cell corner.
    radius_m = (config.robot_radius_m + config.safety_margin_m
                + snapshot.resolution_m / math.sqrt(2.0))
    radius_cells = int(math.ceil(radius_m / snapshot.resolution_m))
    if radius_cells == 0 or not np.any(occupied):
        return occupied.copy()
    inflated = np.zeros_like(occupied)
    height, width = occupied.shape
    # Empty expansion padding cannot contribute to dilation. Keep the output
    # shape, kernel and world cells unchanged, but OR only source rectangles
    # which can actually contain occupied cells (including disconnected walls).
    active_rows = np.flatnonzero(np.any(occupied, axis=1))
    active_columns = np.flatnonzero(np.any(occupied, axis=0))
    occupied_row_start, occupied_row_stop = int(active_rows[0]), int(active_rows[-1])+1
    occupied_column_start, occupied_column_stop = int(active_columns[0]), int(active_columns[-1])+1
    for delta_row in range(-radius_cells, radius_cells + 1):
        for delta_column in range(-radius_cells, radius_cells + 1):
            if math.hypot(delta_row, delta_column) * snapshot.resolution_m > radius_m + 1.0e-12:
                continue
            source_row_start = max(occupied_row_start, -delta_row)
            source_row_stop = min(occupied_row_stop, height - delta_row)
            source_column_start = max(occupied_column_start, -delta_column)
            source_column_stop = min(occupied_column_stop, width - delta_column)
            if source_row_start >= source_row_stop or source_column_start >= source_column_stop:
                continue
            target_row_start = source_row_start + delta_row
            target_row_stop = source_row_stop + delta_row
            target_column_start = source_column_start + delta_column
            target_column_stop = source_column_stop + delta_column
            inflated[
                target_row_start:target_row_stop,
                target_column_start:target_column_stop,
            ] |= occupied[
                source_row_start:source_row_stop,
                source_column_start:source_column_stop,
            ]
    return inflated


def traversable_mask(snapshot: GridMapSnapshot, config: TraversabilityConfig) -> np.ndarray:
    """Known free cells after obstacle inflation; unknown is never traversable."""

    return (snapshot.classification == FREE) & ~inflate_occupied(snapshot, config)


def reachable_mask(traversable: np.ndarray, start: tuple[int, int]) -> np.ndarray:
    """Return the 8-connected free component containing ``start``.

    A diagonal transition is allowed only when both adjacent cardinal cells are
    traversable, which prevents paths from cutting between touching obstacles.
    """

    grid = np.asarray(traversable, dtype=bool)
    if grid.ndim != 2:
        raise ValueError("traversable mask must be two-dimensional")
    row, column = int(start[0]), int(start[1])
    if not (0 <= row < grid.shape[0] and 0 <= column < grid.shape[1]):
        raise ValueError("reachability start lies outside the grid")
    reached = np.zeros_like(grid)
    if not grid[row, column]:
        return reached
    reached[row, column] = True
    queue: deque[tuple[int, int]] = deque([(row, column)])
    while queue:
        current_row, current_column = queue.popleft()
        for delta_row, delta_column in _NEIGHBORS_8:
            neighbor_row = current_row + delta_row
            neighbor_column = current_column + delta_column
            if not (
                0 <= neighbor_row < grid.shape[0]
                and 0 <= neighbor_column < grid.shape[1]
                and grid[neighbor_row, neighbor_column]
                and not reached[neighbor_row, neighbor_column]
            ):
                continue
            if delta_row != 0 and delta_column != 0:
                if not (
                    grid[current_row + delta_row, current_column]
                    and grid[current_row, current_column + delta_column]
                ):
                    continue
            reached[neighbor_row, neighbor_column] = True
            queue.append((neighbor_row, neighbor_column))
    return reached


def local_clearance_m(
    traversable: np.ndarray,
    cell: tuple[int, int],
    resolution_m: float,
    maximum_m: float = 3.0,
) -> float:
    """Conservative distance from a cell to the nearest non-traversable cell."""

    grid = np.asarray(traversable, dtype=bool)
    row, column = int(cell[0]), int(cell[1])
    if not (0 <= row < grid.shape[0] and 0 <= column < grid.shape[1]) or not grid[row, column]:
        return 0.0
    radius = int(math.ceil(maximum_m / resolution_m))
    best = maximum_m
    row_start, column_start = max(0, row-radius), max(0, column-radius)
    row_stop = min(grid.shape[0], row+radius+1)
    column_stop = min(grid.shape[1], column+radius+1)
    # The old nested Python loop took hypot for every blocked cell in this
    # window. Integer squared distance has exactly the same minimum ordering.
    # Keep the final math.hypot and multiplication unchanged (not a new EDT or
    # approximate metric), including the fixed-map boundary below.
    if row_stop > row_start and column_stop > column_start:
        blocked_rows, blocked_columns = np.nonzero(
            ~grid[row_start:row_stop, column_start:column_stop])
        if blocked_rows.size:
            dy = blocked_rows + (row_start-row)
            dx = blocked_columns + (column_start-column)
            nearest = int(np.argmin(dy*dy + dx*dx))
            best = min(best, math.hypot(int(dy[nearest]), int(dx[nearest])) * resolution_m)
    # Treat the fixed map boundary as non-traversable even if no blocked cell
    # appeared inside the clipped search window.
    boundary_cells = min(row + 1, column + 1, grid.shape[0] - row, grid.shape[1] - column)
    return float(min(best, boundary_cells * resolution_m, maximum_m))


__all__ = [
    "inflate_occupied",
    "local_clearance_m",
    "reachable_mask",
    "traversable_mask",
]
