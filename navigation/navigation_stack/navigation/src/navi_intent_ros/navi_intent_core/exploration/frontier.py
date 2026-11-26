# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Reachable free/unknown frontier extraction and deterministic clustering."""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from .traversability import local_clearance_m
from .types import UNKNOWN, FrontierCluster, FrontierConfig, GridMapSnapshot


_CARDINAL = ((-1, 0), (0, -1), (0, 1), (1, 0))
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


def frontier_mask(snapshot: GridMapSnapshot, reachable: np.ndarray) -> np.ndarray:
    """Return reachable free cells with at least one unknown cardinal neighbor."""

    reachable_array = np.asarray(reachable, dtype=bool)
    if reachable_array.shape != snapshot.shape:
        raise ValueError("reachable mask shape must match the occupancy grid")
    unknown = snapshot.classification == UNKNOWN
    adjacent_unknown = np.zeros_like(unknown)
    adjacent_unknown[1:, :] |= unknown[:-1, :]
    adjacent_unknown[:-1, :] |= unknown[1:, :]
    adjacent_unknown[:, 1:] |= unknown[:, :-1]
    adjacent_unknown[:, :-1] |= unknown[:, 1:]
    return reachable_array & adjacent_unknown


def extract_frontier_clusters(
    snapshot: GridMapSnapshot,
    reachable: np.ndarray,
    traversable: np.ndarray,
    config: FrontierConfig,
    *,
    precomputed_frontier_mask: np.ndarray | None = None,
) -> list[FrontierCluster]:
    """Cluster reachable frontiers with deterministic row-major identifiers.

    A caller that already needs the frontier mask may pass that exact array to
    avoid rebuilding it.  Omitting it retains the original API and behavior.
    """

    traversable_array = np.asarray(traversable, dtype=bool)
    if traversable_array.shape != snapshot.shape:
        raise ValueError("traversable mask shape must match the occupancy grid")
    if precomputed_frontier_mask is None:
        mask = frontier_mask(snapshot, reachable)
    else:
        mask = np.asarray(precomputed_frontier_mask, dtype=bool)
        if mask.shape != snapshot.shape:
            raise ValueError("precomputed frontier mask shape must match the occupancy grid")
    visited = np.zeros_like(mask)
    clusters: list[FrontierCluster] = []
    next_identifier = 0
    for seed_row, seed_column in np.argwhere(mask):
        seed = (int(seed_row), int(seed_column))
        if visited[seed]:
            continue
        queue: deque[tuple[int, int]] = deque([seed])
        visited[seed] = True
        cells: list[tuple[int, int]] = []
        while queue:
            cell = queue.popleft()
            cells.append(cell)
            for delta_row, delta_column in _NEIGHBORS_8:
                neighbor = (cell[0] + delta_row, cell[1] + delta_column)
                if not (
                    0 <= neighbor[0] < mask.shape[0]
                    and 0 <= neighbor[1] < mask.shape[1]
                    and mask[neighbor]
                    and not visited[neighbor]
                ):
                    continue
                visited[neighbor] = True
                queue.append(neighbor)
        identifier = next_identifier
        next_identifier += 1
        if len(cells) < config.min_cluster_cells:
            continue
        cell_array = np.asarray(cells, dtype=np.int32)
        # A lossless observed-region crop retains the original integer frame
        # for centroid arithmetic. Subtracting a fractional centroid after a
        # large integer translation can otherwise perturb exact tie ordering.
        source_offset = getattr(snapshot, 'source_offset_rc', (0, 0))
        centroid_cell = (cell_array + np.asarray(source_offset)).astype(np.float64).mean(axis=0)
        # Distance to the centroid is the primary sort key.  The previous tuple
        # key evaluated ``local_clearance_m`` for every frontier cell even
        # though clearance can only affect an exact distance tie.  Large,
        # ragged scan frontiers therefore caused multi-second 10 Hz stalls.
        # Preselect the nearest-distance tie set first; this preserves the
        # deterministic ordering exactly while evaluating clearance for only
        # the usual one-to-four candidates.
        squared_distances = [
            (cell[0] + source_offset[0] - centroid_cell[0]) ** 2
            + (cell[1] + source_offset[1] - centroid_cell[1]) ** 2
            for cell in cells
        ]
        nearest_squared_distance = min(squared_distances)
        nearest_cells = [
            cell
            for cell, squared_distance in zip(cells, squared_distances, strict=True)
            if squared_distance == nearest_squared_distance
        ]
        representative = min(
            nearest_cells,
            key=lambda cell: (
                -local_clearance_m(
                    traversable_array,
                    cell,
                    snapshot.resolution_m,
                    maximum_m=config.information_radius_m,
                ),
                cell[0],
                cell[1],
            ),
        )
        centroid_xy_values = np.asarray(
            [snapshot.cell_to_world(cell) for cell in cells], dtype=np.float64
        ).mean(axis=0)
        information_gain = _information_gain_cells(
            snapshot,
            centroid_cell,
            config.information_radius_m,
        )
        extents = cell_array.max(axis=0) - cell_array.min(axis=0)
        span_m = float(math.hypot(float(extents[0]), float(extents[1])) * snapshot.resolution_m)
        clusters.append(
            FrontierCluster(
                identifier=identifier,
                cells=cell_array,
                representative_cell=representative,
                centroid_xy=(float(centroid_xy_values[0]), float(centroid_xy_values[1])),
                information_gain_cells=information_gain,
                span_m=span_m,
            )
        )
    return clusters


def _information_gain_cells(
    snapshot: GridMapSnapshot,
    centroid_cell: np.ndarray,
    radius_m: float,
) -> int:
    radius_cells = radius_m / snapshot.resolution_m
    offset_row, offset_column = getattr(snapshot, 'source_offset_rc', (0, 0))
    row_min = max(offset_row, int(math.floor(float(centroid_cell[0] - radius_cells))))
    row_max = min(offset_row+snapshot.shape[0] - 1, int(math.ceil(float(centroid_cell[0] + radius_cells))))
    column_min = max(offset_column, int(math.floor(float(centroid_cell[1] - radius_cells))))
    column_max = min(
        offset_column+snapshot.shape[1] - 1,
        int(math.ceil(float(centroid_cell[1] + radius_cells))),
    )
    rows, columns = np.ogrid[row_min : row_max + 1, column_min : column_max + 1]
    disk = (rows - centroid_cell[0]) ** 2 + (columns - centroid_cell[1]) ** 2 <= radius_cells**2
    unknown = snapshot.classification[
        row_min-offset_row : row_max-offset_row + 1,
        column_min-offset_column : column_max-offset_column + 1,
    ] == UNKNOWN
    return int(np.count_nonzero(disk & unknown))


__all__ = ["extract_frontier_clusters", "frontier_mask"]
