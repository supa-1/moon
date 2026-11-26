# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Robot-centred, bounded snapshots for local frontier planning."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .traversability import traversable_mask
from .types import FREE, UNKNOWN, GridMapSnapshot, TraversabilityConfig


@dataclass(frozen=True)
class _WindowBounds:
    row_start: int
    row_stop: int
    column_start: int
    column_stop: int


def crop_planning_window(
    snapshot: GridMapSnapshot,
    center_xy: tuple[float, float],
    size_m: float,
) -> GridMapSnapshot:
    """Crop a square planning snapshot and expose its edge as unknown horizon.

    The returned arrays are independent, read-only copies.  Cell centres retain
    their original world coordinates, while the outermost cell ring is reset to
    unknown so already mapped free space at the rolling-window edge remains a
    valid exploration frontier.
    """

    bounds = _window_bounds(snapshot, center_xy, size_m)
    return _slice_snapshot(snapshot, bounds, unknown_border=True)


def bounded_planning_layers(
    snapshot: GridMapSnapshot,
    center_xy: tuple[float, float],
    size_m: float,
    traversability_config: TraversabilityConfig,
) -> tuple[GridMapSnapshot, np.ndarray]:
    """Return a bounded snapshot and footprint-safe traversability mask.

    Obstacle inflation is evaluated on a small halo around the requested
    planning window before being sliced back to the window.  Thus an occupied
    cell immediately outside the rolling horizon still blocks unsafe interior
    cells, without running inflation over the full global map.
    """

    bounds = _window_bounds(snapshot, center_xy, size_m)
    planning_snapshot = _slice_snapshot(snapshot, bounds, unknown_border=True)
    inflation_radius_m = (
        traversability_config.robot_radius_m
        + traversability_config.safety_margin_m
    )
    halo_cells = int(math.ceil(inflation_radius_m / snapshot.resolution_m))
    halo_bounds = _WindowBounds(
        row_start=max(0, bounds.row_start - halo_cells),
        row_stop=min(snapshot.shape[0], bounds.row_stop + halo_cells),
        column_start=max(0, bounds.column_start - halo_cells),
        column_stop=min(snapshot.shape[1], bounds.column_stop + halo_cells),
    )
    halo_snapshot = _slice_snapshot(snapshot, halo_bounds, unknown_border=False)
    halo_traversable = traversable_mask(halo_snapshot, traversability_config)
    row_offset = bounds.row_start - halo_bounds.row_start
    column_offset = bounds.column_start - halo_bounds.column_start
    height, width = planning_snapshot.shape
    planning_traversable = halo_traversable[
        row_offset : row_offset + height,
        column_offset : column_offset + width,
    ].copy()
    # The artificial horizon itself is never traversable, even if the matching
    # global-map cells were known free in the unmodified halo snapshot.
    planning_traversable &= planning_snapshot.classification == FREE
    return planning_snapshot, planning_traversable


def _window_bounds(
    snapshot: GridMapSnapshot,
    center_xy: tuple[float, float],
    size_m: float,
) -> _WindowBounds:
    _validate_snapshot(snapshot)
    if not math.isfinite(size_m) or size_m <= 0.0:
        raise ValueError("planning-window size must be positive and finite")
    maximum_cells = int(math.floor(size_m / snapshot.resolution_m + 1.0e-12))
    if maximum_cells < 3:
        raise ValueError("planning window must span at least three cells")
    center_cell = snapshot.world_to_cell(center_xy)
    if center_cell is None:
        raise ValueError("planning-window centre lies outside the snapshot")
    height = min(snapshot.shape[0], maximum_cells)
    width = min(snapshot.shape[1], maximum_cells)
    row_start = min(
        max(0, center_cell[0] - height // 2),
        snapshot.shape[0] - height,
    )
    column_start = min(
        max(0, center_cell[1] - width // 2),
        snapshot.shape[1] - width,
    )
    return _WindowBounds(
        row_start=row_start,
        row_stop=row_start + height,
        column_start=column_start,
        column_stop=column_start + width,
    )


def _slice_snapshot(
    snapshot: GridMapSnapshot,
    bounds: _WindowBounds,
    *,
    unknown_border: bool,
) -> GridMapSnapshot:
    rows = slice(bounds.row_start, bounds.row_stop)
    columns = slice(bounds.column_start, bounds.column_stop)
    probability = snapshot.probability[rows, columns].copy()
    observed = snapshot.observed[rows, columns].copy()
    classification = snapshot.classification[rows, columns].copy()
    if unknown_border:
        probability[[0, -1], :] = np.float32(0.5)
        probability[:, [0, -1]] = np.float32(0.5)
        observed[[0, -1], :] = False
        observed[:, [0, -1]] = False
        classification[[0, -1], :] = UNKNOWN
        classification[:, [0, -1]] = UNKNOWN
    probability.setflags(write=False)
    observed.setflags(write=False)
    classification.setflags(write=False)
    return GridMapSnapshot(
        probability=probability,
        observed=observed,
        classification=classification,
        resolution_m=snapshot.resolution_m,
        origin_xy=(
            snapshot.origin_xy[0] + bounds.column_start * snapshot.resolution_m,
            snapshot.origin_xy[1] + bounds.row_start * snapshot.resolution_m,
        ),
    )


def _validate_snapshot(snapshot: GridMapSnapshot) -> None:
    if (
        snapshot.probability.ndim != 2
        or snapshot.observed.shape != snapshot.probability.shape
        or snapshot.classification.shape != snapshot.probability.shape
        or snapshot.probability.shape[0] < 3
        or snapshot.probability.shape[1] < 3
    ):
        raise ValueError("planning snapshot arrays must be matching 2-D grids of at least 3 x 3")
    if not math.isfinite(snapshot.resolution_m) or snapshot.resolution_m <= 0.0:
        raise ValueError("snapshot resolution must be positive and finite")
    if not all(math.isfinite(value) for value in snapshot.origin_xy):
        raise ValueError("snapshot origin must be finite")


__all__ = ["bounded_planning_layers", "crop_planning_window"]
