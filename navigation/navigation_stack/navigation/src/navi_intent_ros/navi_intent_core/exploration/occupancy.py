# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Deterministic two-dimensional log-odds mapping from planar LiDAR scans."""

from __future__ import annotations

import math
from contextlib import contextmanager

import numpy as np

from navi_intent_core.types import Pose2D

from .types import (
    FREE,
    OCCUPIED,
    UNCERTAIN,
    UNKNOWN,
    GridMapSnapshot,
    LaserScan2D,
    OccupancyMapConfig,
)


def _append_world_ray_flat(
    start_xy: tuple[float, float],
    end_xy: tuple[float, float],
    start: tuple[int, int],
    end: tuple[int, int],
    grid_origin_xy: tuple[float, float],
    resolution_m: float,
    width: int,
    output: list[int],
) -> None:
    """Append cells intersected by the actual world segment, in ray order.

    Integer endpoint Bresenham follows a line between cell centres, which can
    miss the physical ray and clear adjacent wall cells. This DDA follows the
    world ray's grid-boundary crossing times. At a corner both axes advance;
    cells touched only at that corner are not free-space observations. Start
    and endpoint retain the grid's half-open world_to_cell convention. The
    caller removes the final endpoint from free evidence for finite hits.
    """
    row, column = start
    output.append(row * width + column)
    if start == end:
        return
    dx, dy = end_xy[0]-start_xy[0], end_xy[1]-start_xy[1]
    step_x = 1 if dx > 0. else -1
    step_y = 1 if dy > 0. else -1
    if dx:
        boundary_x = grid_origin_xy[0]+(column+(dx > 0.))*resolution_m
        next_x = max(0., (boundary_x-start_xy[0])/dx)
        delta_x = resolution_m/abs(dx)
    else:
        next_x = delta_x = math.inf
    if dy:
        boundary_y = grid_origin_xy[1]+(row+(dy > 0.))*resolution_m
        next_y = max(0., (boundary_y-start_xy[1])/dy)
        delta_y = resolution_m/abs(dy)
    else:
        next_y = delta_y = math.inf
    # Crossing times are normalized to this segment. A tiny tolerance avoids
    # rounding a mathematical corner into a side-cell free observation. It is
    # far below map resolution; it is not obstacle padding or range dilation.
    epsilon = 1.e-12
    while min(next_x, next_y) < 1.-epsilon:
        if abs(next_x-next_y) <= epsilon:
            column += step_x
            row += step_y
            next_x += delta_x
            next_y += delta_y
        elif next_x < next_y:
            column += step_x
            next_x += delta_x
        else:
            row += step_y
            next_y += delta_y
        output.append(row * width + column)
        if (row, column) == end:
            return
    # A hit exactly on a boundary belongs to its floor-index endpoint cell,
    # even if that cell has zero segment length. It is occupied, not cleared.
    endpoint = end[0] * width + end[1]
    if output[-1] != endpoint:
        output.append(endpoint)


class OccupancyGridMap:
    """A fixed-extent occupancy grid updated with inverse sensor-model evidence.

    The grid stores a separate ``observed`` bit.  Consequently a never-seen
    cell is distinct from an observed cell whose contradictory evidence happens
    to sum to log-odds zero.
    """

    def __init__(self, config: OccupancyMapConfig = OccupancyMapConfig()) -> None:
        self.config = config
        self.width = int(math.ceil(config.size_x_m / config.resolution_m))
        self.height = int(math.ceil(config.size_y_m / config.resolution_m))
        if self.width < 3 or self.height < 3:
            raise ValueError("occupancy map must contain at least three cells per axis")
        if self.width * self.height > config.max_cells:
            raise ValueError(
                f"initial occupancy map exceeds max_cells={config.max_cells}"
            )
        actual_width = self.width * config.resolution_m
        actual_height = self.height * config.resolution_m
        self.origin_xy = (
            config.center_xy[0] - 0.5 * actual_width,
            config.center_xy[1] - 0.5 * actual_height,
        )
        self._log_odds = np.zeros((self.height, self.width), dtype=np.float32)
        self._observed = np.zeros_like(self._log_odds, dtype=bool)
        self.scan_count = 0
        self._snapshot_scope_depth = 0
        self._scoped_snapshot = None
        self._scoped_observed_snapshots = {}

    @property
    def known_fraction(self) -> float:
        """Fraction of the configured fixed grid observed at least once."""

        return float(np.count_nonzero(self._observed) / self._observed.size)

    @property
    def log_odds(self) -> np.ndarray:
        """A defensive copy of the current log-odds layer."""

        return self._log_odds.copy()

    def reset(self) -> None:
        self._scoped_snapshot = None
        self._scoped_observed_snapshots.clear()
        self._log_odds.fill(0.0)
        self._observed.fill(False)
        self.scan_count = 0

    def ensure_contains(
        self,
        points_xy: np.ndarray | list[tuple[float, float]],
        margin_m: float | None = None,
    ) -> bool:
        """Grow the grid so all world points and a margin are representable.

        Growth only prepends/appends whole cells.  Existing cell values retain
        exactly the same world coordinates even when ``origin_xy`` moves.  The
        return value reports whether a reallocation occurred.
        """

        points = np.asarray(points_xy, dtype=np.float64)
        if points.ndim == 1:
            points = points.reshape(1, -1)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
            raise ValueError("points_xy must have shape (N, 2) with N > 0")
        if not np.all(np.isfinite(points)):
            raise ValueError("points_xy must be finite")
        margin = self.config.expansion_margin_m if margin_m is None else float(margin_m)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("map expansion margin must be finite and non-negative")

        resolution = self.config.resolution_m
        lower_x, lower_y = self.origin_xy
        upper_x = lower_x + self.width * resolution
        upper_y = lower_y + self.height * resolution
        desired_lower = points.min(axis=0) - margin
        desired_upper = points.max(axis=0) + margin

        left = max(0, int(math.ceil((lower_x - float(desired_lower[0])) / resolution)))
        bottom = max(0, int(math.ceil((lower_y - float(desired_lower[1])) / resolution)))
        right = max(0, int(math.floor((float(desired_upper[0]) - upper_x) / resolution)) + 1)
        top = max(0, int(math.floor((float(desired_upper[1]) - upper_y) / resolution)) + 1)
        if left == bottom == right == top == 0:
            return False

        # Geometric growth avoids reallocating the full map every few metres
        # during long-range exploration.
        if left:
            left = max(left, self.width)
        if right:
            right = max(right, self.width)
        if bottom:
            bottom = max(bottom, self.height)
        if top:
            top = max(top, self.height)
        new_height = self.height + bottom + top
        new_width = self.width + left + right
        if new_height * new_width > self.config.max_cells:
            raise ValueError(
                "automatic occupancy expansion would exceed "
                f"max_cells={self.config.max_cells}: requested_shape="
                f"({new_height}, {new_width})"
            )
        self._log_odds = np.pad(
            self._log_odds,
            ((bottom, top), (left, right)),
            mode="constant",
            constant_values=0.0,
        )
        self._observed = np.pad(
            self._observed,
            ((bottom, top), (left, right)),
            mode="constant",
            constant_values=False,
        )
        self.height, self.width = self._log_odds.shape
        self._scoped_snapshot = None
        self._scoped_observed_snapshots.clear()
        self.origin_xy = (
            lower_x - left * resolution,
            lower_y - bottom * resolution,
        )
        return True

    def world_to_cell(self, point_xy: tuple[float, float] | np.ndarray) -> tuple[int, int] | None:
        point = np.asarray(point_xy, dtype=np.float64)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("world point must be a finite two-vector")
        column = int(math.floor((float(point[0]) - self.origin_xy[0]) / self.config.resolution_m))
        row = int(math.floor((float(point[1]) - self.origin_xy[1]) / self.config.resolution_m))
        if self._inside((row, column)):
            return row, column
        return None

    def cell_to_world(self, cell: tuple[int, int] | np.ndarray) -> tuple[float, float]:
        row, column = int(cell[0]), int(cell[1])
        if not self._inside((row, column)):
            raise ValueError(f"cell is outside grid: {(row, column)}")
        return (
            self.origin_xy[0] + (column + 0.5) * self.config.resolution_m,
            self.origin_xy[1] + (row + 0.5) * self.config.resolution_m,
        )

    def update_scan(self, pose: Pose2D, scan: LaserScan2D) -> None:
        """Fuse one scan using free cells along each ray and occupied hit endpoints.

        Positive-infinite and finite max-range measurements are misses: their
        traversed cells are marked free and no occupied endpoint is inserted.
        Invalid beams (NaN, negative infinity or non-positive range) contribute
        no evidence. A cell hit by any beam cannot also receive free evidence
        from other beams in this scan. Non-conflicting repeated observations
        retain their existing per-ray log-odds weights.
        """

        scan.validate()
        pose_values = (pose.x, pose.y, pose.yaw)
        if not all(math.isfinite(value) for value in pose_values):
            raise ValueError("mapping pose must be finite")
        ranges = np.asarray(scan.ranges_m, dtype=np.float64)
        angles = np.asarray(scan.angles_rad, dtype=np.float64)
        scan_extent: list[tuple[float, float]] = [(pose.x, pose.y)]
        prepared_rays = []
        finite_hit_limit = scan.max_range_m * (1.0 - 1.0e-9)
        # Expansion and evidence integration need the same ray direction and
        # clipped requested range. Compute them once; retain scan order so
        # repeated float32 evidence additions have exactly the same ordering.
        for measured_range, body_angle in zip(ranges.tolist(), angles.tolist(), strict=True):
            if not measured_range > 0.0:  # Also excludes NaN and negative infinity.
                continue
            finite = math.isfinite(measured_range)
            requested_range = (
                min(measured_range, scan.max_range_m)
                if finite
                else scan.max_range_m
            )
            world_angle = pose.yaw + body_angle
            direction = (math.cos(world_angle), math.sin(world_angle))
            prepared_rays.append((requested_range, direction,
                                  finite and measured_range < finite_hit_limit))
            scan_extent.append(
                (
                    pose.x + direction[0] * requested_range,
                    pose.y + direction[1] * requested_range,
                )
            )
        if self.config.auto_expand:
            self.ensure_contains(scan_extent)
        else:
            outside = [point for point in scan_extent if self.world_to_cell(point) is None]
            if outside:
                raise ValueError(
                    "scan extends beyond fixed occupancy map; enable auto_expand or enlarge the map"
                )
        start = self.world_to_cell((pose.x, pose.y))
        if start is None:
            raise RuntimeError("occupancy expansion failed to contain the LiDAR origin")

        free_cells: list[int] = []
        hit_cells: list[int] = []

        for requested_range, direction, is_hit in prepared_rays:
            clipped_range = self._range_inside_map((pose.x, pose.y), direction, requested_range)
            if clipped_range <= 0.0:
                continue
            endpoint = (
                pose.x + direction[0] * clipped_range,
                pose.y + direction[1] * clipped_range,
            )
            end = self.world_to_cell(endpoint)
            if end is None:
                # Numerical round-off at the upper map boundary should not turn
                # a valid miss into an occupied cell or abort the whole scan.
                endpoint = (
                    float(np.nextafter(endpoint[0], pose.x)),
                    float(np.nextafter(endpoint[1], pose.y)),
                )
                end = self.world_to_cell(endpoint)
            if end is None:
                continue
            _append_world_ray_flat((pose.x, pose.y), endpoint, start, end,
                                   self.origin_xy, self.config.resolution_m,
                                   self.width, free_cells)
            hit_is_inside = is_hit and math.isclose(
                clipped_range, requested_range, rel_tol=0.0, abs_tol=1.0e-7
            )
            if hit_is_inside:
                # The physical-ray traversal is endpoint-inclusive. Move the
                # endpoint to hit evidence without a per-ray temporary list.
                hit_cells.append(free_cells.pop())

        self._scoped_snapshot = None
        self._scoped_observed_snapshots.clear()
        if hit_cells:
            # Merely applying hits last is insufficient: four misses (-.4)
            # outweigh one hit (+.85), falsely classifying a hit cell as free.
            # Resolve only within this scan; later real misses can clear a
            # removed obstacle normally. Keep non-conflicting duplicate weights.
            hit_set = set(hit_cells)
            free_cells = [cell for cell in free_cells if cell not in hit_set]
        free_indices = self._apply_evidence(free_cells, self.config.miss_log_odds)
        hit_indices = self._apply_evidence(hit_cells, self.config.hit_log_odds)
        self._clip_touched(free_indices, hit_indices)
        self.scan_count += 1

    def snapshot(self) -> GridMapSnapshot:
        if self._snapshot_scope_depth and self._scoped_snapshot is not None:
            return self._scoped_snapshot
        snapshot = self._snapshot_arrays(self._log_odds, self._observed, self.origin_xy)
        if self._snapshot_scope_depth:
            self._scoped_snapshot = snapshot
        return snapshot

    def checkpoint_arrays(self):
        """Detach raw map state on its single owner, without classification.

        The writer/presenter may serialize these read-only arrays after the
        live mapper has advanced or expanded. No background caller reads the
        live grid, and no probability or defensive-copy duplication is needed.
        """
        log_odds, observed = self._log_odds.copy(), self._observed.copy()
        log_odds.setflags(write=False)
        observed.setflags(write=False)
        return dict(log_odds=log_odds, observed=observed, origin_xy=self.origin_xy,
                    resolution_m=self.config.resolution_m, scan_count=self.scan_count)

    @contextmanager
    def snapshot_scope(self):
        """Share immutable snapshots only within a synchronous planner update.

        Scan integration, expansion and reset invalidate the scoped value. No
        snapshot is reused across the outer scope boundary (including failure).
        """
        self._snapshot_scope_depth += 1
        try:
            yield
        finally:
            self._snapshot_scope_depth -= 1
            if not self._snapshot_scope_depth:
                self._scoped_snapshot = None
                self._scoped_observed_snapshots.clear()

    def snapshot_observed(self, halo_m, include_points=()):
        """Classify only all observed cells plus a complete computation halo.

        Distant observed branches are retained. Optional home/trajectory/task
        points extend the work rectangle even if currently occluded. Callers
        choose a halo covering inflation, frontier information and clearance
        queries; an extra cell is always added for boundary neighbours.
        The original full map and checkpoint arrays remain unchanged.
        """
        from .observed_snapshot import ObservedMapSnapshot
        if not math.isfinite(halo_m) or halo_m < 0.:
            raise ValueError('observed snapshot halo must be finite and nonnegative')
        halo = int(math.ceil(halo_m/self.config.resolution_m))+1
        occupied_rows = np.flatnonzero(np.any(self._observed, axis=1))
        occupied_columns = np.flatnonzero(np.any(self._observed, axis=0))
        bounds = None
        if len(occupied_rows):
            bounds = [int(occupied_rows[0]), int(occupied_rows[-1]),
                      int(occupied_columns[0]), int(occupied_columns[-1])]
        points = np.asarray(include_points, dtype=np.float64)
        if points.size:
            if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
                raise ValueError('included points must be finite (N, 2) coordinates')
            columns = np.floor((points[:, 0]-self.origin_xy[0])/self.config.resolution_m)
            rows = np.floor((points[:, 1]-self.origin_xy[1])/self.config.resolution_m)
            inside = (rows >= 0) & (rows < self.height) & (columns >= 0) & (columns < self.width)
            if np.any(inside):
                extra = [int(rows[inside].min()), int(rows[inside].max()),
                         int(columns[inside].min()), int(columns[inside].max())]
                bounds = extra if bounds is None else [min(bounds[0],extra[0]), max(bounds[1],extra[1]),
                                                       min(bounds[2],extra[2]), max(bounds[3],extra[3])]
        if bounds is None:
            return self.snapshot()
        r0, r1 = max(0,bounds[0]-halo), min(self.height,bounds[1]+halo+1)
        c0, c1 = max(0,bounds[2]-halo), min(self.width,bounds[3]+halo+1)
        key = (r0,r1,c0,c1)
        if self._snapshot_scope_depth and key in self._scoped_observed_snapshots:
            return self._scoped_observed_snapshots[key]
        origin = (self.origin_xy[0]+c0*self.config.resolution_m,
                  self.origin_xy[1]+r0*self.config.resolution_m)
        small = self._snapshot_arrays(self._log_odds[r0:r1,c0:c1],
                                      self._observed[r0:r1,c0:c1], origin)
        snapshot = ObservedMapSnapshot(small.probability, small.observed, small.classification,
            small.resolution_m, small.origin_xy, tuple(self.origin_xy), (r0,c0),
            (self.height,self.width), self.known_fraction)
        if self._snapshot_scope_depth:
            self._scoped_observed_snapshots[key] = snapshot
        return snapshot

    def snapshot_window(self, center_xy, size_m):
        """Copy only a bounded observed region, preserving its world origin.

        Callers include an inflation halo before trimming to their validation
        region. This is a real map crop, without artificial frontier evidence.
        """
        if not math.isfinite(size_m) or size_m <= 0.:
            raise ValueError('snapshot window size must be finite and positive')
        cell = self.world_to_cell(center_xy)
        if cell is None:
            raise ValueError('snapshot window centre lies outside map')
        count = max(3, int(math.ceil(size_m/self.config.resolution_m)))
        height, width = min(count, self.height), min(count, self.width)
        row = min(max(0, cell[0]-height//2), self.height-height)
        column = min(max(0, cell[1]-width//2), self.width-width)
        rows, columns = slice(row, row+height), slice(column, column+width)
        origin = (self.origin_xy[0]+column*self.config.resolution_m,
                  self.origin_xy[1]+row*self.config.resolution_m)
        return self._snapshot_arrays(self._log_odds[rows, columns],
                                     self._observed[rows, columns], origin)

    def _snapshot_arrays(self, log_odds, observed_layer, origin):
        probability = (1.0 / (1.0 + np.exp(-log_odds))).astype(np.float32)
        classification = np.full(log_odds.shape, UNKNOWN, dtype=np.int8)
        classification[
            observed_layer
            & (probability <= self.config.free_probability_threshold)
        ] = FREE
        classification[
            observed_layer
            & (probability >= self.config.occupied_probability_threshold)
        ] = OCCUPIED
        classification[
            observed_layer
            & (probability > self.config.free_probability_threshold)
            & (probability < self.config.occupied_probability_threshold)
        ] = UNCERTAIN
        probability.setflags(write=False)
        observed = observed_layer.copy()
        observed.setflags(write=False)
        classification.setflags(write=False)
        return GridMapSnapshot(
            probability=probability,
            observed=observed,
            classification=classification,
            resolution_m=self.config.resolution_m,
            origin_xy=origin,
        )

    def _inside(self, cell: tuple[int, int]) -> bool:
        return 0 <= cell[0] < self.height and 0 <= cell[1] < self.width

    def _apply_evidence(self, cells: list[int], increment: float) -> np.ndarray:
        if not cells:
            return np.empty(0, dtype=np.int64)
        indices = np.asarray(cells, dtype=np.int64)
        valid_indices = indices[(indices >= 0) & (indices < self._log_odds.size)]
        flat_log_odds = self._log_odds.reshape(-1)
        flat_observed = self._observed.reshape(-1)
        np.add.at(flat_log_odds, valid_indices, np.float32(increment))
        flat_observed[valid_indices] = True
        return valid_indices

    def _clip_touched(self, *index_groups: np.ndarray) -> None:
        """Clamp only cells whose evidence changed in the current scan.

        Every stored cell was clamped when it was last changed, so applying the
        same bounds to untouched cells cannot affect map semantics. Duplicate
        indices deliberately remain in this temporary gather: sorting them to
        materialize a unique array costs more than the clamp, while all copies
        contain the same already-accumulated value and write back identically.
        Duplicate per-ray evidence is accumulated by ``np.add.at`` first.
        """
        nonempty = [indices for indices in index_groups if indices.size]
        if not nonempty:
            return
        touched = nonempty[0] if len(nonempty) == 1 else np.concatenate(nonempty)
        flat_log_odds = self._log_odds.reshape(-1)
        values = flat_log_odds[touched]
        np.clip(values, self.config.min_log_odds, self.config.max_log_odds,
                out=values)
        flat_log_odds[touched] = values

    def _range_inside_map(
        self,
        origin_xy: tuple[float, float],
        direction_xy: tuple[float, float],
        requested_range: float,
    ) -> float:
        """Clip a ray to the half-open map rectangle without changing direction."""

        upper_x = self.origin_xy[0] + self.width * self.config.resolution_m
        upper_y = self.origin_xy[1] + self.height * self.config.resolution_m
        candidates = [requested_range]
        for origin, direction, lower, upper in (
            (origin_xy[0], direction_xy[0], self.origin_xy[0], upper_x),
            (origin_xy[1], direction_xy[1], self.origin_xy[1], upper_y),
        ):
            if direction > 0.0:
                candidates.append((upper - origin) / direction)
            elif direction < 0.0:
                candidates.append((lower - origin) / direction)
        distance = min(value for value in candidates if value >= 0.0)
        if distance < requested_range:
            distance = max(0.0, distance - 1.0e-8)
        return float(distance)


__all__ = ["OccupancyGridMap"]
