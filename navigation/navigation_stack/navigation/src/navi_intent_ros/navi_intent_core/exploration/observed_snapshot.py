"""Lossless observed-map work window with original-grid coordinate arithmetic."""
from dataclasses import dataclass
import math

import numpy as np

from .types import GridMapSnapshot


@dataclass(frozen=True)
class ObservedMapSnapshot(GridMapSnapshot):
    """A crop containing all observations, not a robot-centred local horizon.

    ``source_offset_rc`` permits graph algorithms to retain original integer
    indices when a floating-point centroid/tie calculation needs them. World
    transforms use the original origin/index expression, avoiding subtraction
    round-off at crop edges. Unknown padding is never promoted to free.
    """

    source_origin_xy: tuple[float, float]
    source_offset_rc: tuple[int, int]
    source_shape: tuple[int, int]
    source_known_fraction: float

    @property
    def known_fraction(self):
        # Do not turn a crop into inflated mission coverage evidence.
        return self.source_known_fraction

    def world_to_cell(self, point_xy):
        point = np.asarray(point_xy, dtype=np.float64)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError('world point must be a finite two-vector')
        column = int(math.floor((float(point[0])-self.source_origin_xy[0])/self.resolution_m))
        row = int(math.floor((float(point[1])-self.source_origin_xy[1])/self.resolution_m))
        row -= self.source_offset_rc[0]
        column -= self.source_offset_rc[1]
        if 0 <= row < self.shape[0] and 0 <= column < self.shape[1]:
            return row, column
        return None

    def cell_to_world(self, cell):
        row, column = int(cell[0]), int(cell[1])
        if not (0 <= row < self.shape[0] and 0 <= column < self.shape[1]):
            raise ValueError(f'cell is outside grid: {(row, column)}')
        return (self.source_origin_xy[0]+(column+self.source_offset_rc[1]+.5)*self.resolution_m,
                self.source_origin_xy[1]+(row+self.source_offset_rc[0]+.5)*self.resolution_m)
