"""Immutable presentation payloads and one bounded coalescing pending slot.

Capture occurs on the mutable map's owner. Probability conversion and ROS
message construction belong to the presentation worker. The three optional
layers retain their own original scan timestamps when their rates differ.
"""
from array import array
from dataclasses import dataclass

import numpy as np

from .planner_worker import LatestPlannerWorker


@dataclass(frozen=True)
class RawMapFrame:
    log_odds: np.ndarray
    observed: np.ndarray
    origin_xy: tuple
    resolution_m: float
    load_stamp_ns: int


@dataclass(frozen=True)
class StampedLayer:
    stamp_ns: int
    value: object


@dataclass(frozen=True)
class PresentationFrame:
    generation: int
    map: StampedLayer | None = None
    path: StampedLayer | None = None
    waypoint: StampedLayer | None = None


def capture_map(grid, load_stamp_ns, *, raw_arrays=None):
    raw = grid.checkpoint_arrays() if raw_arrays is None else raw_arrays
    return RawMapFrame(raw['log_odds'], raw['observed'], tuple(raw['origin_xy']),
                       float(raw['resolution_m']), int(load_stamp_ns))


def capture_path(path):
    points = np.array(path, dtype=np.float64, copy=True)
    points.setflags(write=False)
    return points


def occupancy_values(snapshot):
    """Match the original float32 snapshot rounding, without Python-int lists."""
    probability = (1.0 / (1.0 + np.exp(-snapshot.log_odds))).astype(np.float32)
    observed = snapshot.observed
    if probability.shape != observed.shape or probability.ndim != 2:
        raise ValueError('presentation map has inconsistent arrays')
    values = np.full(probability.shape, -1, dtype=np.int8)
    # Original adapter promoted the float32 probability before rounding.
    values[observed] = np.rint(np.clip(probability[observed].astype(np.float64), 0., 1.) * 100.).astype(np.int8)
    return array('b', values.tobytes(order='C'))


def merge_presentations(previous, latest):
    if previous.generation != latest.generation:
        return latest
    # Keep a due map/path when a faster waypoint arrives. There is still only
    # one pending envelope, holding at most one snapshot of each layer.
    return PresentationFrame(latest.generation, latest.map or previous.map,
                             latest.path or previous.path, latest.waypoint or previous.waypoint)


class LatestPresentationWorker(LatestPlannerWorker):
    def __init__(self, process, **kwargs):
        super().__init__(process, name='navi-presentation', merge_pending=merge_presentations, **kwargs)

    def submit(self, frame):
        return self.submit_scan(frame)

    def status(self):
        result = super().status()
        for old, new in (('submitted_scans', 'submitted_frames'), ('replaced_scans', 'replaced_frames'),
                         ('completed_scans', 'completed_frames'), ('pending_scans', 'pending_frames')):
            result[new] = result.pop(old)
        result.pop('pending_controls')
        return result
