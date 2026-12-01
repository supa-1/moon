"""Read-only junction passages inferred from full-circle projected scans."""

import math

import numpy as np


def _openings(scan, yaw):
    """Return world bearings, or None when the angular evidence is ambiguous."""
    angles = np.asarray(scan.angles_rad)
    ranges = np.asarray(scan.ranges_m)
    valid = np.isfinite(angles) & (ranges > 0)
    if scan.max_range_m < 2 or valid.sum() < 72:
        return None
    # World-aligned 10-degree sectors keep the circular seam fixed during turns.
    sectors = np.floor(np.degrees(angles[valid] + yaw) % 360 / 10).astype(int) % 36
    counts = np.bincount(sectors, minlength=36)
    if counts.min() < 2:
        return None
    distant = np.bincount(sectors[ranges[valid] >= 2], minlength=36)
    opened = distant >= .75 * counts
    starts = np.flatnonzero(opened & ~np.roll(opened, 1))
    bearings = []
    for start in starts:
        width = 1
        while opened[(start + width) % 36]:
            width += 1
        if width > 12:
            return None
        if width >= 2:
            bearings.append(float((start + width / 2) * 10 % 360))
    return sorted(bearings)


def _angle_distance(a, b):
    return abs((a - b + 180) % 360 - 180)


class JunctionObserver:
    """Count confirmed passages. Sequence numbers identify visits, not places."""

    def __init__(self):
        self.passages = 0
        self.last_exits = ()
        self._candidate = ()
        self._frames = 0
        self._corridor_frames = 0
        self._inside = False
        self._stamp = None

    def pause(self):
        self._frames = 0
        self._corridor_frames = 0

    def observe(self, scan, pose):
        if self._stamp is not None and scan.stamp_s <= self._stamp:
            if scan.stamp_s == self._stamp:
                return
            self.pause()
        self._stamp = scan.stamp_s
        exits = _openings(scan, pose.yaw)
        if exits is None or len(exits) < 3:
            self._frames = 0
            self._corridor_frames = self._corridor_frames + 1 if exits and len(exits) == 2 else 0
            if self._corridor_frames >= 3:
                self._inside = False
            return
        self._corridor_frames = 0
        if self._inside:
            return
        if self._frames and len(exits) == len(self._candidate):
            # Preserve port identities across the 0/360 seam.
            rotations = [exits[i:] + exits[:i] for i in range(len(exits))]
            def error(rotation):
                return max(_angle_distance(a, b) for a, b in zip(rotation, self._candidate))
            aligned = min(rotations, key=error)
            if error(aligned) <= 15:
                self._frames += 1
                if self._frames >= 3:
                    self.last_exits = tuple(aligned)
                    self.passages += 1
                    self._inside = True
                return
        # As in the reference implementation, assume a forward approach.
        rear = math.degrees(pose.yaw) + 180
        order = sorted(range(len(exits)), key=lambda i: _angle_distance(exits[i], rear))
        if (_angle_distance(exits[order[0]], rear) > 45 or
                _angle_distance(exits[order[1]], rear) - _angle_distance(exits[order[0]], rear) < 15):
            self._frames = 0
            return
        start = order[0]
        self._candidate = exits[start:] + exits[:start]
        self._frames = 1
