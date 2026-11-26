"""Temporary entry direction from the first localized pose, not current yaw.

This is a mission constraint, not semantic cave detection.  Unknown/occupied
cells are never promoted to free.  Release uses displacement, not elapsed
time or wheel commands, so a collection pause cannot consume the entry phase.
"""
import math

import numpy as np


class EntryGate:
    BACKWARD_MARGIN_M = .15

    def __init__(self, distance_m, half_angle_deg):
        self.distance_m = distance_m
        self.half_angle_deg = half_angle_deg
        self.reset()

    def reset(self, pose=None):
        self.origin = None
        self.yaw = None
        self.progress_m = 0.0
        self.released = False
        if pose is not None:
            self.update(pose)

    @property
    def active(self):
        return self.distance_m > 0 and self.origin is not None and not self.released

    def update(self, pose):
        if not all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw)):
            raise ValueError('entry pose must be finite')
        if self.origin is None:
            self.origin = (float(pose.x), float(pose.y))
            self.yaw = float(pose.yaw)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.progress_m = (pose.x-self.origin[0])*c + (pose.y-self.origin[1])*s
        if self.distance_m > 0 and self.progress_m >= self.distance_m:
            self.released = True

    def travel_point_allowed(self, point):
        """Apply the same entry half-plane to continuous motion endpoints."""
        return (not self.active or (point[0]-self.origin[0])*math.cos(self.yaw)
                + (point[1]-self.origin[1])*math.sin(self.yaw) >= -self.BACKWARD_MARGIN_M)

    def masks(self, snapshot, pose):
        """Return travel/target masks; targets are clipped BEFORE clustering.

        A small start margin admits the start cell and minor detours; routes
        may not detour back across the entrance while the gate is active.
        The target cone is translated with the robot but keeps initial yaw.
        """
        if not self.active:
            ones = np.ones(snapshot.shape, dtype=bool)
            return ones, ones
        # Coordinate vectors broadcast to the same cell centers. Avoid two
        # full integer grids and two full floating-point coordinate grids on
        # every scan while the entrance constraint is active.
        rows, columns = np.ogrid[:snapshot.shape[0], :snapshot.shape[1]]
        x = snapshot.origin_xy[0] + (columns + .5) * snapshot.resolution_m
        y = snapshot.origin_xy[1] + (rows + .5) * snapshot.resolution_m
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        travel = (x-self.origin[0])*c + (y-self.origin[1])*s >= -self.BACKWARD_MARGIN_M
        forward = (x-pose.x)*c + (y-pose.y)*s
        lateral = -(x-pose.x)*s + (y-pose.y)*c
        target = (forward > 0) & (
            np.abs(lateral) <= forward * math.tan(math.radians(self.half_angle_deg)))
        return travel, target
