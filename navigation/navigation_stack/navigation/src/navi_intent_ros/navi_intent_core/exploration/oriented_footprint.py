"""Conservative, bounded swept checks for a centered rectangular robot body.

Dimensions are full body length/width; margin expands each body half-axis.
Occupied grid cells are closed squares, so touching is a collision. Unknown
peripheral cells retain the existing policy: only the center trajectory must
remain observed FREE. These checks describe nominal geometry, not SDK motion.
"""
import math

import numpy as np

from ..types import Pose2D
from .route_alignment import (
    GEOMETRY_EPSILON_M, MAX_ARC_LENGTH_M, MAX_LOCAL_CELLS, _geometry,
    current_pose_traversable, nominal_tracking_arc_clear)
from .types import OCCUPIED


MAX_LINEAR_STEP_M = .01
MAX_ANGULAR_STEP_RAD = math.radians(2.)
MAX_SWEEP_STEPS = 512
MAX_SWEEP_CELL_TESTS = 2_000_000


def _half_extents(length_m, width_m, margin_m):
    try:
        if any(isinstance(v, (bool, np.bool_)) or not math.isfinite(v)
               for v in (length_m, width_m, margin_m)):
            return None
        if length_m <= 0. or width_m <= 0. or margin_m < 0.:
            return None
        a, b = length_m*.5+margin_m, width_m*.5+margin_m
        return (a, b) if math.isfinite(math.hypot(a, b)) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _center_clear(snapshot, pose, mask=None):
    try:
        if (len(snapshot.origin_xy) != 2 or snapshot.classification.ndim != 2
                or min(snapshot.classification.shape) <= 0):
            return False
        return current_pose_traversable(snapshot,
            snapshot.observed if mask is None else mask, pose)
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return False


def _rectangle_clear(snapshot, x, y, yaw, a, b, budget):
    """Four-axis SAT against occupied closed squares in this rectangle's AABB."""
    c, s = math.cos(yaw), math.sin(yaw)
    ac, ass = abs(c), abs(s)
    extent_x, extent_y = a*ac+b*ass, a*ass+b*ac
    lower = np.array((x-extent_x, y-extent_y))
    upper = np.array((x+extent_x, y+extent_y))
    origin = np.asarray(snapshot.origin_xy, dtype=float)
    resolution = snapshot.resolution_m
    boundary = origin+np.array((snapshot.shape[1], snapshot.shape[0]))*resolution
    if (not np.all(np.isfinite((lower, upper, boundary)))
            or np.any(lower <= origin+GEOMETRY_EPSILON_M)
            or np.any(upper >= boundary-GEOMETRY_EPSILON_M)):
        return False  # Map boundary contact also fails closed.
    lo = np.floor((lower-origin-GEOMETRY_EPSILON_M)/resolution).astype(np.int64)
    hi = np.floor((upper-origin+GEOMETRY_EPSILON_M)/resolution).astype(np.int64)
    cells = int(hi[0]-lo[0]+1)*int(hi[1]-lo[1]+1)
    if cells > MAX_LOCAL_CELLS or cells > budget[0]:
        return False
    budget[0] -= cells
    x0, y0 = map(int, lo)
    x1, y1 = map(int, hi+1)
    occupied = np.argwhere(snapshot.classification[y0:y1, x0:x1] == OCCUPIED)
    if not len(occupied):
        return True
    dx = origin[0]+(occupied[:, 1]+x0+.5)*resolution-x
    dy = origin[1]+(occupied[:, 0]+y0+.5)*resolution-y
    square_half = resolution*.5
    epsilon = GEOMETRY_EPSILON_M
    # Separating axes: world X/Y and the two body axes. Equal projections
    # intersect: both the physical rectangle and each obstacle square close.
    hit = ((np.abs(dx) <= extent_x+square_half+epsilon)
           & (np.abs(dy) <= extent_y+square_half+epsilon)
           & (np.abs(dx*c+dy*s) <= a+square_half*(ac+ass)+epsilon)
           & (np.abs(-dx*s+dy*c) <= b+square_half*(ac+ass)+epsilon))
    return not bool(np.any(hit))


def _swept_rectangles_clear(snapshot, pose_at, arc_length, sweep, extents):
    """Cover every continuous interval, not just a finite set of poses.

    Relative to the interval midpoint, center displacement is at most half
    its arc length. A corner at radius R moves at most 2 R sin(|dYaw|/4).
    Adding both bounds to each midpoint half-axis contains every body point
    during that interval (a rectangle contains its expansion by that ball).
    """
    a, b = extents
    count = max(1, int(math.ceil(arc_length/MAX_LINEAR_STEP_M)),
                int(math.ceil(abs(sweep)/MAX_ANGULAR_STEP_RAD)))
    if count > MAX_SWEEP_STEPS:
        return False
    padding = (arc_length/(2.*count)
               + 2.*math.hypot(a, b)*math.sin(abs(sweep)/(4.*count)))
    budget = [MAX_SWEEP_CELL_TESTS]
    for index in range(count):
        x, y, yaw = pose_at((index+.5)/count)
        if not _rectangle_clear(snapshot, x, y, yaw, a+padding, b+padding, budget):
            return False
    return True


def footprint_pose_clear(snapshot, pose, *, length_m, width_m, margin_m):
    """Check the current oriented rectangle, including its reserved margin."""
    extents = _half_extents(length_m, width_m, margin_m)
    if extents is None or not _center_clear(snapshot, pose):
        return False
    return _rectangle_clear(snapshot, pose.x, pose.y, pose.yaw, *extents,
                            [MAX_SWEEP_CELL_TESTS])


def footprint_turn_clear(snapshot, pose, target_yaw, *, length_m, width_m,
                         margin_m, turn_direction=0):
    """Check a fixed-center turn: 0 shortest, +1 CCW, -1 CW.

    An already equal heading is stationary, including explicit directions;
    it does not request a full revolution. Explicit signs resolve a 180° tie.
    """
    extents = _half_extents(length_m, width_m, margin_m)
    if extents is None or not _center_clear(snapshot, pose):
        return False
    try:
        if (isinstance(target_yaw, (bool, np.bool_)) or not math.isfinite(target_yaw)
                or isinstance(turn_direction, (bool, np.bool_))
                or turn_direction not in (-1, 0, 1)):
            return False
        difference = target_yaw-pose.yaw
        if not math.isfinite(difference):
            return False
        sweep = math.atan2(math.sin(difference), math.cos(difference))
    except (TypeError, ValueError, OverflowError):
        return False
    if abs(sweep) <= 1.e-12:
        sweep = 0.
    elif turn_direction > 0 and sweep < 0.:
        sweep += 2.*math.pi
    elif turn_direction < 0 and sweep > 0.:
        sweep -= 2.*math.pi
    return _swept_rectangles_clear(snapshot,
        lambda fraction: (pose.x, pose.y, pose.yaw+sweep*fraction),
        0., sweep, extents)


def footprint_arc_clear(snapshot, mask, pose, waypoint, *, length_m, width_m,
                        margin_m):
    """Check the nominal forward pure-pursuit arc and its rotating rectangle.

    The supplied mask is only a center-route proposal. The existing radius-0
    arc check retains observed/free center, unknown, supercover, and work-bound
    rules; the swept rectangle then validates occupied-cell body clearance.
    """
    extents = _half_extents(length_m, width_m, margin_m)
    if extents is None or not _center_clear(snapshot, pose, mask):
        return False
    geometry = _geometry(pose, waypoint)
    if geometry is None or not nominal_tracking_arc_clear(snapshot, mask, pose,
                                                           waypoint, physical_radius_m=0.):
        return False
    body_x, _body_y, distance, bearing, c, s = geometry
    if distance <= GEOMETRY_EPSILON_M:
        return _rectangle_clear(snapshot, pose.x, pose.y, pose.yaw, *extents,
                                [MAX_SWEEP_CELL_TESTS])
    if body_x <= 0.:
        return False
    sweep = 2.*bearing
    arc_length = distance/float(np.sinc(bearing/math.pi))
    if not math.isfinite(arc_length) or arc_length > MAX_ARC_LENGTH_M:
        return False

    def pose_at(fraction):
        angle, along = sweep*fraction, arc_length*fraction
        # Same stable sinc parameterization as route_alignment; no enormous
        # circle center or cancellation for near-zero curvature.
        bx = along*float(np.sinc(angle/math.pi))
        by = along*(angle/2.)*float(np.sinc(angle/(2.*math.pi)))**2
        return pose.x+c*bx-s*by, pose.y+s*bx+c*by, pose.yaw+angle

    return _swept_rectangles_clear(snapshot, pose_at, arc_length, sweep, extents)


def footprint_reverse_arc_clear(snapshot, mask, pose, waypoint, *, length_m,
                                width_m, margin_m):
    """Check the exact rectangle sweep for a reverse pure-pursuit command.

    A rectangular footprint is invariant under a 180-degree yaw change.  In
    that virtual pose, a waypoint behind the real robot lies ahead and the
    existing forward-arc checker traces the same centre curve and yaw change as
    negative ``vx``.  This keeps all observed-centre, occupied-cell, boundary
    and bounded-work checks in one implementation.

    The target must already be in the rear tracking cone.  A caller cannot use
    this helper to turn the robot in place until a nominally forward target
    becomes suitable for reversing.
    """
    geometry = _geometry(pose, waypoint)
    if geometry is None:
        return False
    body_x, body_y, distance, _bearing, _c, _s = geometry
    if distance > GEOMETRY_EPSILON_M:
        reverse_error = math.atan2(-body_y, -body_x)
        if body_x >= 0. or abs(reverse_error) >= math.pi/3.:
            return False
    virtual_pose = Pose2D(float(pose.x), float(pose.y), float(pose.yaw)+math.pi)
    return footprint_arc_clear(snapshot, mask, virtual_pose, waypoint,
        length_m=length_m, width_m=width_m, margin_m=margin_m)
