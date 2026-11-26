"""Bounded geometric validation of a tracking arc.

The caller supplies its existing physical-footprint inflated mask. No obstacle,
unknown cell, footprint radius, waypoint, or path-centering cost is changed.
The arc is the navigation controller's nominal pure-pursuit circle; nonphysical
SDK velocity scaling cannot be inferred or certified by this geometry helper.
"""
import math

import numpy as np

from .forward_escape import _segment_square_distances
from .planning import traversable_line_of_sight
from .types import FREE, OCCUPIED, UNKNOWN


# The default planner's 2 m lookahead can finish at a cell center just beyond
# 2 m. Keep a finite bound without rejecting those existing ordinary routes.
MAX_ARC_LENGTH_M = 4.
MAX_ARC_SAMPLES = 512
MAX_LOCAL_CELLS = 16384
GEOMETRY_EPSILON_M = 1.e-10


def _geometry(pose, waypoint):
    try:
        values = (pose.x, pose.y, pose.yaw, waypoint[0], waypoint[1])
        if not all(math.isfinite(value) for value in values):
            return None
        dx, dy = waypoint[0]-pose.x, waypoint[1]-pose.y
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        body_x, body_y = c*dx+s*dy, -s*dx+c*dy
        distance = math.hypot(body_x, body_y)
        if not all(math.isfinite(value) for value in (body_x, body_y, distance)):
            return None
        return body_x, body_y, distance, math.atan2(body_y, body_x), c, s
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return None


def _valid_layers(snapshot, mask):
    try:
        return (math.isfinite(snapshot.resolution_m) and snapshot.resolution_m > 0.
                and mask.shape == snapshot.classification.shape == snapshot.observed.shape
                and len(mask.shape) == 2 and all(math.isfinite(v) for v in snapshot.origin_xy))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return False


def _observed_allowed(snapshot, mask, cell):
    return (cell is not None and bool(mask[cell]) and bool(snapshot.observed[cell])
            and snapshot.classification[cell] == FREE)


def current_pose_traversable(snapshot, mask, pose):
    """A blocked/unknown/outside current center cannot authorize local motion."""
    try:
        point = (pose.x, pose.y)
    except AttributeError:
        return False
    if not _valid_layers(snapshot, mask) or _geometry(pose, point) is None:
        return False
    return bool(_observed_allowed(snapshot, mask, snapshot.world_to_cell(point)))


def _initial_unknown_contact_exits(pose, first_sweep, lower, upper, unknown):
    """Unknown space touching only the departing start does not own that pose.

    A half-open map cell can own the observed start while a rear unknown cell
    shares its boundary. Exempt that single initial contact only when the
    continuous first arc interval moves strictly out through the shared edge.
    Its tangent interval is shorter than pi, so positive outward derivatives
    at both ends establish the same sign throughout. Later intervals still
    check the unknown cell normally. Occupied/inflated obstacles never qualify.
    """
    allowed = np.zeros(len(lower), dtype=bool)
    point = np.asarray((pose.x, pose.y))
    touching = (np.all(point >= lower-GEOMETRY_EPSILON_M, axis=1)
                & np.all(point <= upper+GEOMETRY_EPSILON_M, axis=1) & unknown)
    tangent_start = (math.cos(pose.yaw), math.sin(pose.yaw))
    tangent_end = (math.cos(pose.yaw+first_sweep), math.sin(pose.yaw+first_sweep))
    for axis in (0, 1):
        if min(tangent_start[axis], tangent_end[axis]) > 1.e-12:
            allowed |= touching & (np.abs(point[axis]-upper[:, axis]) <= GEOMETRY_EPSILON_M)
        if max(tangent_start[axis], tangent_end[axis]) < -1.e-12:
            allowed |= touching & (np.abs(point[axis]-lower[:, axis]) <= GEOMETRY_EPSILON_M)
    return allowed


def nominal_tracking_arc_clear(snapshot, mask, pose, waypoint, *, physical_radius_m=0.):
    """Conservatively validate the entire nominal forward arc to the waypoint.

    Dense arc samples alone are insufficient: a curve may clip a cell between
    samples. Each chord is checked with supercover, then its analytic maximum
    sagitta is checked against closed forbidden cell squares using exact
    segment-square distances. This covers the continuous arc, including corner
    touches, without assuming interpolation samples prove collision freedom.
    An optional physical radius supplements the supplied inflated-cell mask:
    the center arc must also clear every occupied closed cell square by that
    radius. This preserves clearance for poses away from grid-cell centers.
    Work and route extent are bounded; oversized requests fail closed.
    """
    try:
        if (isinstance(physical_radius_m, bool) or not math.isfinite(physical_radius_m)
                or physical_radius_m < 0.):
            return False
    except (TypeError, ValueError, OverflowError):
        return False
    geometry = _geometry(pose, waypoint)
    if geometry is None or not current_pose_traversable(snapshot, mask, pose):
        return False
    body_x, _body_y, distance, bearing, c, s = geometry
    if distance <= GEOMETRY_EPSILON_M:
        if physical_radius_m == 0.:
            return True
        # A stationary disk still has to clear known obstacles; a free center
        # cell alone cannot authorize a turn from a sub-cell body overlap.
        sweep, arc_length = 0., 0.
    else:
        if body_x <= 0.:
            return False  # A rearward target first needs an independently safe turn.
        sweep = 2.*bearing
        arc_length = distance / float(np.sinc(bearing/math.pi))
    if not math.isfinite(arc_length) or arc_length > MAX_ARC_LENGTH_M:
        return False
    # An essentially straight arc needs one exact segment check; the same
    # analytic sagitta padding still covers its vanishing curvature.
    count = (2 if abs(sweep) < 1.e-10 else
             max(2, int(math.ceil(arc_length/(snapshot.resolution_m/4.)))+1))
    if count > MAX_ARC_SAMPLES:
        return False
    fraction = np.linspace(0., 1., count)
    angles = sweep*fraction
    # sinc forms avoid cancellation and huge circle centers for near-straight
    # routes, and also evaluate the exactly straight case without a special arc.
    along = arc_length*fraction
    body_xs = along*np.sinc(angles/math.pi)
    body_ys = along*(angles/2.)*np.sinc(angles/(2.*math.pi))**2
    points = np.column_stack((pose.x+c*body_xs-s*body_ys,
                              pose.y+s*body_xs+c*body_ys))
    step_angle = abs(sweep)/(count-1)
    sagitta = (0. if not sweep else
               2.*(arc_length/abs(sweep))*math.sin(step_angle/4.)**2)
    padding = sagitta+GEOMETRY_EPSILON_M
    physical_padding = physical_radius_m+padding
    lower_bound = points.min(axis=0)-physical_padding
    upper_bound = points.max(axis=0)+physical_padding
    origin = np.asarray(snapshot.origin_xy, dtype=float)
    extent = origin+np.asarray((mask.shape[1], mask.shape[0]))*snapshot.resolution_m
    if np.any(lower_bound < origin) or np.any(upper_bound >= extent):
        return False
    lower_cr = np.floor((lower_bound-origin)/snapshot.resolution_m).astype(int)
    upper_cr = np.floor((upper_bound-origin)/snapshot.resolution_m).astype(int)
    width, height = upper_cr-lower_cr+1
    if int(width)*int(height) > MAX_LOCAL_CELLS:
        return False
    x0, y0 = lower_cr
    x1, y1 = upper_cr+1
    allowed = (np.asarray(mask[y0:y1, x0:x1], dtype=bool)
               & snapshot.observed[y0:y1, x0:x1]
               & (snapshot.classification[y0:y1, x0:x1] == FREE))
    forbidden = np.argwhere(~allowed)
    squares_lower = np.column_stack((origin[0]+(forbidden[:, 1]+x0)*snapshot.resolution_m,
                                     origin[1]+(forbidden[:, 0]+y0)*snapshot.resolution_m))
    squares_upper = squares_lower+snapshot.resolution_m
    forbidden_values = snapshot.classification[forbidden[:, 0]+y0, forbidden[:, 1]+x0]
    forbidden_observed = snapshot.observed[forbidden[:, 0]+y0, forbidden[:, 1]+x0]
    occupied = forbidden_values == OCCUPIED
    occupied_lower, occupied_upper = squares_lower[occupied], squares_upper[occupied]
    if arc_length == 0.:
        # The shared segment-distance helper assumes nonzero segment length.
        gaps = np.maximum(occupied_lower-points[0], 0.)+np.maximum(points[0]-occupied_upper, 0.)
        return not bool(np.any(np.linalg.norm(gaps, axis=1) <= physical_padding))
    unknown = ((forbidden_values == UNKNOWN) |
               (~forbidden_observed & (forbidden_values != OCCUPIED)))
    initial_contact_only = _initial_unknown_contact_exits(
        pose, sweep/(count-1), squares_lower, squares_upper, unknown)
    previous = None
    for index, point in enumerate(points):
        cell = snapshot.world_to_cell(point)
        if not _observed_allowed(snapshot, mask, cell):
            return False
        if previous is not None:
            if not traversable_line_of_sight(mask, previous, cell):
                return False
            if len(forbidden):
                chord_lower = np.minimum(points[index-1], point)-padding
                chord_upper = np.maximum(points[index-1], point)+padding
                nearby = (np.all(squares_upper >= chord_lower, axis=1)
                          & np.all(squares_lower <= chord_upper, axis=1))
                if index == 1:
                    nearby &= ~initial_contact_only
                if np.any(nearby) and np.any(_segment_square_distances(
                        points[index-1], point, squares_lower[nearby],
                        squares_upper[nearby]) <= padding):
                    return False
            if physical_radius_m > 0. and len(occupied_lower):
                physical_lower = np.minimum(points[index-1], point)-physical_padding
                physical_upper = np.maximum(points[index-1], point)+physical_padding
                nearby_occupied = (np.all(occupied_upper >= physical_lower, axis=1)
                    & np.all(occupied_lower <= physical_upper, axis=1))
                # The continuous center arc lies within sagitta of its chord.
                # Expanding the occupied-square distance by radius+sagitta
                # therefore covers the whole swept disk, including contacts
                # between samples. Unknown-space center checks above remain.
                if np.any(nearby_occupied) and np.any(_segment_square_distances(
                        points[index-1], point, occupied_lower[nearby_occupied],
                        occupied_upper[nearby_occupied]) <= physical_padding):
                    return False
        previous = cell
    return True


def straight_heading_waypoint(snapshot, mask, pose, max_distance, *, physical_radius_m=0.):
    """Return the exact current-heading endpoint only when its whole ray is safe.

    The caller retains the existing forward_straight command and fresh-pose
    contract. A rejected ray is never silently shortened or curved.
    """
    try:
        if not math.isfinite(max_distance) or not 0. < max_distance <= MAX_ARC_LENGTH_M:
            return None
        target = (pose.x+max_distance*math.cos(pose.yaw),
                  pose.y+max_distance*math.sin(pose.yaw))
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return target if nominal_tracking_arc_clear(snapshot, mask, pose, target,
        physical_radius_m=physical_radius_m) else None
