"""Choose a clearer endpoint inside an existing branch-arrival region.

This is a bounded endpoint choice on an already computed search. It neither
changes the original task/arrival test nor searches, edits or relaxes the map.
"""
import math

import numpy as np

from .planning import traversable_line_of_sight
from .types import FREE, OCCUPIED


MAX_REGION_RADIUS_M = 1.
MAX_REGION_CELLS = 4096
MAX_LOCAL_CELLS = 16384
MAX_CLEARANCE_PAIRS = 1048576
GEOMETRY_EPSILON_M = 1.e-10


def choose_arrival_region(snapshot, mask, distances, target_xy, *,
                          arrival_radius_m, stop_slack_m, physical_radius_m,
                          clearance_cap_m=.5):
    """Return ``(endpoint_cell, diagnostics)`` without another graph search.

    The original target must still be observed, free, traversable and reachable.
    Candidate cell centres must be inside the existing arrival radius after
    explicit controller stopping slack, connected by the supplied search, and
    visible to the original target through the unchanged mask. Their physical
    disk must clear closed occupied-cell squares. Clearance is capped so distant
    obstacles do not attract endpoints across an open room. Only a strict
    clearance improvement replaces the original endpoint; search distance then
    breaks ties between equally clear improvements.

    ``endpoint_xy`` preserves the exact original coordinate on fallback. A None
    cell means the original target itself was invalid, not permission to route
    to a nearby replacement. Work bounds also fall back to the original goal.
    """
    diagnostics = dict(policy='branch-arrival-region-v1', selected=False)
    try:
        values = (arrival_radius_m, stop_slack_m, physical_radius_m,
                  clearance_cap_m, snapshot.resolution_m, *snapshot.origin_xy,
                  target_xy[0], target_xy[1])
        if (any(isinstance(value, (bool, np.bool_)) or not math.isfinite(value)
                for value in values)
                or not 0. < arrival_radius_m <= MAX_REGION_RADIUS_M
                or not 0. <= stop_slack_m < arrival_radius_m
                or not 0. < physical_radius_m <= clearance_cap_m <= MAX_REGION_RADIUS_M
                or snapshot.resolution_m <= 0.
                or mask.shape != snapshot.classification.shape
                or mask.shape != snapshot.observed.shape
                or mask.shape != distances.shape or len(mask.shape) != 2):
            return None, dict(diagnostics, reason='invalid_arrival_region_input')
        target = np.asarray(target_xy[:2], dtype=float)
        goal = snapshot.world_to_cell(target)
        if (goal is None or not mask[goal] or not snapshot.observed[goal]
                or snapshot.classification[goal] != FREE
                or not math.isfinite(float(distances[goal]))):
            return None, dict(diagnostics, reason='original_goal_not_reachable')
        resolution = float(snapshot.resolution_m)
        origin = np.asarray(snapshot.origin_xy, dtype=float)
        shape_cr = np.asarray((mask.shape[1], mask.shape[0]))
        effective_radius = float(arrival_radius_m-stop_slack_m)
        diagnostics.update(original_target_xy=target.tolist(), endpoint_xy=target.tolist(),
            arrival_radius_m=float(arrival_radius_m), stop_slack_m=float(stop_slack_m),
            effective_radius_m=effective_radius, physical_radius_m=float(physical_radius_m),
            clearance_cap_m=float(clearance_cap_m), candidate_count=0)

        def fallback(reason):
            return goal, dict(diagnostics, reason=reason)

        def bounds(radius):
            lower = np.maximum(0, np.floor((target-radius-origin)/resolution).astype(int))
            upper = np.minimum(shape_cr, np.floor((target+radius-origin)/resolution).astype(int)+1)
            return lower, upper

        region_lower, region_upper = bounds(effective_radius)
        if int(np.prod(region_upper-region_lower)) > MAX_REGION_CELLS:
            return fallback('arrival_region_work_bound')
        local_lower, local_upper = bounds(effective_radius+clearance_cap_m)
        if int(np.prod(local_upper-local_lower)) > MAX_LOCAL_CELLS:
            return fallback('arrival_clearance_work_bound')
        x0, y0 = region_lower
        x1, y1 = region_upper
        allowed = (np.asarray(mask[y0:y1, x0:x1], dtype=bool)
            & snapshot.observed[y0:y1, x0:x1]
            & (snapshot.classification[y0:y1, x0:x1] == FREE)
            & np.isfinite(distances[y0:y1, x0:x1]))
        cells = np.argwhere(allowed)+np.asarray((y0, x0))
        points = origin+(cells[:, ::-1]+.5)*resolution
        inside = (np.linalg.norm(points-target, axis=1)
                  <= effective_radius+GEOMETRY_EPSILON_M)
        extent = origin+shape_cr*resolution
        inside &= (np.all(points-physical_radius_m >= origin, axis=1)
                   & np.all(points+physical_radius_m < extent, axis=1))
        cells, points = cells[inside], points[inside]
        if not len(cells):
            return fallback('no_arrival_region_candidate')

        lx0, ly0 = local_lower
        lx1, ly1 = local_upper
        occupied = np.argwhere(snapshot.classification[ly0:ly1, lx0:lx1] == OCCUPIED)
        occupied_lower = origin+(occupied[:, ::-1]+np.asarray((lx0, ly0)))*resolution
        occupied_upper = occupied_lower+resolution
        if (len(cells)+1)*len(occupied) > MAX_CLEARANCE_PAIRS:
            return fallback('arrival_clearance_work_bound')

        def clearance(point):
            if not len(occupied_lower):
                return float(clearance_cap_m)
            gaps = np.maximum(occupied_lower-point, 0.)+np.maximum(point-occupied_upper, 0.)
            return min(float(clearance_cap_m), float(np.linalg.norm(gaps, axis=1).min()))

        original_clearance = clearance(target)
        diagnostics['original_clearance_m'] = original_clearance
        diagnostics['endpoint_clearance_m'] = original_clearance
        best = None
        for cell_array, point in zip(cells, points):
            cell = tuple(map(int, cell_array))
            gap = clearance(point)
            if (gap <= physical_radius_m+GEOMETRY_EPSILON_M
                    or gap <= original_clearance+GEOMETRY_EPSILON_M
                    or not traversable_line_of_sight(mask, cell, goal)):
                continue
            diagnostics['candidate_count'] += 1
            distance = float(distances[cell])
            if (best is None or gap > best[0]+GEOMETRY_EPSILON_M
                    or (abs(gap-best[0]) <= GEOMETRY_EPSILON_M
                        and (distance, cell) < (best[1], best[2]))):
                best = (gap, distance, cell, point)
        if best is None:
            return fallback('original_endpoint_retained')
        gap, distance, cell, point = best
        return cell, dict(diagnostics, selected=True, reason='clearer_arrival_endpoint',
            endpoint_xy=point.tolist(), endpoint_clearance_m=gap,
            endpoint_search_distance_m=distance,
            endpoint_target_distance_m=float(np.linalg.norm(point-target)))
    except (AttributeError, TypeError, ValueError, IndexError, OverflowError):
        return None, dict(diagnostics, reason='invalid_arrival_region_input')


__all__ = ['choose_arrival_region']
