"""Measured test-course mission; geometry is a task limit, never a free map.

The first localized base pose is P0 and its yaw points along P0 -> P1. Actual
LiDAR observations remain the only source of FREE cells. This opt-in mission
visits both open endpoints and returns home even when a whole arm has already
been seen from its junction and no unknown frontier remains there.
"""
from dataclasses import dataclass, replace
import math

import numpy as np

from .planning import (dijkstra_grid, reconstruct_path, path_to_world,
                       path_clearance_cost_multiplier,
                       traversable_line_of_sight, traversable_lookahead_waypoint)
from .traversability import traversable_mask
from .turn_return import TurnReturnExplorer, angle_error
from .types import ExplorationDecision, ExplorationState, GridMapSnapshot, OCCUPIED


@dataclass(frozen=True)
class CourseConfig:
    width_m: float = .9
    terminal_standoff_m: float = .5
    goal_tolerance_m: float = .1
    mirror_lateral: bool = False
    require_observed_turn_space: bool = True
    fallback_motion: bool = False
    fallback_lookahead_m: float = .30
    adaptive_radius_enabled: bool = False
    reduced_robot_radius_m: float = .18
    reduced_safety_margin_m: float = .01
    adaptive_radius_hold_s: float = 5.
    recover_enabled: bool = False
    recover_stuck_s: float = 2.
    recover_back_m: float = .35
    recover_sweep_deg: float = 30.
    recover_back_timeout_s: float = 8.
    center_waypoints: bool = False
    center_max_shift_m: float = .25

    def __post_init__(self):
        if type(self.mirror_lateral) is not bool:
            raise ValueError('course mirror_lateral must be boolean')
        if type(self.require_observed_turn_space) is not bool:
            raise ValueError('course require_observed_turn_space must be boolean')
        if type(self.fallback_motion) is not bool:
            raise ValueError('course fallback_motion must be boolean')
        if type(self.adaptive_radius_enabled) is not bool:
            raise ValueError('course adaptive_radius_enabled must be boolean')
        if type(self.recover_enabled) is not bool:
            raise ValueError('course recover_enabled must be boolean')
        if not all(math.isfinite(v) for v in
                   (self.width_m, self.terminal_standoff_m, self.goal_tolerance_m)):
            raise ValueError('course dimensions must be finite')
        for key in ('reduced_robot_radius_m', 'reduced_safety_margin_m',
                    'adaptive_radius_hold_s', 'recover_stuck_s', 'recover_back_m',
                    'recover_sweep_deg'):
            if not math.isfinite(getattr(self, key)):
                raise ValueError('course '+key+' must be finite')
        if not .6 <= self.width_m <= 1.0:
            raise ValueError('course width must be in [0.6, 1.0] m')
        if not .35 <= self.terminal_standoff_m <= 1.0:
            raise ValueError('course terminal standoff must be in [0.35, 1.0] m')
        if not 0 < self.goal_tolerance_m <= .15:
            raise ValueError('course goal tolerance must be in (0, 0.15] m')
        if not math.isfinite(self.fallback_lookahead_m) or not .05 <= self.fallback_lookahead_m <= 1.:
            raise ValueError('course fallback lookahead must be in [0.05, 1.0] m')
        if not 0 < self.reduced_robot_radius_m < 1.:
            raise ValueError('course reduced robot radius must be in (0, 1.0) m')
        if self.reduced_safety_margin_m < 0:
            raise ValueError('course reduced safety margin must be non-negative')
        if self.adaptive_radius_hold_s <= 0 or self.recover_stuck_s <= 0:
            raise ValueError('course adaptive/recover timings must be positive')
        if not 0 <= self.recover_back_m <= 1.5:
            raise ValueError('course recover back distance must be in [0, 1.5] m')
        if not 5 <= self.recover_sweep_deg <= 90:
            raise ValueError('course recover sweep must be in [5, 90] degrees')
        if not math.isfinite(self.recover_back_timeout_s) or self.recover_back_timeout_s <= 0:
            raise ValueError('course recover back timeout must be positive')
        if type(self.center_waypoints) is not bool:
            raise ValueError('course center_waypoints must be boolean')
        if not math.isfinite(self.center_max_shift_m) or not .02 <= self.center_max_shift_m <= .45:
            raise ValueError('course center max shift must be in [0.02, 0.45] m')


def _segment_distance(points, a, b):
    a, b = np.asarray(a), np.asarray(b)
    delta = b-a
    t = np.sum((points-a)*delta, axis=-1)/float(np.dot(delta, delta))
    return np.linalg.norm(points-(a+np.clip(t, 0., 1.)[..., None]*delta), axis=-1)


def _arc_distance(points, center, radius, lower, upper):
    delta = points-np.asarray(center)
    angle = np.arctan2(delta[..., 1], delta[..., 0])
    radial = np.abs(np.linalg.norm(delta, axis=-1)-radius)
    ends = [np.asarray(center)+radius*np.array((math.cos(t), math.sin(t)))
            for t in (lower, upper)]
    outside = np.minimum(np.linalg.norm(points-ends[0], axis=-1),
                         np.linalg.norm(points-ends[1], axis=-1))
    return np.where((angle >= lower) & (angle <= upper), radial, outside)


def _to_figure(points, anchor_xy_yaw, mirror_lateral=False):
    """World -> initial body -> dimensioned drawing (metres)."""
    anchor = np.asarray(anchor_xy_yaw, dtype=float)
    delta = np.asarray(points, dtype=float)-anchor[:2]
    c, s = math.cos(anchor[2]), math.sin(anchor[2])
    forward = delta[..., 0]*c + delta[..., 1]*s
    left = -delta[..., 0]*s + delta[..., 1]*c
    if mirror_lateral:
        left = -left
    return np.stack((2.1-left, forward), axis=-1)


def _from_figure(points, anchor_xy_yaw, mirror_lateral=False):
    points = np.asarray(points, dtype=float)
    forward, left = points[..., 1], 2.1-points[..., 0]
    if mirror_lateral:
        left = -left
    c, s = math.cos(anchor_xy_yaw[2]), math.sin(anchor_xy_yaw[2])
    return np.stack((anchor_xy_yaw[0]+forward*c-left*s,
                     anchor_xy_yaw[1]+forward*s+left*c), axis=-1)


def course_allowed_points(points, anchor_xy_yaw, width_m=.9,
                          terminal_standoff_m=.5, margin_m=0., mirror_lateral=False):
    """Vectorized permitted centre positions, including open-end stop planes.

    ``margin_m`` shrinks the physical tube for a centred circular footprint.
    Stop planes already reserve ``terminal_standoff_m`` for the robot centre;
    they are not shrunk again. A zero standoff is used ONLY for the planning
    snapshot's physical envelope before occupancy inflation.
    """
    p = _to_figure(points, anchor_xy_yaw, mirror_lateral)
    lines = (((2.1, 0.), (2.1, .8)), ((2.9, 1.6), (3.9, 1.6)),
             ((4.6, 2.3), (4.6, 4.)), ((3.4, 1.6), (3.4, 2.8)),
             ((.6, 3.4), (2.8, 3.4)))
    distance = np.minimum.reduce([_segment_distance(p, *line) for line in lines]
        + [_arc_distance(p, (2.9, .8), .8, math.pi/2, math.pi),
           _arc_distance(p, (3.9, 2.3), .7, -math.pi/2, 0.),
           _arc_distance(p, (2.8, 2.8), .6, 0., math.pi/2)])
    allowed = np.isfinite(p).all(axis=-1) & (distance <= width_m/2-margin_m+1.e-10)
    # Only the terminal arm's cross-section is cut; a global y-plane would
    # incorrectly clip the neighbouring upper-left passage.
    right_arm = np.abs(p[..., 0]-4.6) <= width_m/2+1.e-10
    left_arm = np.abs(p[..., 1]-3.4) <= width_m/2+1.e-10
    allowed &= ~(right_arm & (p[..., 1] > 4.-terminal_standoff_m+1.e-10))
    allowed &= ~(left_arm & (p[..., 0] < .6+terminal_standoff_m-1.e-10))
    return allowed


def course_point_allowed(x, y, anchor_xy_yaw, width_m=.9,
                         terminal_standoff_m=.5, margin_m=0., mirror_lateral=False):
    return bool(course_allowed_points(np.array((x, y)), anchor_xy_yaw,
                width_m, terminal_standoff_m, margin_m, mirror_lateral))


def _line(a, b):
    n = max(2, int(math.ceil(math.dist(a, b)/.025))+1)
    return np.linspace(a, b, n)


def _arc(center, radius, a, b):
    n = int(math.ceil(radius*abs(b-a)/.025))+1
    t = np.linspace(a, b, n)
    return np.asarray(center)+radius*np.column_stack((np.cos(t), np.sin(t)))


def _figure_routes(standoff):
    stem = np.concatenate((_line((2.1, 0.), (2.1, .8)),
        _arc((2.9, .8), .8, math.pi, math.pi/2), _line((2.9, 1.6), (3.4, 1.6))))
    right = np.concatenate((_line((3.4, 1.6), (3.9, 1.6)),
        _arc((3.9, 2.3), .7, -math.pi/2, 0.), _line((4.6, 2.3), (4.6, 4.-standoff))))
    left = np.concatenate((_line((3.4, 1.6), (3.4, 2.8)),
        _arc((2.8, 2.8), .6, 0., math.pi/2), _line((2.8, 3.4), (.6+standoff, 3.4))))
    return (stem, right, right[::-1], left, left[::-1], stem[::-1])


class CourseExplorer(TurnReturnExplorer):
    """P0 -> J -> right endpoint -> J -> left endpoint -> J -> P0.

    Stage labels retain their original drawing IDs in mirrored layouts.
    Reflection applies about the initial forward axis, before world rotation.
    """
    STAGES = ('to_junction', 'right_outbound', 'right_return',
              'left_outbound', 'left_return', 'home_return')

    def __init__(self, config, course_config=CourseConfig()):
        self.course_config = course_config
        super().__init__(config)
        self._reset_course()

    def _reset_course(self, pose=None):
        self.course_anchor_xy_yaw = None
        self._course_index = 0
        self._course_completed = []
        self._course_routes = None
        self._course_turn_pending = False
        self._course_progress_goal = None
        self._course_latest_pose = None
        self._stuck_since = None
        self._stuck_origin_xy = None
        self._mission_stall_updates = 0
        self._clock_recovery_last_stamp = None
        self._recover_phase = None
        self._recover_back_since = None
        self._recover_target_xy = None
        self._recover_yaw0 = 0.
        self._sweep_index = 0
        self._adaptive_hold_until = -math.inf
        self._course_geometry_cache_key = None
        self._course_geometry_cache = None
        if pose is not None:
            self._anchor_course(pose)

    def reset(self, start_pose=None):
        super().reset(start_pose)
        self._reset_course(start_pose)

    def _anchor_course(self, pose):
        self.course_anchor_xy_yaw = (float(pose.x), float(pose.y), float(pose.yaw))
        self.home_xy = (float(pose.x), float(pose.y))
        self._initial_heading_yaw = float(pose.yaw)
        self._departure_heading = float(pose.yaw)
        self._trail = [self.home_xy]
        self._course_routes = tuple(_from_figure(p, self.course_anchor_xy_yaw,
                                               self.course_config.mirror_lateral)
            for p in _figure_routes(self.course_config.terminal_standoff_m))
        self.entry_gate.reset(pose)

    def point_allowed(self, x, y, margin_m=0.):
        if self.course_anchor_xy_yaw is None:
            return False
        return course_point_allowed(x, y, self.course_anchor_xy_yaw,
            self.course_config.width_m, self.course_config.terminal_standoff_m,
            margin_m, self.course_config.mirror_lateral)

    def _fallback_armed(self):
        """Fallback advice is disabled during the fixed 180° turnarounds."""
        return (self.course_config.fallback_motion
                and not self._course_turn_pending
                and self.mission_phase != 'turnaround')

    def _fallback_decision(self, pose, reason, stamp):
        """Map-blocked advice that keeps moving along the drawn course route.

        Occupancy inflation, unknown cells or an anchor offset must not zero
        the advice: steer to the next pre-clipped route point so terminal stop
        planes still bound fallback motion. Speed stays capped downstream."""
        if self._stuck_since is None:
            self._stuck_since = stamp
            self._stuck_origin_xy = (pose.x, pose.y)
        route = self._course_routes[self._course_index]
        nearest = int(np.argmin(np.linalg.norm(route-(pose.x, pose.y), axis=1)))
        lookahead = self.course_config.fallback_lookahead_m
        waypoint = None
        for point in route[nearest:]:
            if math.dist((point[0], point[1]), (pose.x, pose.y)) >= lookahead:
                waypoint = (float(point[0]), float(point[1]))
                break
        if waypoint is None:
            waypoint = (float(route[-1][0]), float(route[-1][1]))
        self._return_path = np.asarray(((pose.x, pose.y), waypoint), dtype=float)
        self._return_plan_stamp = None
        self._course_progress_goal = waypoint
        self._return_goal_xy = (float(route[-1][0]), float(route[-1][1]))
        self._return_goal_kind = 'course'
        self.mission_phase = 'course_'+self.STAGES[self._course_index]
        return ExplorationDecision(ExplorationState.TRACK, waypoint,
            self._return_path.copy(), 0, self.grid.known_fraction, False, reason, 0.)

    def _enter_recovery(self, pose):
        """Back away from the blockage, then sweep yaw to re-map around it."""
        self._stuck_since = None
        self._recover_back_since = None
        target = None
        back = self.course_config.recover_back_m
        if back > 0:
            for point in reversed(self._trail[:-1]):
                if (math.dist((pose.x, pose.y), point) >= back
                        and self.point_allowed(*point)):
                    target = (float(point[0]), float(point[1]))
                    break
            if target is None:
                behind = (pose.x-math.cos(pose.yaw)*back,
                          pose.y-math.sin(pose.yaw)*back)
                if self.point_allowed(*behind):
                    target = behind
        self._recover_target_xy = target
        self._recover_yaw0 = float(pose.yaw)
        self._sweep_index = 0
        self._recover_phase = 'back' if target is not None else 'sweep'

    def _exit_recovery(self):
        self._recover_phase = None
        self._recover_back_since = None
        self._recover_target_xy = None
        self._stuck_since = None
        self._stuck_origin_xy = None
        self._sweep_index = 0

    def _adopt_scan_epoch(self):
        """Keep spatial progress while discarding timers from an old clock."""
        self._exit_recovery()
        self._return_plan_stamp = None
        self._adaptive_hold_until = -math.inf
        self._end_since = None

    def _cancel_displaced_turn(self, pose):
        """A supervisor may move the robot while ignoring our turning advice.

        Preserve the completed endpoint and return stage, but do not carry a
        fixed turn at the old endpoint into a different part of the corridor.
        The next local route is recomputed from the actual pose.
        """
        if (not self._course_turn_pending or self._turn_origin is None
                or math.dist((pose.x, pose.y), self._turn_origin) <= .30):
            return
        self._course_turn_pending = False
        self._turn_yaw = None
        self._turn_origin = None
        self._turn_start_yaw = None
        self._turn_direction = 0
        self._turn_done = False
        self._return_path = np.empty((0, 2))
        self._return_plan_stamp = None
        self._course_progress_goal = None
        self._exit_recovery()
        self.mission_phase = 'course_'+self.STAGES[self._course_index]

    def _recover_decision(self, pose, stamp):
        if self._course_turn_pending or self.mission_phase == 'turnaround':
            self._exit_recovery()
            return None
        if self._recover_phase == 'back':
            if self._recover_back_since is None:
                self._recover_back_since = stamp
            timed_out = (stamp-self._recover_back_since
                         >= self.course_config.recover_back_timeout_s)
            if (not timed_out and math.dist((pose.x, pose.y),
                    self._recover_target_xy) > self.course_config.goal_tolerance_m):
                return ExplorationDecision(ExplorationState.TRACK, self._recover_target_xy,
                    np.asarray(((pose.x, pose.y), self._recover_target_xy)), 0,
                    self.grid.known_fraction, False, 'course_recover_back_up', 0., 'back_up')
            # Reached the retreat point, or the motion side cannot back up
            # (e.g. negative vx clamped): never block the recovery on it.
            self._recover_back_since = None
            self._recover_phase = 'sweep'
            self._recover_yaw0 = float(pose.yaw)
            self._sweep_index = 0
        sweep = math.radians(self.course_config.recover_sweep_deg)
        offsets = (sweep, -sweep, 0.)
        tolerance = math.radians(self.config.turnaround_tolerance_deg)
        while self._sweep_index < len(offsets):
            target_yaw = angle_error(self._recover_yaw0+offsets[self._sweep_index], 0.)
            error = angle_error(target_yaw, pose.yaw)
            if abs(error) > tolerance:
                return ExplorationDecision(ExplorationState.TRACK, (pose.x, pose.y),
                    np.empty((0, 2)), 0, self.grid.known_fraction, False,
                    'course_recover_scan_sweep', 0., 'turn_in_place', target_yaw,
                    tolerance, 1 if error > 0 else -1)
            self._sweep_index += 1
        self._exit_recovery()
        return None

    def mission_metadata(self, include_ledger=True):
        result = super().mission_metadata()
        result.update(course_enabled=True, course_anchor_xy_yaw=self.course_anchor_xy_yaw,
            course_mirror_lateral=self.course_config.mirror_lateral,
            course_observed_turn_space_required=self.course_config.require_observed_turn_space,
            course_width_m=self.course_config.width_m,
            course_terminal_standoff_m=self.course_config.terminal_standoff_m,
            course_goal_tolerance_m=self.course_config.goal_tolerance_m,
            course_fallback_motion=self.course_config.fallback_motion,
            course_fallback_lookahead_m=self.course_config.fallback_lookahead_m,
            course_adaptive_radius_enabled=self.course_config.adaptive_radius_enabled,
            course_recover_enabled=self.course_config.recover_enabled,
            course_stage=('complete' if self.mission_phase == 'home_reached'
                          else self.STAGES[self._course_index]),
            course_completed_terminals=list(self._course_completed),
            course_task_goal_xy=(None if self._course_routes is None else
                                self._course_routes[self._course_index][-1].tolist()))
        return result

    def _planning_snapshot(self, raw=None):
        raw = self.grid.snapshot() if raw is None else raw
        if self.course_anchor_xy_yaw is None:
            return raw
        physical, _ = self._geometry_masks(raw)
        # This is a separate planning copy. The published/accumulated map is
        # never seeded from the drawing; UNKNOWN is never promoted to FREE.
        cells = raw.classification.copy()
        probability = raw.probability.copy()
        cells[~physical] = OCCUPIED
        probability[~physical] = 1.
        return GridMapSnapshot(probability=probability, observed=raw.observed.copy(),
            classification=cells, resolution_m=raw.resolution_m, origin_xy=raw.origin_xy)

    def _geometry_masks(self, snapshot):
        """Cache only fixed task geometry, never observations or inflation.

        Expanding/rebasing the grid or changing its resolution, mission anchor
        or any course option invalidates both masks. Live occupied cells and
        traversability are still recomputed for every scan.
        """
        key = (tuple(snapshot.shape), tuple(snapshot.origin_xy),
               float(snapshot.resolution_m), tuple(self.course_anchor_xy_yaw),
               self.course_config)
        if key != self._course_geometry_cache_key:
            rows, columns = np.indices(snapshot.shape)
            points = np.stack((snapshot.origin_xy[0]+(columns+.5)*snapshot.resolution_m,
                               snapshot.origin_xy[1]+(rows+.5)*snapshot.resolution_m), axis=-1)
            physical = course_allowed_points(points, self.course_anchor_xy_yaw,
                self.course_config.width_m, 0., mirror_lateral=self.course_config.mirror_lateral)
            stop_planes = course_allowed_points(points, self.course_anchor_xy_yaw,
                self.course_config.width_m, self.course_config.terminal_standoff_m
                - snapshot.resolution_m/math.sqrt(2.),
                mirror_lateral=self.course_config.mirror_lateral)
            physical.setflags(write=False)
            stop_planes.setflags(write=False)
            self._course_geometry_cache = (physical, stop_planes)
            self._course_geometry_cache_key = key
        return self._course_geometry_cache

    def _course_layers(self, traversability=None):
        snapshot = self._planning_snapshot()
        mask = traversable_mask(snapshot, traversability or self.config.traversability)
        # A metric stop plane can pass through a cell containing the exact
        # goal/pose. Keep such boundary cells; actual route points are clipped
        # below and the continuous pose/output guard is never relaxed.
        _, stop_planes = self._geometry_masks(snapshot)
        mask &= stop_planes
        return snapshot, mask

    def _clip_route_to_stop_planes(self, points):
        figure = _to_figure(points, self.course_anchor_xy_yaw, self.course_config.mirror_lateral)
        half = self.course_config.width_m/2
        right = np.abs(figure[..., 0]-4.6) <= half+1.e-10
        left = np.abs(figure[..., 1]-3.4) <= half+1.e-10
        figure[..., 1] = np.where(right, np.minimum(figure[..., 1],
            4.-self.course_config.terminal_standoff_m), figure[..., 1])
        figure[..., 0] = np.where(left, np.maximum(figure[..., 0],
            .6+self.course_config.terminal_standoff_m), figure[..., 0])
        return _from_figure(figure, self.course_anchor_xy_yaw, self.course_config.mirror_lateral)

    def _centered_waypoint(self, snapshot, mask, pose, waypoint):
        """Nudge the tracking waypoint to the middle of its contiguous free lane.

        Counters drawing/anchor offsets: the immediate target follows the
        centre of the actually observed free band, never crossing an obstacle
        and never shifting more than ``center_max_shift_m``."""
        dx, dy = waypoint[0]-pose.x, waypoint[1]-pose.y
        forward_distance = math.hypot(dx, dy)
        if forward_distance < .15:
            return waypoint
        fx, fy = dx/forward_distance, dy/forward_distance
        lx, ly = -fy, fx
        samples = np.arange(-.45, .451, .05)
        traversable = []
        for lateral in samples:
            cell = snapshot.world_to_cell((pose.x+fx*.45+lx*float(lateral),
                                           pose.y+fy*.45+ly*float(lateral)))
            traversable.append(cell is not None and mask[cell])
        lateral_waypoint = dx*lx+dy*ly
        index = int(np.clip(np.searchsorted(samples, lateral_waypoint), 0, len(samples)-1))
        if not traversable[index]:
            return waypoint
        low, high = index, index
        while low > 0 and traversable[low-1]:
            low -= 1
        while high < len(samples)-1 and traversable[high+1]:
            high += 1
        if high-low < 2:
            return waypoint
        centered_lateral = float((samples[low]+samples[high])/2)
        shift = centered_lateral-lateral_waypoint
        if abs(shift) <= .02 or abs(shift) > self.course_config.center_max_shift_m:
            return waypoint
        target = (pose.x+fx*.45+lx*centered_lateral,
                  pose.y+fy*.45+ly*centered_lateral)
        cell = snapshot.world_to_cell(target)
        if cell is None or not mask[cell]:
            return waypoint
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not traversable_line_of_sight(mask, start, cell):
            return waypoint
        # A free endpoint does not prove that the new chord stays inside the
        # bent course or behind an open-end stop plane. Check its continuous
        # geometry after the lateral shift, in addition to the inflated grid.
        chord = _line((pose.x, pose.y), target)
        if not np.all(course_allowed_points(chord, self.course_anchor_xy_yaw,
                self.course_config.width_m, self.course_config.terminal_standoff_m,
                mirror_lateral=self.course_config.mirror_lateral)):
            return waypoint
        return target

    def update(self, pose, scan, upper_open_fraction=None):
        scan.validate()
        if not all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw)):
            raise ValueError('course pose must be finite')
        if self._last_mission_stamp is not None and scan.stamp_s <= self._last_mission_stamp:
            if (self._clock_recovery_last_stamp is not None
                    and scan.stamp_s > self._clock_recovery_last_stamp):
                self._mission_stall_updates += 1
            else:
                self._mission_stall_updates = 1
            self._clock_recovery_last_stamp = scan.stamp_s
            if self._mission_stall_updates > 5:
                # The scan clock settled at a lower epoch (driver restart):
                # adopt it only after observing progress on that clock, and
                # never compare its timestamps with old recovery deadlines.
                self._mission_stall_updates = 0
                self._clock_recovery_last_stamp = None
                self._adopt_scan_epoch()
            else:
                return self._stop('mission_scan_time_not_advancing')
        else:
            self._mission_stall_updates = 0
            self._clock_recovery_last_stamp = None
        self._last_mission_stamp = scan.stamp_s
        if self.course_anchor_xy_yaw is None:
            self._anchor_course(pose)
        self._course_latest_pose = pose
        self.grid.update_scan(pose, scan)
        if self.mission_phase == 'stopped':
            return self._stop(self._completion_reason or 'course_external_stop', complete=True)
        if self.mission_phase == 'home_reached':
            return self._stop('home_reached', complete=True)
        if math.dist((pose.x, pose.y), self._trail[-1]) >= .15:
            self._trail.append((float(pose.x), float(pose.y)))
        self._cancel_displaced_turn(pose)
        # Arrival is a mission event, not a property of the current pose cell.
        # In the fallback profile the measured endpoint geometry is enough;
        # otherwise a self-occluded endpoint can endlessly emit forward advice.
        destination = tuple(self._course_routes[self._course_index][-1])
        if (self.course_config.fallback_motion and not self._course_turn_pending
                and math.dist((pose.x, pose.y), destination)
                <= self.course_config.goal_tolerance_m+1.e-6):
            self._exit_recovery()
            return self._arrive_stage(pose)
        if self._recover_phase is not None:
            recovery = self._recover_decision(pose, scan.stamp_s)
            if recovery is not None:
                return recovery
        elif self.course_config.recover_enabled and self._stuck_since is not None:
            # A normal slow crawl must not be called stuck just because it
            # cannot cover 20 cm within a one-second recovery window.
            if math.dist((pose.x, pose.y), self._stuck_origin_xy) >= .03:
                self._stuck_since = scan.stamp_s
                self._stuck_origin_xy = (pose.x, pose.y)
            elif scan.stamp_s-self._stuck_since >= self.course_config.recover_stuck_s:
                self._enter_recovery(pose)
                if self._recover_phase is not None:
                    recovery = self._recover_decision(pose, scan.stamp_s)
                    if recovery is not None:
                        return recovery
        if not self.point_allowed(pose.x, pose.y):
            if self._fallback_armed():
                return self._fallback_decision(pose, 'course_fallback_outside_allowed_region', scan.stamp_s)
            return self._stop('course_pose_outside_allowed_region_or_terminal_stop_line')
        if self.grid.scan_count < self.config.bootstrap_scans:
            return self._stop('course_collecting_initial_scans')
        decision = self._course_decision(pose, scan.stamp_s)
        if not decision.reason.startswith('course_fallback_'):
            self._stuck_since = None
        return decision

    def _arrive_stage(self, pose):
        stage = self._course_index
        self._return_path = np.empty((0, 2))
        self._return_plan_stamp = None
        self._course_progress_goal = None
        if stage == 5:
            self.mission_phase = 'home_reached'
            return self._stop('home_reached', complete=True)
        self._course_index += 1
        if stage in (1, 3):
            name = 'right' if stage == 1 else 'left'
            self._course_completed.append(name)
            self._course_turn_pending = True
            self._turn_start_yaw = float(pose.yaw)
            self._turn_yaw = angle_error(pose.yaw+math.pi, 0.)
            self._turn_origin = (pose.x, pose.y)
            self._turn_direction = -1 if self.course_config.mirror_lateral else 1
            self._turn_done = False
            self._return_trigger = 'course_'+name+'_endpoint_reached'
            self.mission_phase = 'turnaround'
        else:
            self.mission_phase = 'course_'+self.STAGES[self._course_index]
        return replace(self._stop('course_stage_reached_'+self.STAGES[stage]),
                       state=ExplorationState.BOOTSTRAP)

    def _progress_path(self, snapshot, mask, pose, start):
        route = self._course_routes[self._course_index]
        final = tuple(map(float, route[-1]))
        multiplier = path_clearance_cost_multiplier(mask, snapshot.resolution_m,
            self.config.planner.path_clearance_target_m,
            self.config.planner.path_clearance_weight)
        distances, parents = dijkstra_grid(mask, start, snapshot.resolution_m, multiplier)
        goal = snapshot.world_to_cell(final)
        if goal is not None and mask[goal] and math.isfinite(distances[goal]):
            # A known-free route can be used even if this entire arm has no
            # remaining frontier. This is task traversal, not frontier count.
            target = final
        else:
            # A missing ray on the drawing's centreline must not hide an
            # actually observed route around it. Keep the goal on this stage's
            # centreline, but use connectivity through the inflated FREE map,
            # not continuity of centreline samples, as reachability evidence.
            # An isolated visible island beyond an unknown gap still has
            # infinite Dijkstra cost and can never become a progress goal.
            nearest = int(np.argmin(np.linalg.norm(route-(pose.x, pose.y), axis=1)))
            target = None
            for point in route[nearest:]:
                cell = snapshot.world_to_cell(point)
                if cell is None or not mask[cell] or not math.isfinite(distances[cell]):
                    continue
                target = tuple(map(float, point))
            if target is None or math.dist(target, (pose.x, pose.y)) <= self.course_config.goal_tolerance_m:
                return None
            goal = snapshot.world_to_cell(target)
        cells = reconstruct_path(parents, start, goal)
        if not len(cells):
            return None
        path = self._clip_route_to_stop_planes(path_to_world(snapshot, cells))
        path[-1] = target
        self._course_progress_goal = target
        self._return_goal_xy = final
        self._return_goal_kind = 'course'
        return path

    def _traversability_candidates(self, stamp):
        normal = self.config.traversability
        if not self.course_config.adaptive_radius_enabled:
            return [normal]
        reduced = replace(normal, robot_radius_m=self.course_config.reduced_robot_radius_m,
                          safety_margin_m=self.course_config.reduced_safety_margin_m)
        return [reduced, normal] if stamp < self._adaptive_hold_until else [normal, reduced]

    def _course_decision(self, pose, stamp):
        failure = 'course_pose_not_in_inflated_known_free_space'
        for traversability in self._traversability_candidates(stamp):
            snapshot, mask = self._course_layers(traversability)
            decision, failure = self._course_attempt(pose, stamp, snapshot, mask)
            if decision is not None:
                if traversability is not self.config.traversability:
                    # Hold for a bounded interval, then retry the real radius.
                    # Refreshing on each reduced-radius frame locks it forever.
                    if stamp >= self._adaptive_hold_until:
                        self._adaptive_hold_until = stamp + self.course_config.adaptive_radius_hold_s
                else:
                    self._adaptive_hold_until = -math.inf
                return decision
        fallback_reasons = {
            'course_pose_not_in_inflated_known_free_space': 'course_fallback_pose_not_in_known_free_space',
            'course_waiting_for_known_free_path_to_stage': 'course_fallback_no_known_free_path',
            'course_waiting_for_visible_progress_waypoint': 'course_fallback_no_visible_waypoint'}
        if self._fallback_armed():
            return self._fallback_decision(pose, fallback_reasons[failure], stamp)
        if (self._course_turn_pending
                and not self.course_config.require_observed_turn_space):
            # A blocked or unknown pose cell must not freeze a fixed 180°
            # turnaround: with the strict observed-turn-space option off, the
            # turn itself needs no traversability.
            tolerance = math.radians(self.config.turnaround_tolerance_deg)
            error = abs(angle_error(self._turn_yaw, pose.yaw))
            if error > tolerance:
                self.mission_phase = 'turnaround'
                destination = tuple(self._course_routes[self._course_index][-1])
                return ExplorationDecision(ExplorationState.TRACK, destination,
                    np.empty((0, 2)), 0, self.grid.known_fraction, False,
                    'turnaround_fixed_180', 0., 'turn_in_place',
                    self._turn_yaw, tolerance, self._turn_direction)
            self._course_turn_pending = False
            self._turn_done = True
            self.mission_phase = 'course_'+self.STAGES[self._course_index]
        return self._stop(failure)

    def _course_attempt(self, pose, stamp, snapshot, mask):
        """One planning attempt under one inflation radius.

        Returns ``(decision, failure_reason)``; a ``None`` decision means this
        radius cannot produce motion and the next candidate should be tried."""
        start = snapshot.world_to_cell((pose.x, pose.y))
        start_valid = start is not None and mask[start]
        destination = tuple(self._course_routes[self._course_index][-1])
        goal = snapshot.world_to_cell(destination)
        distance_to_destination = math.dist((pose.x, pose.y), destination)
        if self.course_config.fallback_motion:
            # Fallback profiles trust the task geometry for arrival; blocked or
            # unknown cells at the terminal must not strand the mission there.
            arrived = distance_to_destination <= self.course_config.goal_tolerance_m+1.e-6
        else:
            arrived = (start_valid and goal is not None and mask[goal]
                and distance_to_destination <= self.course_config.goal_tolerance_m+1.e-6
                and traversable_line_of_sight(mask, start, goal))
        if arrived and not self._course_turn_pending:
            return self._arrive_stage(pose), None
        if self._course_turn_pending:
            if (self.course_config.require_observed_turn_space
                    and not self._rotation_space_known_free(snapshot, pose)):
                return self._stop('turnaround_space_not_known_free'), None
            tolerance = math.radians(self.config.turnaround_tolerance_deg)
            if abs(angle_error(self._turn_yaw, pose.yaw)) > tolerance:
                self.mission_phase = 'turnaround'
                # Geometry fields still describe the return stage, while the
                # existing motion mode supplies vx=0 and the fixed yaw target.
                return ExplorationDecision(ExplorationState.TRACK, destination,
                    np.empty((0, 2)), 0, self.grid.known_fraction, False,
                    'turnaround_fixed_180', 0., 'turn_in_place',
                    self._turn_yaw, tolerance, self._turn_direction), None
            self._course_turn_pending = False
            self._turn_done = True
            self.mission_phase = 'course_'+self.STAGES[self._course_index]
        if not start_valid:
            return None, 'course_pose_not_in_inflated_known_free_space'
        previous = [snapshot.world_to_cell(p) for p in self._return_path]
        valid = bool(previous) and all(c is not None and mask[c] for c in previous)
        close = (bool(len(self._return_path)) and float(np.min(np.linalg.norm(
            self._return_path-(pose.x, pose.y), axis=1))) <= .20)
        near_progress = (self._course_progress_goal is not None and
            math.dist((pose.x, pose.y), self._course_progress_goal) <= .15)
        if (not valid or not close or near_progress or self._return_plan_stamp is None
                or stamp-self._return_plan_stamp >= self.config.return_replan_period_s):
            path = self._progress_path(snapshot, mask, pose, start)
            if path is None:
                self._return_path = np.empty((0, 2))
                self._return_plan_stamp = None
                return None, 'course_waiting_for_known_free_path_to_stage'
            self._return_path = path
            self._return_plan_stamp = stamp
        index = int(np.argmin(np.linalg.norm(self._return_path-(pose.x, pose.y), axis=1)))
        cells = [start]
        for point in self._return_path[index:]:
            cell = snapshot.world_to_cell(point)
            if cell != cells[-1]:
                cells.append(cell)
        cells = np.asarray(cells, dtype=np.int32)
        final = self._course_progress_goal
        final_cell = snapshot.world_to_cell(final)
        # Exact short final chords must not be discarded by the old 25 cm
        # minimum waypoint distance, or a 10 cm arrival tolerance can deadlock.
        if (math.dist((pose.x, pose.y), final) <= self.config.planner.waypoint_lookahead_m
                and traversable_line_of_sight(mask, start, final_cell)):
            waypoint = final
        else:
            waypoint = traversable_lookahead_waypoint(snapshot, mask, cells,
                self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
                minimum_distance_m=0.)
            if waypoint is not None:
                waypoint = tuple(self._clip_route_to_stop_planes(np.asarray(waypoint)))
        if waypoint is None or math.dist((pose.x, pose.y), waypoint) <= .01:
            return None, 'course_waiting_for_visible_progress_waypoint'
        if self.course_config.center_waypoints:
            waypoint = self._centered_waypoint(snapshot, mask, pose, waypoint)
        self.mission_phase = 'course_'+self.STAGES[self._course_index]
        return ExplorationDecision(ExplorationState.TRACK, waypoint,
            self._return_path.copy(), 0, self.grid.known_fraction, False,
            'course_tracking_'+self.STAGES[self._course_index], 0.), None


__all__ = ['CourseConfig', 'CourseExplorer', 'course_point_allowed', 'course_allowed_points']
