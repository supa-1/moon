"""Dead-end confirmation, explicit alignment and known-free return guidance.

No robot transport is present. A persistent geometric dead end is not proof
that every branch of a cave has been explored. The home pose belongs to this
continuous localization session only.
"""
from dataclasses import replace
import math

import numpy as np

from .controller import FrontierExplorer
from .branch_memory import choose_branch
from .frontier import extract_frontier_clusters
from .planning import (astar_path, dijkstra_grid, reconstruct_path, path_to_world,
                       select_frontier, traversable_line_of_sight,
                       traversable_lookahead_waypoint)
from .planning_window import bounded_planning_layers
from .traversability import traversable_mask
from .types import FREE, ExplorationDecision, ExplorationState


def angle_error(target, current):
    return math.atan2(math.sin(target-current), math.cos(target-current))


class TurnReturnExplorer(FrontierExplorer):
    def __init__(self, config):
        super().__init__(config)
        self._reset_mission()

    def _reset_mission(self, pose=None):
        self.home_xy = None if pose is None else (float(pose.x), float(pose.y))
        self.mission_phase = 'exploring'
        self._last_mission_stamp = None
        self._end_since = None
        self._departure_heading = None if pose is None else float(pose.yaw)
        self._trail = [] if pose is None else [self.home_xy]
        self._return_path = np.empty((0, 2), dtype=float)
        self._return_plan_stamp = None
        self._turn_yaw = None
        self._turn_origin = None
        self._turn_direction = 0
        self._turn_done = False
        self._return_trigger = None
        self._turn_start_yaw = None
        self._return_goal_xy = None
        self._return_goal_kind = 'home'
        self._branch_target = None
        self._ever_departed = False

    def reset(self, start_pose=None):
        super().reset(start_pose)
        self._reset_mission(start_pose)

    def request_stop(self, reason):
        super().request_stop(reason)
        self.mission_phase = 'stopped'

    def mission_metadata(self, include_ledger=True):
        return dict(mission_phase=self.mission_phase,
                    return_home_enabled=self.config.return_home_enabled,
                    home_xy=self.home_xy,
                    home_tolerance_m=self.config.return_home_tolerance_m,
                    dead_end_evidence_s=(0. if self._end_since is None else
                        max(0., self._last_mission_stamp-self._end_since)),
                    return_trigger=self._return_trigger,
                    turnaround_fixed_180=self.config.turnaround_fixed_180,
                    turn_start_yaw_rad=self._turn_start_yaw,
                    turn_locked_target_yaw_rad=self._turn_yaw,
                    resume_unexplored_branches=self.config.resume_unexplored_branches,
                    return_goal_kind=self._return_goal_kind,
                    return_goal_xy=self._return_goal_xy,
                    selected_branch_frontier_xy=(None if self._branch_target is None
                                                  else self._branch_target.frontier_xy),
                    recorded_pose_count=len(self._trail),
                    restart_resume_supported=False)

    def _stop(self, reason, complete=False):
        return ExplorationDecision(
            ExplorationState.COMPLETE if complete else ExplorationState.FAILED,
            None, np.empty((0, 2)), 0, self.grid.known_fraction, True, reason, 0.)

    def update(self, pose, scan, upper_open_fraction=None):
        if not self.config.return_home_enabled:
            return super().update(pose, scan, upper_open_fraction)
        scan.validate()
        if not all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw)):
            raise ValueError('mission pose must be finite')
        if self._last_mission_stamp is not None:
            gap = scan.stamp_s-self._last_mission_stamp
            if gap <= 0:
                self._end_since = None
                return self._stop('mission_scan_time_not_advancing')
            if gap > self.config.return_scan_gap_s:
                self._end_since = None
        self._last_mission_stamp = scan.stamp_s
        if self.home_xy is None:
            self.home_xy = (float(pose.x), float(pose.y))
            self._departure_heading = float(pose.yaw)
            self._trail.append(self.home_xy)
        if math.hypot(pose.x-self.home_xy[0], pose.y-self.home_xy[1]) >= self.config.return_min_departure_m:
            self._ever_departed = True
        if self.mission_phase not in ('stopped', 'home_reached'):
            previous = self._trail[-1]
            if math.hypot(pose.x-previous[0], pose.y-previous[1]) >= .15:
                # Travel direction survives in-place rotations during collection.
                if self.mission_phase in ('exploring', 'confirming_end', 'exploring_branch'):
                    self._departure_heading = math.atan2(pose.y-previous[1], pose.x-previous[0])
                self._trail.append((float(pose.x), float(pose.y)))
        if self.mission_phase == 'stopped':
            return super().update(pose, scan, upper_open_fraction)
        if self.mission_phase == 'home_reached':
            self.grid.update_scan(pose, scan)
            return self._stop('home_reached', complete=True)
        if self.mission_phase in ('turnaround', 'returning', 'return_blocked',
                                  'backtracking_to_junction', 'exploring_branch'):
            self.grid.update_scan(pose, scan)
            return self._return_decision(pose, scan.stamp_s)

        # Coverage exhaustion must be re-evaluated during confirmation, not
        # latched by one empty local window. Explicit external stops stay latched.
        if self._completion_reason and self._completion_reason.startswith('coverage_complete'):
            self._completion_reason = None
        decision = super().update(pose, scan, upper_open_fraction)
        departed = math.hypot(pose.x-self.home_xy[0], pose.y-self.home_xy[1]) >= self.config.return_min_departure_m
        if self.config.resume_unexplored_branches:
            departed = self._ever_departed
        closed = departed and self._forward_wall_observed(pose, scan)
        candidate = closed and self._would_backtrack_or_finish(pose, decision)
        if candidate:
            alternative = self._forward_alternative(pose)
            if alternative is not None:
                candidate = False
                decision = alternative
        if not candidate:
            self._end_since = None
            self.mission_phase = 'exploring'
            return decision
        if self._end_since is None:
            self._end_since = scan.stamp_s
        self.mission_phase = 'confirming_end'
        if scan.stamp_s-self._end_since < self.config.dead_end_confirmation_s:
            return self._stop('confirming_dead_end')
        self._return_trigger = 'persistent_closed_front_without_forward_route'
        self._completion_reason = None
        self.entry_gate.released = True  # Return is allowed even in a short cave.
        self._initialize_return(pose)
        self.mission_phase = 'turnaround'
        return self._return_decision(pose, scan.stamp_s)

    def _planning_snapshot(self):
        """Planning view; subclasses may restrict it without changing stored scans."""
        return self.grid.snapshot()

    def _initialize_return(self, pose):
        self._return_goal_xy = self.home_xy
        self._return_goal_kind = 'home'
        self._branch_target = None
        if self.config.resume_unexplored_branches:
            snapshot = self._planning_snapshot()
            mask = traversable_mask(snapshot, self.config.traversability)
            self._branch_target = choose_branch(snapshot, mask, pose, self._trail,
                self.home_xy, self.initial_heading_yaw, self.config)
            if self._branch_target is not None:
                self._return_goal_xy = self._branch_target.junction_xy
                self._return_goal_kind = 'junction'
        self._return_path = np.empty((0, 2))
        self._return_plan_stamp = None
        self._turn_done = False
        self._turn_start_yaw = float(pose.yaw)
        self._turn_origin = (pose.x, pose.y)
        # This target is captured ONCE. Replanning, collection motion and TF
        # yaw updates cannot shift the requested half-turn target.
        self._turn_yaw = (angle_error(self._turn_start_yaw+math.pi, 0.)
                          if self.config.turnaround_fixed_180 else None)
        self._turn_direction = 1 if self.config.turnaround_fixed_180 else 0

    def _goal_reached(self):
        if self._return_goal_kind == 'junction':
            self._return_goal_kind = 'branch_frontier'
            self._return_goal_xy = self._branch_target.frontier_xy
            self._return_path = np.empty((0, 2))
            self._return_plan_stamp = None
            self.mission_phase = 'exploring_branch'
            return replace(self._stop('junction_reached_entering_unexplored_branch'),
                           state=ExplorationState.BOOTSTRAP)
        if self._return_goal_kind == 'branch_frontier':
            # Keep map, home, initial heading and actual travel history.
            # Only stale local goals and end-confirmation state are cleared.
            self._completion_reason = None
            self._path_xy = np.empty((0, 2))
            self._waypoint_xy = None
            self._active_frontier_xy = None
            self._updates_since_plan = self.config.planner.replan_interval_updates
            self._end_since = None
            self._branch_target = None
            self._return_goal_xy = None
            self._return_goal_kind = 'none'
            self.mission_phase = 'exploring'
            return replace(self._stop('branch_entered_resume_exploration'),
                           state=ExplorationState.BOOTSTRAP)
        self.mission_phase = 'home_reached'
        return self._stop('home_reached', complete=True)

    def _forward_wall_observed(self, pose, scan):
        world = np.asarray(scan.angles_rad) + pose.yaw - self._departure_heading
        relative = np.arctan2(np.sin(world), np.cos(world))
        sector = np.abs(relative) <= math.radians(30.)
        ranges = np.asarray(scan.ranges_m)[sector]
        # No return/NaN/inf must never count as a wall. Require angular coverage
        # and observed short returns in at least 80% of the complete sector.
        covered = relative[sector]
        if ranges.size < 5 or not (np.any(covered < -.2) and np.any(covered > .2)):
            return False
        hit = (np.isfinite(ranges) & (ranges > 0.)
               & (ranges < scan.max_range_m)
               & (ranges <= self.config.dead_end_wall_distance_m))
        return np.count_nonzero(hit) >= .8*ranges.size

    def _would_backtrack_or_finish(self, pose, decision):
        if decision.waypoint_xy is not None and not decision.should_stop:
            dx, dy = decision.waypoint_xy[0]-pose.x, decision.waypoint_xy[1]-pose.y
            return abs(angle_error(math.atan2(dy, dx), self._departure_heading)) >= math.radians(120.)
        return (decision.reason.startswith('coverage_complete')
                or decision.reason in ('entry_waiting_for_forward_frontier',
                    'entry_no_known_free_path_to_forward_frontier',
                    'frontiers_have_no_waypoint_beyond_minimum_distance',
                    'frontiers_have_no_known_free_path'))

    def _forward_alternative(self, pose):
        """Do not declare a dead end while a side bend has a usable route."""
        snapshot = self._planning_snapshot()
        if self.config.planning_window_size_m is not None:
            snapshot, mask = bounded_planning_layers(snapshot, (pose.x, pose.y),
                self.config.planning_window_size_m, self.config.traversability)
        else:
            mask = traversable_mask(snapshot, self.config.traversability)
        travel, targets = self.entry_gate.masks(snapshot, pose)
        mask &= travel
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not mask[start]:
            return None
        costs, parents = dijkstra_grid(mask, start, snapshot.resolution_m)
        clusters = extract_frontier_clusters(snapshot, np.isfinite(costs) & targets,
            mask, replace(self.config.frontier, min_cluster_cells=1))
        forward = []
        for cluster in clusters:
            if self._frontier_is_blacklisted(cluster.centroid_xy):
                continue
            cells = reconstruct_path(parents, start, cluster.representative_cell)
            waypoint = traversable_lookahead_waypoint(snapshot, mask, cells,
                self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
                minimum_distance_m=self.config.planner.minimum_waypoint_distance_m)
            if waypoint is None:
                continue
            bearing = math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x)
            if abs(angle_error(bearing, self._departure_heading)) < math.radians(120.):
                forward.append(cluster)
        if not forward:
            return None
        plan = select_frontier(snapshot, mask, pose, start, forward, self.config.planner)
        if plan is None:
            return None
        self._path_xy = path_to_world(snapshot, plan.path_cells)
        self._waypoint_xy = traversable_lookahead_waypoint(snapshot, mask, plan.path_cells,
            self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
            minimum_distance_m=self.config.planner.minimum_waypoint_distance_m)
        self._active_frontier_xy = plan.cluster.centroid_xy
        self._updates_since_plan = 0
        return self._decision(state=ExplorationState.TRACK, should_stop=False,
                              reason='exploring_available_bend')

    def _blocked(self, reason):
        self.mission_phase = 'return_blocked'
        self._return_path = np.empty((0, 2))
        self._return_plan_stamp = None
        return self._stop(reason)

    def _rotation_space_known_free(self, snapshot, pose):
        # The circumscribed footprint fits at all yaw angles. Include cell
        # half-diagonal so unknown cells touched by the footprint also block.
        radius = self.config.traversability.robot_radius_m + self.config.traversability.safety_margin_m
        extent = radius + snapshot.resolution_m/math.sqrt(2.)
        cell = snapshot.world_to_cell((pose.x, pose.y))
        count = int(math.ceil(extent/snapshot.resolution_m))+1
        for row in range(cell[0]-count, cell[0]+count+1):
            for col in range(cell[1]-count, cell[1]+count+1):
                x = snapshot.origin_xy[0] + (col+.5)*snapshot.resolution_m
                y = snapshot.origin_xy[1] + (row+.5)*snapshot.resolution_m
                if math.hypot(x-pose.x, y-pose.y) > extent:
                    continue
                if not (0 <= row < snapshot.shape[0] and 0 <= col < snapshot.shape[1]
                        and snapshot.classification[row, col] == FREE):
                    return False
        return True

    def _return_decision(self, pose, stamp):
        snapshot = self._planning_snapshot()
        mask = traversable_mask(snapshot, self.config.traversability)
        start = snapshot.world_to_cell((pose.x, pose.y))
        destination = self._return_goal_xy or self.home_xy
        goal = snapshot.world_to_cell(destination)
        if start is None or goal is None:
            return self._blocked('return_goal_or_pose_outside_map')
        if not mask[start] or not mask[goal]:
            return self._blocked('return_pose_or_goal_not_traversable')
        goal_tolerance = (self.config.branch_junction_tolerance_m
                          if self._return_goal_kind == 'junction'
                          else self.config.return_home_tolerance_m)
        arrived = (math.hypot(pose.x-destination[0], pose.y-destination[1]) <= goal_tolerance
                   and traversable_line_of_sight(mask, start, goal))
        if arrived and (self._turn_done or not self.config.turnaround_fixed_180):
            return self._goal_reached()

        period = self.config.return_replan_period_s
        old_cells = [snapshot.world_to_cell(p) for p in self._return_path]
        valid = bool(old_cells) and all(c is not None and mask[c] for c in old_cells)
        near = bool(len(self._return_path)) and float(np.min(np.linalg.norm(
            self._return_path-np.asarray((pose.x, pose.y)), axis=1))) <= .25
        if (not valid or not near or self._return_plan_stamp is None
                or stamp-self._return_plan_stamp >= period):
            cells = astar_path(mask, start, goal, snapshot.resolution_m)
            if not len(cells):
                return self._blocked('return_no_known_free_path')
            self._return_path = path_to_world(snapshot, cells)
            self._return_path[-1] = destination
            self._return_plan_stamp = stamp
        index = int(np.argmin(np.linalg.norm(self._return_path-(pose.x, pose.y), axis=1)))
        cells = [start]
        for point in self._return_path[index:]:
            cell = snapshot.world_to_cell(point)
            if cell != cells[-1]:
                cells.append(cell)
        cells = np.asarray(cells, dtype=np.int32)
        waypoint = destination if arrived else traversable_lookahead_waypoint(snapshot, mask, cells,
            self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
            minimum_distance_m=.15)
        if waypoint is None:
            return self._blocked('return_no_visible_waypoint')
        # Use exact destination coordinates for the final chord, after grid LOS.
        if snapshot.world_to_cell(waypoint) == goal:
            waypoint = destination
        route_yaw = math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x)
        if not self._turn_done:
            if not self._rotation_space_known_free(snapshot, pose):
                return self._blocked('turnaround_space_not_known_free')
            if self.config.turnaround_fixed_180:
                if self._turn_yaw is None:
                    # Normally initialized by the confirmed-dead-end transition.
                    self._turn_start_yaw = float(pose.yaw)
                    self._turn_yaw = angle_error(pose.yaw+math.pi, 0.)
                    self._turn_origin = (pose.x, pose.y)
                    self._turn_direction = 1
            elif (self._turn_yaw is None or self._turn_origin is None
                    or math.hypot(pose.x-self._turn_origin[0], pose.y-self._turn_origin[1]) > .25
                    or abs(angle_error(route_yaw, self._turn_yaw)) > math.radians(30.)):
                self._turn_yaw = route_yaw
                self._turn_origin = (pose.x, pose.y)
                self._turn_direction = 1 if angle_error(route_yaw, pose.yaw) >= 0 else -1
            tolerance = math.radians(self.config.turnaround_tolerance_deg)
            if abs(angle_error(self._turn_yaw, pose.yaw)) > tolerance:
                self.mission_phase = 'turnaround'
                return ExplorationDecision(ExplorationState.TRACK, waypoint,
                    path_to_world(snapshot, cells), 0, self.grid.known_fraction, False,
                    ('turnaround_fixed_180' if self.config.turnaround_fixed_180
                     else 'turnaround_to_return_path'), 0., 'turn_in_place',
                    self._turn_yaw, tolerance, self._turn_direction)
            self._turn_done = True
        if arrived:
            return self._goal_reached()
        self.mission_phase = {'home': 'returning', 'junction': 'backtracking_to_junction',
                              'branch_frontier': 'exploring_branch'}[self._return_goal_kind]
        return ExplorationDecision(ExplorationState.TRACK, waypoint,
            path_to_world(snapshot, cells), 0, self.grid.known_fraction, False,
            {'home': 'returning_home', 'junction': 'returning_to_unexplored_junction',
             'branch_frontier': 'entering_unexplored_branch'}[self._return_goal_kind], 0.)
