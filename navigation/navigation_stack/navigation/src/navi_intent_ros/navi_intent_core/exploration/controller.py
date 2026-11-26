# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
# Modified 2026-09-23 for BPX hallway exploration: explicit exit switch / unknown scan handling.
"""Mission-level frontier exploration coordinator with no global target input."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from navi_intent_core.types import Pose2D

from .exit_detection import ExitEvidenceStateMachine
from .entry_gate import EntryGate
from .frontier import extract_frontier_clusters, frontier_mask
from .occupancy import OccupancyGridMap
from .planning import (
    path_to_world,
    select_frontier,
    traversable_line_of_sight,
    traversable_lookahead_waypoint,
)
from .planning_window import bounded_planning_layers
from .traversability import reachable_mask, traversable_mask
from .types import (
    ExitEvidence,
    ExitStatus,
    ExplorationDecision,
    ExplorationState,
    ExplorerConfig,
    FREE,
    GridMapSnapshot,
    LaserScan2D,
    UNCERTAIN,
)


class FrontierExplorer:
    """Fuse scans, select reachable frontiers, and emit temporary waypoints.

    Planning-grid graph search is rate-limited by
    :attr:`PlannerConfig.replan_interval_updates`.  Between replans the current
    path and waypoint are retained unless the map invalidates them or the robot
    reaches the waypoint.
    """

    def __init__(self, config: ExplorerConfig = ExplorerConfig()) -> None:
        self.config = config
        self.grid = OccupancyGridMap(config.map)
        self.exit_detector = ExitEvidenceStateMachine(config.exit)
        self.entry_gate = EntryGate(config.entry_distance_m, config.entry_half_angle_deg)
        self._path_xy = np.empty((0, 2), dtype=np.float64)
        self._waypoint_xy: tuple[float, float] | None = None
        self._updates_since_plan = config.planner.replan_interval_updates
        self._completion_reason: str | None = None
        self._last_frontier_count = 0
        self._last_exit_confidence = 0.0
        self._active_frontier_xy: tuple[float, float] | None = None
        self._blocked_frontiers_xy: list[tuple[float, float]] = []
        self._small_frontier_stall_updates = 0
        self._last_observed_cell_count = 0
        self._using_small_frontier_fallback = False
        self._last_known_reachable_cells = 0
        self._last_planning_shape: tuple[int, int] | None = None
        self._initial_heading_yaw: float | None = None
        self.last_update_timing_s: dict[str, float] = {}

    def reset(self, start_pose: Pose2D | None = None) -> None:
        """Clear mission state and accumulated map evidence."""

        self.grid.reset()
        self.exit_detector.reset(start_pose)
        self.entry_gate.reset(start_pose)
        self._path_xy = np.empty((0, 2), dtype=np.float64)
        self._waypoint_xy = None
        self._updates_since_plan = self.config.planner.replan_interval_updates
        self._completion_reason = None
        self._last_frontier_count = 0
        self._last_exit_confidence = 0.0
        self._active_frontier_xy = None
        self._blocked_frontiers_xy.clear()
        self._small_frontier_stall_updates = 0
        self._last_observed_cell_count = 0
        self._using_small_frontier_fallback = False
        self._last_known_reachable_cells = 0
        self._last_planning_shape = None
        self._initial_heading_yaw = (
            None if start_pose is None else float(start_pose.yaw)
        )
        self.last_update_timing_s = {}

    @property
    def last_planning_shape(self) -> tuple[int, int] | None:
        """Shape of the latest temporary planning grid, if planning began."""

        return self._last_planning_shape

    @property
    def initial_heading_yaw(self) -> float | None:
        """Yaw latched from the first valid localization pose."""

        return self._initial_heading_yaw

    def request_stop(self, reason: str) -> None:
        """Safely complete the mission after an external semantic detector fires.

        The reason is metadata only.  No object coordinate, class or simulator
        truth is accepted or used by frontier scoring.
        """

        normalized = str(reason).strip()
        if not normalized:
            raise ValueError("external stop reason must be non-empty")
        self._completion_reason = f"external_stop:{normalized}"
        self._path_xy = np.empty((0, 2), dtype=np.float64)
        self._waypoint_xy = None
        self._active_frontier_xy = None

    def report_waypoint_blocked(self) -> bool:
        """Blacklist the active frontier after the local executor cannot reach it.

        The blacklist is mission-local and geometric, so it remains effective
        when frontier connected-component identifiers change after new scans.
        Returns ``False`` when no frontier is currently active.
        """

        if self._active_frontier_xy is None:
            return False
        self._blocked_frontiers_xy.append(self._active_frontier_xy)
        self._active_frontier_xy = None
        self._path_xy = np.empty((0, 2), dtype=np.float64)
        self._waypoint_xy = None
        self._updates_since_plan = self.config.planner.replan_interval_updates
        return True

    def observe_only(self, pose, scan, upper_open_fraction=None):
        """Integrate one scan while an enclosing mission owns route selection.

        Keep entry and exit evidence live, without running a second competing
        frontier search. The enclosing mission must validate its own command
        against this scan; this method supplies no executable waypoint.
        """
        if self._initial_heading_yaw is None:
            self._initial_heading_yaw = float(pose.yaw)
        self.grid.update_scan(pose, scan)
        self.entry_gate.update(pose)
        if self.config.exit_detection_enabled:
            evidence = self.exit_detector.update(pose, scan, upper_open_fraction)
            self._last_exit_confidence = evidence.confidence
            if evidence.status is ExitStatus.CONFIRMED:
                self._completion_reason = 'geometric_exit_confirmed'
        return self._decision(state=ExplorationState.BOOTSTRAP,
                              should_stop=True, reason='continuous_mission_mapping')

    def update(
        self,
        pose: Pose2D,
        scan: LaserScan2D,
        upper_open_fraction: float | None = None,
    ) -> ExplorationDecision:
        """Advance mapping, exit evidence and frontier planning by one scan."""

        update_started = time.perf_counter()

        if self._initial_heading_yaw is None:
            initial_heading_yaw = float(pose.yaw)
            if not math.isfinite(initial_heading_yaw):
                raise ValueError("exploration pose yaw must be finite")
            self._initial_heading_yaw = initial_heading_yaw

        self.grid.update_scan(pose, scan)
        # Mapping stays live even after an explicit navigation completion.
        if self._completion_reason is not None:
            return self._decision(
                state=ExplorationState.COMPLETE,
                should_stop=True,
                reason=self._completion_reason,
            )
        was_entering = self.entry_gate.active
        self.entry_gate.update(pose)
        if was_entering and not self.entry_gate.active:
            self._active_frontier_xy = None
            self._updates_since_plan = self.config.planner.replan_interval_updates
        map_finished = time.perf_counter()
        if self.config.exit_detection_enabled:
            exit_evidence = self.exit_detector.update(pose, scan, upper_open_fraction)
        else:
            # A hallway coverage mission must not finish merely because a
            # doorway/open area resembles the simulator's geometric cave exit.
            exit_evidence = ExitEvidence(
                status=ExitStatus.SEARCHING,
                confidence=0.0,
                horizontal_open_fraction=0.0,
                forward_open_fraction=0.0,
                upper_open_fraction=None,
                distance_from_start_m=0.0,
                initial_heading_progress_m=0.0,
                initial_heading_progress_satisfied=False,
                consecutive_updates=0,
            )
        exit_finished = time.perf_counter()
        self._last_exit_confidence = exit_evidence.confidence
        if exit_evidence.status is ExitStatus.CONFIRMED:
            self._completion_reason = "geometric_exit_confirmed"
            self._path_xy = np.empty((0, 2), dtype=np.float64)
            self._waypoint_xy = None
            self._active_frontier_xy = None
            return self._decision(
                state=ExplorationState.COMPLETE,
                should_stop=True,
                reason=self._completion_reason,
            )

        global_snapshot = self.grid.snapshot()
        if self.grid.scan_count < self.config.bootstrap_scans:
            return self._decision(
                state=ExplorationState.BOOTSTRAP,
                should_stop=False,
                reason="collecting_initial_scans",
            )

        if self.config.planning_window_size_m is None:
            snapshot = global_snapshot
            traversable = traversable_mask(snapshot, self.config.traversability)
        else:
            snapshot, traversable = bounded_planning_layers(
                global_snapshot,
                (pose.x, pose.y),
                self.config.planning_window_size_m,
                self.config.traversability,
            )
        self._last_planning_shape = snapshot.shape
        entry_travel, entry_targets = self.entry_gate.masks(snapshot, pose)
        traversable = traversable & entry_travel
        robot_cell = snapshot.world_to_cell((pose.x, pose.y))
        if robot_cell is None:
            return self._fail("robot_pose_outside_map")
        if not entry_travel[robot_cell]:
            return self._fail("robot_outside_entry_region")
        traversability_finished = time.perf_counter()
        relaxed_inflated_start = False
        if not traversable[robot_cell]:
            if snapshot.classification[robot_cell] != FREE:
                return self._fail("robot_not_in_known_traversable_space")
            # Localization noise and imperfect path tracking can put the robot
            # just inside the conservative *inflated* obstacle boundary even
            # though its measured cell is known free and the simulator reports
            # no collision.  Permit only that known-free but footprint-inflated
            # start cell, then force a fresh plan whose remaining cells still
            # satisfy the full footprint inflation.  This creates an escape
            # edge back into known-safe space without opening a path through an
            # obstacle or unknown area.
            traversable = traversable.copy()
            traversable[robot_cell] = True
            relaxed_inflated_start = True

        # Mapping and collision/LOS validation run for every scan, but the
        # reachable-component search and frontier clustering are planning-grid
        # operations.  Re-running them at LiDAR rate defeats the documented
        # replan interval and can queue stale scans behind a single expensive
        # frontier update.  Retain the already validated known-free waypoint
        # between replans; reaching it, invalidating its path/LOS, or reaching
        # the configured interval immediately falls through to a full replan.
        self._updates_since_plan += 1
        interval_due = bool(
            self._updates_since_plan >= self.config.planner.replan_interval_updates
        )
        cached_path_valid = self._cached_path_is_valid(snapshot, traversable)
        waypoint_reached = self._waypoint_reached(pose)
        advanced_cached_waypoint = False
        if (
            waypoint_reached
            and not relaxed_inflated_start
            and not interval_due
            and cached_path_valid
        ):
            # The bridge deliberately latches a reached waypoint until its
            # geometric identity changes.  On a loaded ROS host, scan
            # callbacks can skip the brief in-radius pose and first observe
            # the robot just beyond that point.  Advance along the same
            # already planned path instead of waiting for another expensive
            # frontier search.  The remaining path and the new direct chord
            # are both checked against this scan's current hard mask below.
            advanced_cached_waypoint = self._advance_cached_waypoint(
                snapshot,
                traversable,
                pose,
                robot_cell,
            )
        needs_plan = bool(
            relaxed_inflated_start
            or self._waypoint_xy is None
            or interval_due
            or (waypoint_reached and not advanced_cached_waypoint)
            or not cached_path_valid
            or not self._cached_waypoint_has_line_of_sight(
                snapshot,
                traversable,
                robot_cell,
            )
        )
        if not needs_plan:
            if self._using_small_frontier_fallback:
                observed_cell_count = int(np.count_nonzero(global_snapshot.observed))
                if observed_cell_count > self._last_observed_cell_count:
                    self._small_frontier_stall_updates = 0
                else:
                    self._small_frontier_stall_updates += 1
                self._last_observed_cell_count = observed_cell_count
                if (
                    self.config.allow_stale_tiny_frontier_completion
                    and not self.config.require_geometric_exit_confirmation
                    and self._small_frontier_stall_updates
                    >= self.config.small_frontier_stall_updates
                    and self._last_known_reachable_cells
                    >= self.config.min_completion_known_free_cells
                ):
                    self._completion_reason = "coverage_complete_stale_tiny_frontiers"
                    self._path_xy = np.empty((0, 2), dtype=np.float64)
                    self._waypoint_xy = None
                    self._active_frontier_xy = None
                    return self._decision(
                        state=ExplorationState.COMPLETE,
                        should_stop=True,
                        reason=self._completion_reason,
                    )
            update_finished = time.perf_counter()
            self.last_update_timing_s = {
                "map": map_finished - update_started,
                "exit": exit_finished - map_finished,
                "traversability": traversability_finished - exit_finished,
                "reachability": 0.0,
                "frontier": 0.0,
                "preplan": 0.0,
                "plan": 0.0,
                "postplan": update_finished - traversability_finished,
                "total": update_finished - update_started,
            }
            verifying = exit_evidence.status is ExitStatus.CANDIDATE
            return self._decision(
                state=(
                    ExplorationState.VERIFY_EXIT
                    if verifying
                    else ExplorationState.TRACK
                ),
                should_stop=False,
                reason=(
                    "persistent_exit_candidate"
                    if verifying
                    else "tracking_reachable_frontier"
                ),
            )

        reachable = reachable_mask(traversable, robot_cell)
        reachability_finished = time.perf_counter()
        # Clip actual frontier cells before connected-component extraction:
        # one long boundary can straddle both the cave and the outside apron.
        frontier_reachable = reachable & entry_targets
        raw_frontier_exists = bool(np.any(frontier_mask(snapshot, frontier_reachable)))
        raw_clusters = extract_frontier_clusters(
            snapshot,
            frontier_reachable,
            traversable,
            self.config.frontier,
        )
        using_small_frontier_fallback = not raw_clusters and raw_frontier_exists
        self._using_small_frontier_fallback = using_small_frontier_fallback
        if using_small_frontier_fallback:
            # A tiny component can be a real last doorway rather than noise.
            # Keep the normal minimum for utility ranking, but fall back to
            # singleton components so exploration can resolve them instead of
            # incorrectly declaring failure or coverage completion.
            raw_clusters = extract_frontier_clusters(
                snapshot,
                frontier_reachable,
                traversable,
                replace(self.config.frontier, min_cluster_cells=1),
            )
        observed_cell_count = int(np.count_nonzero(global_snapshot.observed))
        if using_small_frontier_fallback:
            if observed_cell_count > self._last_observed_cell_count:
                self._small_frontier_stall_updates = 0
            else:
                self._small_frontier_stall_updates += 1
        else:
            self._small_frontier_stall_updates = 0
        self._last_observed_cell_count = observed_cell_count
        frontiers = [
            cluster
            for cluster in raw_clusters
            if not self._frontier_is_blacklisted(cluster.centroid_xy)
        ]
        frontier_finished = time.perf_counter()
        self._last_frontier_count = len(frontiers)
        known_reachable_cells = int(np.count_nonzero(reachable))
        self._last_known_reachable_cells = known_reachable_cells
        if (
            self.config.allow_stale_tiny_frontier_completion
            and not self.config.require_geometric_exit_confirmation
            and using_small_frontier_fallback
            and self._small_frontier_stall_updates
            >= self.config.small_frontier_stall_updates
            and known_reachable_cells >= self.config.min_completion_known_free_cells
        ):
            self._completion_reason = "coverage_complete_stale_tiny_frontiers"
            self._path_xy = np.empty((0, 2), dtype=np.float64)
            self._waypoint_xy = None
            self._active_frontier_xy = None
            return self._decision(
                state=ExplorationState.COMPLETE,
                should_stop=True,
                reason=self._completion_reason,
            )
        if not frontiers:
            if self.entry_gate.active:
                return self._fail("entry_waiting_for_forward_frontier")
            if raw_clusters:
                return self._fail("all_reachable_frontiers_blacklisted")
            if raw_frontier_exists:
                return self._fail("reachable_frontier_extraction_inconsistent")
            if self._reachable_touches(snapshot.classification == UNCERTAIN, reachable):
                return self._decision(
                    state=ExplorationState.BOOTSTRAP,
                    should_stop=False,
                    reason="resolving_uncertain_free_space_boundary",
                )
            if known_reachable_cells >= self.config.min_completion_known_free_cells:
                if self.config.require_geometric_exit_confirmation:
                    # Coverage exhaustion is not exit evidence.  Stop issuing
                    # motion commands, but keep ingesting scans so a newly
                    # observed frontier or persistent geometric exit evidence
                    # can resume or complete the mission safely.
                    self._path_xy = np.empty((0, 2), dtype=np.float64)
                    self._waypoint_xy = None
                    self._active_frontier_xy = None
                    return self._decision(
                        state=ExplorationState.BOOTSTRAP,
                        should_stop=False,
                        reason="awaiting_geometric_exit_or_reachable_frontier",
                    )
                self._completion_reason = "coverage_complete_no_reachable_frontier"
                self._path_xy = np.empty((0, 2), dtype=np.float64)
                self._waypoint_xy = None
                self._active_frontier_xy = None
                return self._decision(
                    state=ExplorationState.COMPLETE,
                    should_stop=True,
                    reason=self._completion_reason,
                )
            return self._fail("insufficient_known_free_space_without_frontier")

        plan_started = time.perf_counter()
        planned = select_frontier(
            snapshot,
            traversable,
            pose,
            robot_cell,
            frontiers,
            (replace(self.config.planner, heading_weight=self.config.entry_heading_weight)
             if self.entry_gate.active else self.config.planner),
            preferred_frontier_xy=self._active_frontier_xy,
            heading_reference_yaw=(
                self._initial_heading_yaw
                if self.entry_gate.active or self.config.planner.use_initial_heading_reference
                else None
            ),
        )
        if planned is None:
            if self.entry_gate.active:
                return self._fail("entry_no_known_free_path_to_forward_frontier")
            if self.config.planner.minimum_waypoint_distance_m > 0.0:
                return self._fail("frontiers_have_no_waypoint_beyond_minimum_distance")
            return self._fail("frontiers_have_no_known_free_path")
        self._path_xy = path_to_world(snapshot, planned.path_cells)
        self._waypoint_xy = traversable_lookahead_waypoint(
            snapshot,
            traversable,
            planned.path_cells,
            self.config.planner.waypoint_lookahead_m,
            robot_xy=(pose.x, pose.y),
            minimum_distance_m=self.config.planner.minimum_waypoint_distance_m,
        )
        if self._waypoint_xy is None:
            return self._fail("frontier_path_has_no_traversable_waypoint")
        self._active_frontier_xy = planned.cluster.centroid_xy
        self._updates_since_plan = 0
        plan_finished = time.perf_counter()

        verifying = exit_evidence.status is ExitStatus.CANDIDATE
        update_finished = time.perf_counter()
        self.last_update_timing_s = {
            "map": map_finished - update_started,
            "exit": exit_finished - map_finished,
            "traversability": traversability_finished - exit_finished,
            "reachability": reachability_finished - traversability_finished,
            "frontier": frontier_finished - reachability_finished,
            "preplan": plan_started - frontier_finished,
            "plan": plan_finished - plan_started,
            "postplan": update_finished - plan_finished,
            "total": update_finished - update_started,
        }
        return self._decision(
            state=(ExplorationState.VERIFY_EXIT if verifying else ExplorationState.TRACK),
            should_stop=False,
            reason=(
                "persistent_exit_candidate"
                if verifying
                else (
                    "recovering_from_inflated_start_cell"
                    if relaxed_inflated_start
                    else "tracking_reachable_frontier"
                )
            ),
        )

    def _waypoint_reached(self, pose: Pose2D) -> bool:
        if self._waypoint_xy is None:
            return True
        if (
            math.hypot(self._waypoint_xy[0] - pose.x, self._waypoint_xy[1] - pose.y)
            <= max(
                self.config.planner.waypoint_reached_m,
                self.config.planner.minimum_waypoint_distance_m,
            )
        ):
            return True

        # A low-rate or delayed callback may miss the instant at which the
        # robot entered the reached radius.  Since the waypoint is selected
        # from the cached path, compare monotonic path indices as a second,
        # purely geometric crossing test.  Reject it when the robot is no
        # longer close to that path; off-path recovery must use a fresh plan.
        progress_index = self._cached_path_progress_index(pose)
        if progress_index is None or self._path_xy.shape[0] == 0:
            return False
        waypoint = np.asarray(self._waypoint_xy, dtype=np.float64)
        waypoint_index = int(
            np.argmin(np.linalg.norm(self._path_xy - waypoint, axis=1))
        )
        waypoint_error = float(
            np.linalg.norm(self._path_xy[waypoint_index] - waypoint)
        )
        if waypoint_error > 0.5 * self.config.map.resolution_m + 1.0e-9:
            return False
        return progress_index >= waypoint_index

    def _cached_path_progress_index(self, pose: Pose2D) -> int | None:
        """Return the closest credible index on the current cached path."""

        if self._path_xy.shape[0] == 0:
            return None
        position = np.asarray((pose.x, pose.y), dtype=np.float64)
        distances = np.linalg.norm(self._path_xy - position, axis=1)
        index = int(np.argmin(distances))
        maximum_cross_track_m = (
            self.config.planner.waypoint_reached_m
            + math.sqrt(2.0) * self.config.map.resolution_m
        )
        if float(distances[index]) > maximum_cross_track_m:
            return None
        return index

    def _advance_cached_waypoint(
        self,
        snapshot: GridMapSnapshot,
        traversable: np.ndarray,
        pose: Pose2D,
        robot_cell: tuple[int, int],
    ) -> bool:
        """Advance a reached waypoint along the current, revalidated path.

        This is not a planner fallback: no new route or frontier is invented.
        Every retained path cell and the new PointGoal chord must still be in
        the current scan's inflated known-free mask.  Failure simply falls
        through to the normal full replan.
        """

        progress_index = self._cached_path_progress_index(pose)
        if progress_index is None:
            return False
        remaining_xy = self._path_xy[progress_index:].copy()
        if remaining_xy.shape[0] == 0:
            return False

        cells: list[tuple[int, int]] = [robot_cell]
        for point in remaining_xy:
            cell = snapshot.world_to_cell(point)
            if cell is None or not traversable[cell]:
                return False
            normalized = (int(cell[0]), int(cell[1]))
            if normalized != cells[-1]:
                cells.append(normalized)
        if len(cells) <= 1:
            return False

        candidate = traversable_lookahead_waypoint(
            snapshot,
            traversable,
            np.asarray(cells, dtype=np.int32),
            self.config.planner.waypoint_lookahead_m,
            robot_xy=(pose.x, pose.y),
            minimum_distance_m=self.config.planner.minimum_waypoint_distance_m,
        )
        if candidate is None:
            return False
        if (
            math.hypot(candidate[0] - pose.x, candidate[1] - pose.y)
            <= self.config.planner.waypoint_reached_m
        ):
            return False

        self._path_xy = remaining_xy
        self._waypoint_xy = candidate
        return True

    def _cached_path_is_valid(
        self,
        snapshot: GridMapSnapshot,
        traversable: np.ndarray,
    ) -> bool:
        if self._path_xy.shape[0] == 0:
            return False
        for point in self._path_xy:
            cell = snapshot.world_to_cell(point)
            if cell is None or not traversable[cell]:
                return False
        return True

    def _cached_waypoint_has_line_of_sight(
        self,
        snapshot: GridMapSnapshot,
        traversable: np.ndarray,
        robot_cell: tuple[int, int],
    ) -> bool:
        if self._waypoint_xy is None:
            return False
        waypoint_cell = snapshot.world_to_cell(self._waypoint_xy)
        if waypoint_cell is None:
            return False
        return traversable_line_of_sight(traversable, robot_cell, waypoint_cell)

    def _fail(self, reason: str) -> ExplorationDecision:
        self._path_xy = np.empty((0, 2), dtype=np.float64)
        self._waypoint_xy = None
        self._active_frontier_xy = None
        return self._decision(
            state=ExplorationState.FAILED,
            should_stop=True,
            reason=reason,
        )

    def _decision(
        self,
        *,
        state: ExplorationState,
        should_stop: bool,
        reason: str,
    ) -> ExplorationDecision:
        return ExplorationDecision(
            state=state,
            waypoint_xy=self._waypoint_xy,
            path_xy=self._path_xy.copy(),
            frontier_count=self._last_frontier_count,
            coverage_fraction=self.grid.known_fraction,
            should_stop=should_stop,
            reason=reason,
            exit_confidence=self._last_exit_confidence,
        )

    def _frontier_is_blacklisted(self, centroid_xy: tuple[float, float]) -> bool:
        radius = self.config.planner.blocked_frontier_radius_m
        return any(
            math.hypot(centroid_xy[0] - blocked[0], centroid_xy[1] - blocked[1])
            <= radius
            for blocked in self._blocked_frontiers_xy
        )

    @staticmethod
    def _reachable_touches(layer: np.ndarray, reachable: np.ndarray) -> bool:
        adjacent = np.zeros_like(layer, dtype=bool)
        adjacent[1:, :] |= layer[:-1, :]
        adjacent[:-1, :] |= layer[1:, :]
        adjacent[:, 1:] |= layer[:, :-1]
        adjacent[:, :-1] |= layer[:, 1:]
        return bool(np.any(reachable & adjacent))


__all__ = ["FrontierExplorer"]
