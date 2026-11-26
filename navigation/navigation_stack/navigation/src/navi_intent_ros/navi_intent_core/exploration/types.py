# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
# Modified 2026-09-23 for BPX hallway exploration: explicit exit switch / unknown scan handling.
"""Typed, simulator-independent contracts for autonomous exploration.

The exploration layer deliberately has no global-goal field.  It receives only
the robot pose supplied by a localization system and local range observations,
then produces a temporary waypoint chosen from observed free space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

import numpy as np


UNKNOWN: np.int8 = np.int8(-1)
FREE: np.int8 = np.int8(0)
OCCUPIED: np.int8 = np.int8(1)
UNCERTAIN: np.int8 = np.int8(2)


@dataclass(frozen=True)
class OccupancyMapConfig:
    """Configuration of a fixed-size, world-frame log-odds grid."""

    resolution_m: float = 0.20
    size_x_m: float = 40.0
    size_y_m: float = 40.0
    center_xy: tuple[float, float] = (0.0, 0.0)
    hit_log_odds: float = 0.85
    miss_log_odds: float = -0.40
    min_log_odds: float = -4.0
    max_log_odds: float = 4.0
    free_probability_threshold: float = 0.35
    occupied_probability_threshold: float = 0.65
    auto_expand: bool = True
    expansion_margin_m: float = 2.0
    max_cells: int = 4_000_000

    def __post_init__(self) -> None:
        values = (
            self.resolution_m,
            self.size_x_m,
            self.size_y_m,
            *self.center_xy,
            self.hit_log_odds,
            self.miss_log_odds,
            self.min_log_odds,
            self.max_log_odds,
            self.free_probability_threshold,
            self.occupied_probability_threshold,
            self.expansion_margin_m,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError("occupancy-map configuration must be finite")
        if self.resolution_m <= 0.0 or self.size_x_m <= 0.0 or self.size_y_m <= 0.0:
            raise ValueError("map resolution and extents must be positive")
        if self.hit_log_odds <= 0.0 or self.miss_log_odds >= 0.0:
            raise ValueError("hit_log_odds must be positive and miss_log_odds negative")
        if not self.min_log_odds < 0.0 < self.max_log_odds:
            raise ValueError("log-odds bounds must straddle zero")
        if not (
            0.0
            < self.free_probability_threshold
            < 0.5
            < self.occupied_probability_threshold
            < 1.0
        ):
            raise ValueError("probability thresholds must satisfy 0 < free < 0.5 < occupied < 1")
        if self.expansion_margin_m < 0.0:
            raise ValueError("expansion_margin_m must be non-negative")
        if self.max_cells < 9:
            raise ValueError("max_cells must permit at least a 3 x 3 grid")


@dataclass(frozen=True)
class TraversabilityConfig:
    """Footprint inflation used before reachability and path planning."""

    robot_radius_m: float = 0.30
    safety_margin_m: float = 0.10

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.robot_radius_m)
            and math.isfinite(self.safety_margin_m)
            and self.robot_radius_m > 0.0
            and self.safety_margin_m >= 0.0
        ):
            raise ValueError("robot radius must be positive and safety margin non-negative")


@dataclass(frozen=True)
class FrontierConfig:
    """Reachable free/unknown boundary extraction parameters."""

    min_cluster_cells: int = 3
    information_radius_m: float = 2.0

    def __post_init__(self) -> None:
        if self.min_cluster_cells < 1:
            raise ValueError("min_cluster_cells must be positive")
        if not math.isfinite(self.information_radius_m) or self.information_radius_m <= 0.0:
            raise ValueError("information_radius_m must be positive and finite")


@dataclass(frozen=True)
class PlannerConfig:
    """Frontier utility weights and path look-ahead distance."""

    waypoint_lookahead_m: float = 2.0
    waypoint_reached_m: float = 0.50
    replan_interval_updates: int = 10
    blocked_frontier_radius_m: float = 1.0
    active_frontier_match_radius_m: float = 2.0
    frontier_switch_score_margin: float = 0.25
    information_weight: float = 1.0
    distance_weight: float = 0.25
    clearance_weight: float = 0.20
    heading_weight: float = 0.10
    # Rank feasible local path directions before frontier utility; opt-in.
    prefer_forward_routes: bool = False
    forward_route_slack_deg: float = 20.0
    # Mission profiles whose deployment guarantees an initial forward heading
    # may score every frontier against that latched heading instead of the
    # robot's momentary yaw.  This prevents an incidental turn on an open
    # starting apron from making side/rear frontiers self-reinforcing.
    use_initial_heading_reference: bool = False
    # Optional soft path-centering cost.  Hard footprint inflation remains the
    # collision boundary; this term only prefers cells farther inside the
    # connected known-free component, so it cannot sever a narrow corridor.
    path_clearance_weight: float = 0.0
    path_clearance_target_m: float = 0.50
    # Opt-in lower bound measured from the actual robot pose, not path arc
    # length or the center of its map cell.  Zero preserves legacy selection.
    minimum_waypoint_distance_m: float = 0.0

    def __post_init__(self) -> None:
        if type(self.prefer_forward_routes) is not bool:
            raise ValueError("prefer_forward_routes must be boolean")
        if (not math.isfinite(self.forward_route_slack_deg)
                or not 0 <= self.forward_route_slack_deg <= 90):
            raise ValueError("forward_route_slack_deg must be in [0, 90]")
        values = (
            self.waypoint_lookahead_m,
            self.waypoint_reached_m,
            self.minimum_waypoint_distance_m,
            self.blocked_frontier_radius_m,
            self.active_frontier_match_radius_m,
            self.frontier_switch_score_margin,
            self.information_weight,
            self.distance_weight,
            self.clearance_weight,
            self.heading_weight,
            self.path_clearance_weight,
            self.path_clearance_target_m,
        )
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("planner distances and weights must be finite and non-negative")
        if self.waypoint_lookahead_m <= 0.0:
            raise ValueError("waypoint_lookahead_m must be positive")
        if self.waypoint_reached_m <= 0.0:
            raise ValueError("waypoint_reached_m must be positive")
        if self.blocked_frontier_radius_m <= 0.0:
            raise ValueError("blocked_frontier_radius_m must be positive")
        if self.active_frontier_match_radius_m <= 0.0:
            raise ValueError("active_frontier_match_radius_m must be positive")
        if self.replan_interval_updates < 1:
            raise ValueError("replan_interval_updates must be positive")
        if self.path_clearance_target_m <= 0.0:
            raise ValueError("path_clearance_target_m must be positive")


@dataclass(frozen=True)
class ExitDetectorConfig:
    """Persistent geometric evidence required before declaring an exit.

    ``upper_open_fraction`` is optional at runtime.  When a 3-D LiDAR adapter
    supplies it, it must also exceed ``min_upper_open_fraction``; a 2-D adapter
    can omit it and the remaining evidence is re-normalized.
    """

    open_range_ratio: float = 0.95
    forward_half_angle_rad: float = math.pi / 4.0
    min_horizontal_open_fraction: float = 0.55
    min_forward_open_fraction: float = 0.65
    min_start_distance_m: float = 3.0
    # Optional mission-direction gate.  When enabled, an exit candidate must
    # be this far ahead of the first valid odometry pose along that pose's yaw.
    # This rejects an open->enclosed->open sequence produced by retreating back
    # through the starting entrance without encoding an exit coordinate.
    min_initial_heading_progress_m: float | None = None
    min_upper_open_fraction: float = 0.65
    require_upper_evidence: bool = False
    # Simulator/3-D adapter opt-in: steep upward open-sky evidence may confirm
    # an exit even when a conservative planar obstacle slice cannot see enough
    # horizontal max-range beams at the cave apron.
    upper_open_can_confirm_exit: bool = False
    # An open starting apron must not be mistaken for the far exit.  When this
    # gate is enabled, the detector first latches a sustained enclosed ceiling
    # observation, then accepts a later sustained open-sky transition.
    require_enclosed_transition: bool = False
    max_enclosed_upper_fraction: float = 0.20
    enclosed_consecutive_updates: int = 3
    candidate_consecutive_updates: int = 3
    confirmation_consecutive_updates: int = 3

    def __post_init__(self) -> None:
        fractions = (
            self.open_range_ratio,
            self.min_horizontal_open_fraction,
            self.min_forward_open_fraction,
            self.min_upper_open_fraction,
            self.max_enclosed_upper_fraction,
        )
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in fractions):
            raise ValueError("exit-detector fractions must lie in [0, 1]")
        if self.open_range_ratio <= 0.0:
            raise ValueError("open_range_ratio must be greater than zero")
        if not math.isfinite(self.forward_half_angle_rad) or not 0.0 < self.forward_half_angle_rad <= math.pi:
            raise ValueError("forward_half_angle_rad must lie in (0, pi]")
        if not math.isfinite(self.min_start_distance_m) or self.min_start_distance_m < 0.0:
            raise ValueError("min_start_distance_m must be finite and non-negative")
        if self.min_initial_heading_progress_m is not None and (
            not math.isfinite(self.min_initial_heading_progress_m)
            or self.min_initial_heading_progress_m < 0.0
        ):
            raise ValueError(
                "min_initial_heading_progress_m must be None or finite and non-negative"
            )
        if (
            self.enclosed_consecutive_updates < 1
            or self.candidate_consecutive_updates < 1
            or self.confirmation_consecutive_updates < 1
        ):
            raise ValueError("exit evidence persistence counts must be positive")


@dataclass(frozen=True)
class ExplorerConfig:
    """Aggregate configuration for :class:`FrontierExplorer`."""

    map: OccupancyMapConfig = field(default_factory=OccupancyMapConfig)
    traversability: TraversabilityConfig = field(default_factory=TraversabilityConfig)
    frontier: FrontierConfig = field(default_factory=FrontierConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    exit: ExitDetectorConfig = field(default_factory=ExitDetectorConfig)
    bootstrap_scans: int = 1
    min_completion_known_free_cells: int = 25
    small_frontier_stall_updates: int = 20
    # Optional robot-centred bound for the temporary planning grid.  Mapping,
    # visualization and coverage accounting continue to use the full global
    # occupancy map; only graph-search work is bounded by this square window.
    planning_window_size_m: float | None = None
    # Simulation/evaluator opt-in only.  Real missions must not treat a stale
    # raw frontier as proof that an unknown semantic objective was found.
    allow_stale_tiny_frontier_completion: bool = False
    # Mission opt-in for tasks whose terminal condition is a geometrically
    # observed exit.  When enabled, occupancy-coverage exhaustion is only a
    # safe waiting condition; it is not evidence that the exit was reached.
    require_geometric_exit_confirmation: bool = False
    # Indoor coverage missions need not interpret open space as a cave exit.
    # Coverage completion and external stop retain their independent behavior.
    exit_detection_enabled: bool = True
    # Zero preserves general exploration; positive distance enables entry.
    entry_distance_m: float = 0.0
    entry_half_angle_deg: float = 60.0
    entry_heading_weight: float = 1.5
    return_home_enabled: bool = False
    dead_end_confirmation_s: float = 3.0
    dead_end_wall_distance_m: float = 1.2
    return_min_departure_m: float = 1.0
    return_home_tolerance_m: float = 0.25
    turnaround_tolerance_deg: float = 15.0
    return_scan_gap_s: float = 0.5
    return_replan_period_s: float = 0.5
    turnaround_fixed_180: bool = False
    resume_unexplored_branches: bool = False
    branch_visit_radius_m: float = 0.75
    branch_trail_radius_m: float = 0.45
    branch_junction_tolerance_m: float = 0.30

    def __post_init__(self) -> None:
        if not isinstance(self.return_home_enabled, bool):
            raise ValueError('return_home_enabled must be boolean')
        if not isinstance(self.turnaround_fixed_180, bool) or not isinstance(self.resume_unexplored_branches, bool):
            raise ValueError('turnaround and branch switches must be boolean')
        if (not all(math.isfinite(v) for v in (self.branch_visit_radius_m,
                self.branch_trail_radius_m, self.branch_junction_tolerance_m))
                or not 0 < self.branch_trail_radius_m < self.branch_visit_radius_m
                or self.branch_junction_tolerance_m <= .15):
            raise ValueError('branch radii require 0 < trail < visit and junction tolerance > 0.15')
        for name in ('dead_end_confirmation_s', 'dead_end_wall_distance_m',
                     'return_min_departure_m', 'return_home_tolerance_m', 'return_scan_gap_s',
                     'return_replan_period_s'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(name + ' must be finite and positive')
        if not math.isfinite(self.turnaround_tolerance_deg) or not 0 < self.turnaround_tolerance_deg < 45:
            raise ValueError('turnaround_tolerance_deg must lie between 0 and 45')
        if not .15 < self.return_home_tolerance_m < self.return_min_departure_m:
            raise ValueError('return tolerances must satisfy 0.15 < home < minimum departure')
        if (not math.isfinite(self.entry_distance_m) or self.entry_distance_m < 0
                or not math.isfinite(self.entry_heading_weight) or self.entry_heading_weight < 0):
            raise ValueError('entry distance/weight must be finite and nonnegative')
        if not math.isfinite(self.entry_half_angle_deg) or not 0 < self.entry_half_angle_deg < 90:
            raise ValueError('entry_half_angle_deg must lie between 0 and 90')
        if self.bootstrap_scans < 1:
            raise ValueError("bootstrap_scans must be positive")
        if self.min_completion_known_free_cells < 1:
            raise ValueError("min_completion_known_free_cells must be positive")
        if self.small_frontier_stall_updates < 1:
            raise ValueError("small_frontier_stall_updates must be positive")
        if self.planning_window_size_m is not None:
            if (
                not math.isfinite(self.planning_window_size_m)
                or self.planning_window_size_m < 3.0 * self.map.resolution_m
            ):
                raise ValueError(
                    "planning_window_size_m must be finite and span at least three map cells"
                )


@dataclass(frozen=True)
class LaserScan2D:
    """One planar scan in the robot yaw frame.

    Positive infinity is a valid max-range miss.  NaN, negative infinity and
    non-positive ranges are invalid beams and are ignored by both mapping and
    exit evidence.  Angles and ranges use matching one-dimensional arrays.
    """

    ranges_m: np.ndarray
    angles_rad: np.ndarray
    max_range_m: float
    stamp_s: float

    def validate(self) -> None:
        ranges = np.asarray(self.ranges_m)
        angles = np.asarray(self.angles_rad)
        if ranges.ndim != 1 or angles.ndim != 1 or ranges.shape != angles.shape or ranges.size == 0:
            raise ValueError("scan ranges and angles must be non-empty matching 1-D arrays")
        if not np.all(np.isfinite(angles)):
            raise ValueError("scan angles must be finite")
        if not math.isfinite(self.max_range_m) or self.max_range_m <= 0.0:
            raise ValueError("scan max_range_m must be positive and finite")
        if not math.isfinite(self.stamp_s):
            raise ValueError("scan stamp_s must be finite")


@dataclass(frozen=True)
class GridMapSnapshot:
    """Immutable view of a grid at one instant.

    Arrays use ``[row=y, column=x]`` indexing.  ``origin_xy`` is the world
    coordinate of the lower-left corner of cell ``(0, 0)``.
    """

    probability: np.ndarray
    observed: np.ndarray
    classification: np.ndarray
    resolution_m: float
    origin_xy: tuple[float, float]

    @property
    def shape(self) -> tuple[int, int]:
        return self.observed.shape

    @property
    def known_fraction(self) -> float:
        return float(np.count_nonzero(self.observed) / self.observed.size)

    def world_to_cell(self, point_xy: tuple[float, float] | np.ndarray) -> tuple[int, int] | None:
        point = np.asarray(point_xy, dtype=np.float64)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("world point must be a finite two-vector")
        column = int(math.floor((float(point[0]) - self.origin_xy[0]) / self.resolution_m))
        row = int(math.floor((float(point[1]) - self.origin_xy[1]) / self.resolution_m))
        if 0 <= row < self.shape[0] and 0 <= column < self.shape[1]:
            return row, column
        return None

    def cell_to_world(self, cell: tuple[int, int] | np.ndarray) -> tuple[float, float]:
        row, column = int(cell[0]), int(cell[1])
        if not (0 <= row < self.shape[0] and 0 <= column < self.shape[1]):
            raise ValueError(f"cell is outside grid: {(row, column)}")
        return (
            self.origin_xy[0] + (column + 0.5) * self.resolution_m,
            self.origin_xy[1] + (row + 0.5) * self.resolution_m,
        )


@dataclass(frozen=True)
class FrontierCluster:
    """One connected reachable frontier and its free-space representative."""

    identifier: int
    cells: np.ndarray
    representative_cell: tuple[int, int]
    centroid_xy: tuple[float, float]
    information_gain_cells: int
    span_m: float


class ExitStatus(str, Enum):
    SEARCHING = "searching"
    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"


@dataclass(frozen=True)
class ExitEvidence:
    status: ExitStatus
    confidence: float
    horizontal_open_fraction: float
    forward_open_fraction: float
    upper_open_fraction: float | None
    distance_from_start_m: float
    initial_heading_progress_m: float
    initial_heading_progress_satisfied: bool
    consecutive_updates: int


class ExplorationState(str, Enum):
    BOOTSTRAP = "bootstrap"
    TRACK = "track"
    VERIFY_EXIT = "verify_exit"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True)
class ExplorationDecision:
    """Planner output.  A waypoint is always temporary, never a true goal."""

    state: ExplorationState
    waypoint_xy: tuple[float, float] | None
    path_xy: np.ndarray
    frontier_count: int
    coverage_fraction: float
    should_stop: bool
    reason: str
    exit_confidence: float
    motion_mode: str = 'track'
    target_yaw_rad: float | None = None
    target_yaw_tolerance_rad: float | None = None
    turn_direction: int = 0
