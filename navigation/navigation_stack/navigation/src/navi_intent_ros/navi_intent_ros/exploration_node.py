# Adapted 2026-10-04 for the independent advisory-only navi_intent_ros package.
# Modified 2026-09-23 for BPX hallway exploration: explicit exit switch / unknown scan handling.
"""ROS 2 transport adapter for target-free frontier exploration.

The algorithm lives in the simulator-independent ``navi_intent_core.exploration`` module.
This node owns only message conversion, TF lookup, and result publication.  It
deliberately has no actuator publisher.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import json
import math
import os
import threading
import time
import uuid
from typing import Any

import numpy as np

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import Trigger
from rclpy.task import Future

from .planner_worker import LatestPlannerWorker
from .lio_quality import LioQualityConfig, LioQualityGate
from .epoch_tf import EpochTransformBuffer
from .presentation import (LatestPresentationWorker, PresentationFrame, StampedLayer,
                           capture_map, capture_path, occupancy_values)
from tf2_ros import Buffer, TransformException, TransformListener


def _stamp_seconds(stamp: Any) -> float:
    return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9


def _stamp_nanoseconds(stamp: Any) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _yaw_from_quaternion(quaternion: Any) -> float:
    sin_yaw = 2.0 * (
        float(quaternion.w) * float(quaternion.z)
        + float(quaternion.x) * float(quaternion.y)
    )
    cos_yaw = 1.0 - 2.0 * (
        float(quaternion.y) * float(quaternion.y)
        + float(quaternion.z) * float(quaternion.z)
    )
    return math.atan2(sin_yaw, cos_yaw)


def _set_planar_orientation(pose: Any, yaw: float) -> None:
    pose.orientation.x = 0.0
    pose.orientation.y = 0.0
    pose.orientation.z = math.sin(0.5 * yaw)
    pose.orientation.w = math.cos(0.5 * yaw)


def _configure_cpu_affinity_from_environment() -> str | None:
    """Optionally bind this planner using its own NAVI_INTENT_CPU_SET variable."""

    specification = os.environ.get("NAVI_INTENT_CPU_SET", "").strip()
    if not specification:
        return None
    cpus: set[int] = set()
    for item in specification.split(","):
        bounds = item.strip().split("-", maxsplit=1)
        if not bounds[0]:
            raise ValueError("NAVI_INTENT_CPU_SET contains an empty CPU")
        start = int(bounds[0])
        stop = int(bounds[1]) if len(bounds) == 2 else start
        if start < 0 or stop < start:
            raise ValueError(
                f"invalid NAVI_INTENT_CPU_SET range: {item!r}"
            )
        cpus.update(range(start, stop + 1))
    if not cpus:
        raise ValueError("NAVI_INTENT_CPU_SET resolved to an empty set")
    os.sched_setaffinity(0, cpus)
    return specification


class ExplorationNode(Node):
    """Convert planar scans and TF poses into exploration decisions."""

    def __init__(self) -> None:
        super().__init__("navi_intent_planner")

        self._declare_parameters()
        self._load_parameters()
        self._load_core()
        self._state_lock = threading.RLock()
        self._control_active = getattr(self, '_control_active', False)
        self._motion_execute = False
        self._motion_received_monotonic = None
        self._navigation_session_id = uuid.uuid4().hex
        self._acknowledged_session = None
        self._session_scan_not_before_s = None
        self._decision_id = 0
        self._quality_ready = not self._lio_quality_required
        self._quality_identity = (None, None)
        self._active_work_generation = None
        self._owner_thread_ident = None
        self._last_callback_total_s = 0.0
        self._last_callback_diagnostics = {}
        self._previous_callback_monotonic = None
        self._worker_scan_id = 0
        self._processing_started_wall = None
        self._last_worker_phases = {}
        self._working_phases = {}
        self._last_presentation_phases = {}
        self._presentation_error = None
        self._detached_checkpoint = None
        self._retired_mission = None
        self._reset_in_progress = False
        self._quality_gate = LioQualityGate(LioQualityConfig(
            required=self._lio_quality_required,
            reception_timeout_s=self._lio_quality_reception_timeout_s,
            max_age_s=self._lio_quality_max_age_s,
            future_tolerance_s=self._lio_quality_future_tolerance_s,
            recovery_frames=self._lio_quality_recovery_frames,
            global_frame=self._lio_quality_global_frame,
            body_frame=self._lio_quality_body_frame))

        self._tf_buffer = EpochTransformBuffer(Buffer(cache_time=Duration(seconds=20.0)),
            now=self._ros_now, future_tolerance_s=self._lio_quality_future_tolerance_s)
        self._tf_listener = TransformListener(self._tf_buffer, self)

        map_qos = QoSProfile(depth=1)
        map_qos.reliability = ReliabilityPolicy.RELIABLE
        map_qos.durability = DurabilityPolicy.TRANSIENT_LOCAL

        self._map_publisher = self.create_publisher(
            OccupancyGrid, self._occupancy_grid_topic, map_qos
        )
        self._waypoint_publisher = self.create_publisher(
            PoseStamped, self._waypoint_topic, 1
        )
        self._local_goal_publisher = self.create_publisher(
            PoseStamped, self._local_goal_topic, 1
        )
        self._path_publisher = self.create_publisher(Path, self._path_topic, 1)
        self._runtime_publisher = self.create_publisher(String, '/navi/planner/runtime_status', 1)
        self._status_publisher = self.create_publisher(String, self._status_topic, 10)

        # Exploration is a latest-state controller.  If a global frontier
        # update briefly exceeds the 10 Hz scan period, retaining a queue of
        # historical scans only makes the emitted body goal older.  Depth one
        # drops superseded scans while FAST-LIO2 continues receiving the full
        # LiDAR stream independently.
        scan_qos = QoSProfile(depth=1)
        scan_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        upper_qos = QoSProfile(depth=self._upper_open_cache_size)
        upper_qos.reliability = ReliabilityPolicy.RELIABLE
        # The upper-hemisphere scalar is derived from the raw cloud.  FAST-LIO
        # and pointcloud_to_laserscan add latency before the corresponding
        # scan arrives, so retain a bounded stamp-keyed cache rather than
        # pairing a scan with whichever scalar happened to arrive most recently.
        self._upper_open_lock = threading.Lock()
        self._upper_open_by_stamp_ns: OrderedDict[int, float] = OrderedDict()
        self._upper_open_received = 0
        self._upper_open_matched = 0
        self._upper_open_missing = 0
        self._upper_open_rejected = 0
        self._upper_open_callback_group = MutuallyExclusiveCallbackGroup()
        self._control_callback_group = MutuallyExclusiveCallbackGroup()
        self._quality_callback_group = MutuallyExclusiveCallbackGroup()
        self._heartbeat_callback_group = MutuallyExclusiveCallbackGroup()
        self._reset_callback_group = MutuallyExclusiveCallbackGroup()
        self._scan_subscription = self.create_subscription(
            LaserScan, self._scan_topic, self._scan_callback, scan_qos
        )
        self._upper_open_subscription = self.create_subscription(
            PointStamped,
            self._upper_open_topic,
            self._upper_open_callback,
            upper_qos,
            callback_group=self._upper_open_callback_group,
        )
        self._external_stop_subscription = self.create_subscription(
            String,
            self._external_stop_topic,
            self._external_stop_callback,
            5, callback_group=self._control_callback_group,
        )

        self._quality_subscription = self.create_subscription(
            String, self._lio_quality_topic, self._quality_callback, 5,
            callback_group=self._quality_callback_group)
        self._control_subscription = self.create_subscription(
            Bool, self._control_active_topic, self._control_active_callback, 1,
            callback_group=self._control_callback_group)
        self._motion_subscription = self.create_subscription(
            String, '/navi/motion/status', self._motion_status_callback, 1,
            callback_group=self._control_callback_group)
        self._reset_service = self.create_service(
            Trigger, '/navi/planner/reset_session', self._reset_session_callback,
            callback_group=self._reset_callback_group)

        self._last_scan_stamp_s: float | None = None
        self._last_integrated_scan_stamp_s: float | None = None
        self._scan_backwards_rejects = 0
        self._last_map_publish_stamp_s: float | None = None
        self._last_path_publish_stamp_s = None
        self._last_status_signature: tuple[Any, Any] | None = None
        self._map_load_time = None
        self._last_status: dict[str, Any] = {
            "state": "waiting_for_scan",
            "reason": "no scan received",
        }
        self._last_status_message = None
        self._heartbeat_timer = self.create_timer(
            self._status_heartbeat_s, self._publish_last_status,
            callback_group=self._heartbeat_callback_group
        )
        self._presentation_worker = LatestPresentationWorker(
            self._present, on_error=self._presentation_failed)
        self._worker = LatestPlannerWorker(self._process_work, on_error=self._worker_error)

        if not self._shadow_only:
            self.get_logger().warning(
                "shadow_only=false was requested, but this adapter still has no actuator "
                "publisher; candidate goals remain observation-only"
            )

        self.get_logger().info(
            "target-free exploration ready: scan=%s, frames=%s->%s, "
            "upper_open=%s, shadow_only=%s"
            % (
                self._scan_topic,
                self._global_frame,
                self._base_frame,
                self._upper_open_topic,
                self._shadow_only,
            )
        )

    def _declare_parameters(self) -> None:
        defaults: dict[str, Any] = {
            "shadow_only": True,
            "control_active_topic": "/navi/planner/control_active",
            "lio_quality_required": False,
            "lio_quality_topic": "/fast_lio/localization_status",
            "lio_quality_reception_timeout_s": 0.50,
            "lio_quality_max_age_s": 0.50,
            "lio_quality_future_tolerance_s": 0.05,
            "lio_quality_recovery_frames": 3,
            "lio_quality_global_frame": "camera_init",
            "lio_quality_body_frame": "body",
            "worker_max_input_age_s": 0.50,
            "worker_max_result_age_s": 0.80,
            "path_publish_period_s": 0.50,
            "scan_topic": "/navi/scan",
            "upper_open_topic": "/navi/perception/upper_open_fraction",
            "external_stop_topic": "/navi/planner/external_stop",
            "occupancy_grid_topic": "/navi/planner/map",
            "waypoint_topic": "/navi/planner/waypoint",
            "local_goal_topic": "/navi/planner/local_goal",
            "path_topic": "/navi/planner/path",
            "status_topic": "/navi/planner/status",
            "global_frame": "odom",
            "base_frame": "base_link",
            "tf_timeout_s": 0.10,
            "min_scan_range_m": 0.25,
            "max_scan_range_m": 12.0,
            "unobserved_bins_are_unknown": False,
            "exit_detection_enabled": True,
            "upper_open_cache_size": 256,
            "require_upper_evidence": True,
            "upper_open_can_confirm_exit": False,
            "require_enclosed_transition": False,
            "max_enclosed_upper_fraction": 0.20,
            "enclosed_consecutive_updates": 3,
            # Zero disables the reusable profile's mission-direction gate.
            "min_initial_heading_progress_m": 0.0,
            "require_geometric_exit_confirmation": False,
            "map_resolution_m": 0.20,
            "map_size_x_m": 80.0,
            "map_size_y_m": 40.0,
            "map_center_x_m": 20.0,
            "map_center_y_m": 0.0,
            "map_miss_log_odds": -0.40,
            # Zero keeps the reusable live profile on full-grid planning.
            "planning_window_size_m": 0.0,
            "robot_radius_m": 0.30,
            "safety_margin_m": 0.10,
            "frontier_min_cluster_cells": 3,
            "frontier_information_radius_m": 2.0,
            "waypoint_lookahead_m": 2.0,
            "waypoint_reached_m": 0.50,
            "minimum_waypoint_distance_m": 0.0,
            "planner_information_weight": 1.0,
            "planner_distance_weight": 0.25,
            "planner_clearance_weight": 0.20,
            "planner_heading_weight": 0.10,
            "planner_prefer_forward_routes": False,
            "planner_forward_route_slack_deg": 20.0,
            "planner_use_initial_heading_reference": False,
            "entry_distance_m": 0.0,
            "entry_half_angle_deg": 60.0,
            "entry_heading_weight": 1.5,
            "return_home_enabled": False,
            "dead_end_confirmation_s": 3.0,
            "dead_end_wall_distance_m": 1.2,
            "return_min_departure_m": 1.0,
            "return_home_tolerance_m": 0.25,
            "turnaround_tolerance_deg": 15.0,
            "return_scan_gap_s": 0.5,
            "turnaround_fixed_180": False,
            "resume_unexplored_branches": False,
            "branch_visit_radius_m": 0.75,
            "branch_trail_radius_m": 0.45,
            "branch_junction_tolerance_m": 0.30,
            "planner_path_clearance_weight": 0.0,
            "planner_path_clearance_target_m": 0.50,
            "planning_period_s": 1.0,
            "nominal_scan_rate_hz": 10.0,
            "map_publish_period_s": 0.50,
            "reset_on_time_jump": True,
            "time_jump_tolerance_s": 0.001,
            "status_heartbeat_s": 1.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _load_parameters(self) -> None:
        value = lambda name: self.get_parameter(name).value
        self._shadow_only = bool(value("shadow_only"))
        self._control_active_topic = str(value("control_active_topic"))
        self._lio_quality_required = bool(value("lio_quality_required"))
        self._lio_quality_topic = str(value("lio_quality_topic"))
        self._lio_quality_reception_timeout_s = float(value("lio_quality_reception_timeout_s"))
        self._lio_quality_max_age_s = float(value("lio_quality_max_age_s"))
        self._lio_quality_future_tolerance_s = float(value("lio_quality_future_tolerance_s"))
        self._lio_quality_recovery_frames = int(value("lio_quality_recovery_frames"))
        self._lio_quality_global_frame = str(value("lio_quality_global_frame"))
        self._lio_quality_body_frame = str(value("lio_quality_body_frame"))
        self._worker_max_input_age_s = float(value("worker_max_input_age_s"))
        self._worker_max_result_age_s = float(value("worker_max_result_age_s"))
        self._path_publish_period_s = float(value("path_publish_period_s"))
        self._scan_topic = str(value("scan_topic"))
        self._upper_open_topic = str(value("upper_open_topic"))
        self._external_stop_topic = str(value("external_stop_topic"))
        self._occupancy_grid_topic = str(value("occupancy_grid_topic"))
        self._waypoint_topic = str(value("waypoint_topic"))
        self._local_goal_topic = str(value("local_goal_topic"))
        self._path_topic = str(value("path_topic"))
        self._status_topic = str(value("status_topic"))
        self._global_frame = str(value("global_frame")).lstrip("/")
        self._base_frame = str(value("base_frame")).lstrip("/")
        self._tf_timeout_s = float(value("tf_timeout_s"))
        self._min_scan_range_m = float(value("min_scan_range_m"))
        self._max_scan_range_m = float(value("max_scan_range_m"))
        self._unobserved_bins_are_unknown = bool(value("unobserved_bins_are_unknown"))
        self._exit_detection_enabled = bool(value("exit_detection_enabled"))
        self._upper_open_cache_size = int(value("upper_open_cache_size"))
        self._require_upper_evidence = bool(value("require_upper_evidence"))
        self._upper_open_can_confirm_exit = bool(
            value("upper_open_can_confirm_exit")
        )
        self._require_enclosed_transition = bool(
            value("require_enclosed_transition")
        )
        self._max_enclosed_upper_fraction = float(
            value("max_enclosed_upper_fraction")
        )
        self._enclosed_consecutive_updates = int(
            value("enclosed_consecutive_updates")
        )
        self._min_initial_heading_progress_m = float(
            value("min_initial_heading_progress_m")
        )
        self._require_geometric_exit_confirmation = bool(
            value("require_geometric_exit_confirmation")
        )
        self._map_resolution_m = float(value("map_resolution_m"))
        self._map_size_x_m = float(value("map_size_x_m"))
        self._map_size_y_m = float(value("map_size_y_m"))
        self._map_center_x_m = float(value("map_center_x_m"))
        self._map_center_y_m = float(value("map_center_y_m"))
        self._map_miss_log_odds = float(value("map_miss_log_odds"))
        self._planning_window_size_m = float(value("planning_window_size_m"))
        self._robot_radius_m = float(value("robot_radius_m"))
        self._safety_margin_m = float(value("safety_margin_m"))
        self._frontier_min_cluster_cells = int(value("frontier_min_cluster_cells"))
        self._frontier_information_radius_m = float(
            value("frontier_information_radius_m")
        )
        self._waypoint_lookahead_m = float(value("waypoint_lookahead_m"))
        self._waypoint_reached_m = float(value("waypoint_reached_m"))
        self._minimum_waypoint_distance_m = float(value("minimum_waypoint_distance_m"))
        self._planner_information_weight = float(
            value("planner_information_weight")
        )
        self._planner_distance_weight = float(value("planner_distance_weight"))
        self._planner_clearance_weight = float(
            value("planner_clearance_weight")
        )
        self._planner_heading_weight = float(value("planner_heading_weight"))
        self._planner_prefer_forward_routes = value("planner_prefer_forward_routes")
        self._planner_forward_route_slack_deg = float(value("planner_forward_route_slack_deg"))
        self._entry_distance_m = float(value("entry_distance_m"))
        self._entry_half_angle_deg = float(value("entry_half_angle_deg"))
        self._entry_heading_weight = float(value("entry_heading_weight"))
        self._return_home_enabled = bool(value("return_home_enabled"))
        self._dead_end_confirmation_s = float(value("dead_end_confirmation_s"))
        self._dead_end_wall_distance_m = float(value("dead_end_wall_distance_m"))
        self._return_min_departure_m = float(value("return_min_departure_m"))
        self._return_home_tolerance_m = float(value("return_home_tolerance_m"))
        self._turnaround_tolerance_deg = float(value("turnaround_tolerance_deg"))
        self._return_scan_gap_s = float(value("return_scan_gap_s"))
        self._turnaround_fixed_180 = bool(value("turnaround_fixed_180"))
        self._resume_unexplored_branches = bool(value("resume_unexplored_branches"))
        self._branch_visit_radius_m = float(value("branch_visit_radius_m"))
        self._branch_trail_radius_m = float(value("branch_trail_radius_m"))
        self._branch_junction_tolerance_m = float(value("branch_junction_tolerance_m"))
        self._planner_use_initial_heading_reference = bool(
            value("planner_use_initial_heading_reference")
        )
        self._planner_path_clearance_weight = float(
            value("planner_path_clearance_weight")
        )
        self._planner_path_clearance_target_m = float(
            value("planner_path_clearance_target_m")
        )
        self._planning_period_s = float(value("planning_period_s"))
        self._nominal_scan_rate_hz = float(value("nominal_scan_rate_hz"))
        self._map_publish_period_s = float(value("map_publish_period_s"))
        self._reset_on_time_jump = bool(value("reset_on_time_jump"))
        self._time_jump_tolerance_s = float(value("time_jump_tolerance_s"))
        self._status_heartbeat_s = float(value("status_heartbeat_s"))

        topics = (
            self._control_active_topic, self._lio_quality_topic,
            self._scan_topic,
            self._upper_open_topic,
            self._external_stop_topic,
            self._occupancy_grid_topic,
            self._waypoint_topic,
            self._local_goal_topic,
            self._path_topic,
            self._status_topic,
        )
        if not all(topic.startswith("/") for topic in topics):
            raise ValueError("all configured topics must be absolute")
        if self._global_frame not in {"map", "odom"}:
            raise ValueError("global_frame must be 'map' or 'odom'")
        if not self._base_frame:
            raise ValueError("base_frame must be non-empty")
        positive = (
            self._worker_max_input_age_s, self._worker_max_result_age_s,
            self._path_publish_period_s,
            self._tf_timeout_s,
            self._min_scan_range_m,
            self._max_scan_range_m,
            self._status_heartbeat_s,
            self._map_resolution_m,
            self._map_size_x_m,
            self._map_size_y_m,
            self._robot_radius_m,
            self._frontier_information_radius_m,
            self._waypoint_lookahead_m,
            self._waypoint_reached_m,
            self._planning_period_s,
            self._nominal_scan_rate_hz,
            self._map_publish_period_s,
        )
        if not all(math.isfinite(item) and item > 0.0 for item in positive):
            raise ValueError("timeouts, scan limits, and heartbeat must be positive")
        if self._max_scan_range_m <= self._min_scan_range_m:
            raise ValueError("max_scan_range_m must exceed min_scan_range_m")
        if not math.isfinite(self._map_miss_log_odds) or self._map_miss_log_odds >= 0.0:
            raise ValueError("map_miss_log_odds must be finite and negative")
        if (
            not math.isfinite(self._planning_window_size_m)
            or self._planning_window_size_m < 0.0
            or (
                self._planning_window_size_m > 0.0
                and self._planning_window_size_m < 3.0 * self._map_resolution_m
            )
        ):
            raise ValueError(
                "planning_window_size_m must be zero or span at least three map cells"
            )
        if not math.isfinite(self._safety_margin_m) or self._safety_margin_m < 0.0:
            raise ValueError("safety_margin_m must be finite and non-negative")
        if not math.isfinite(self._minimum_waypoint_distance_m) or self._minimum_waypoint_distance_m < 0.0:
            raise ValueError("minimum_waypoint_distance_m must be finite and non-negative")
        if self._frontier_min_cluster_cells < 1:
            raise ValueError("frontier_min_cluster_cells must be positive")
        planner_weights = (
            self._planner_information_weight,
            self._planner_distance_weight,
            self._planner_clearance_weight,
            self._planner_heading_weight,
        )
        if not all(math.isfinite(item) and item >= 0.0 for item in planner_weights):
            raise ValueError("planner weights must be finite and non-negative")
        if self._time_jump_tolerance_s < 0.0:
            raise ValueError("time_jump_tolerance_s must be non-negative")
        if not (
            math.isfinite(self._max_enclosed_upper_fraction)
            and 0.0 <= self._max_enclosed_upper_fraction <= 1.0
        ):
            raise ValueError("max_enclosed_upper_fraction must lie in [0, 1]")
        if self._enclosed_consecutive_updates < 1:
            raise ValueError("enclosed_consecutive_updates must be positive")
        if self._upper_open_cache_size < 1:
            raise ValueError("upper_open_cache_size must be positive")
        if (
            not math.isfinite(self._min_initial_heading_progress_m)
            or self._min_initial_heading_progress_m < 0.0
        ):
            raise ValueError(
                "min_initial_heading_progress_m must be finite and non-negative"
            )
        if not all(
            math.isfinite(item)
            for item in (self._map_center_x_m, self._map_center_y_m)
        ):
            raise ValueError("map center must be finite")

    def _load_core(self) -> None:
        try:
            from navi_intent_core.exploration import ExplorerConfig
            from navi_intent_core.exploration.turn_return import TurnReturnExplorer as FrontierExplorer
            from navi_intent_core.exploration import LaserScan2D
            from navi_intent_core.types import Pose2D
            from navi_intent_core.exploration.scan_filters import sanitize_scan_ranges
        except (ImportError, AttributeError) as exc:
            message = (
                "cannot import the bundled navi_intent_core.exploration; "
                "build navi_intent_ros and source this workspace install/setup.bash"
            )
            self.get_logger().fatal(f"{message}: {exc}")
            raise RuntimeError(message) from exc

        self._explorer_config_type = ExplorerConfig
        self._explorer_type = FrontierExplorer
        self._scan_type = LaserScan2D
        self._pose_type = Pose2D
        self._sanitize_scan_ranges = sanitize_scan_ranges
        self._reset_core()

    def _reset_core(self) -> None:
        config = self._explorer_config_type()
        replan_updates = max(
            1, int(round(self._planning_period_s * self._nominal_scan_rate_hz))
        )
        config = replace(
            config,
            exit_detection_enabled=self._exit_detection_enabled,
            entry_distance_m=self._entry_distance_m,
            entry_half_angle_deg=self._entry_half_angle_deg,
            entry_heading_weight=self._entry_heading_weight,
            return_home_enabled=self._return_home_enabled,
            dead_end_confirmation_s=self._dead_end_confirmation_s,
            dead_end_wall_distance_m=self._dead_end_wall_distance_m,
            return_min_departure_m=self._return_min_departure_m,
            return_home_tolerance_m=self._return_home_tolerance_m,
            turnaround_tolerance_deg=self._turnaround_tolerance_deg,
            return_scan_gap_s=self._return_scan_gap_s,
            return_replan_period_s=self._planning_period_s,
            turnaround_fixed_180=self._turnaround_fixed_180,
            resume_unexplored_branches=self._resume_unexplored_branches,
            branch_visit_radius_m=self._branch_visit_radius_m,
            branch_trail_radius_m=self._branch_trail_radius_m,
            branch_junction_tolerance_m=self._branch_junction_tolerance_m,
            map=replace(
                config.map,
                resolution_m=self._map_resolution_m,
                size_x_m=self._map_size_x_m,
                size_y_m=self._map_size_y_m,
                center_xy=(self._map_center_x_m, self._map_center_y_m),
                miss_log_odds=self._map_miss_log_odds,
            ),
            traversability=replace(
                config.traversability,
                robot_radius_m=self._robot_radius_m,
                safety_margin_m=self._safety_margin_m,
            ),
            frontier=replace(
                config.frontier,
                min_cluster_cells=self._frontier_min_cluster_cells,
                information_radius_m=self._frontier_information_radius_m,
            ),
            planner=replace(
                config.planner,
                waypoint_lookahead_m=self._waypoint_lookahead_m,
                waypoint_reached_m=self._waypoint_reached_m,
                minimum_waypoint_distance_m=self._minimum_waypoint_distance_m,
                replan_interval_updates=replan_updates,
                information_weight=self._planner_information_weight,
                distance_weight=self._planner_distance_weight,
                clearance_weight=self._planner_clearance_weight,
                heading_weight=self._planner_heading_weight,
                prefer_forward_routes=self._planner_prefer_forward_routes,
                forward_route_slack_deg=self._planner_forward_route_slack_deg,
                use_initial_heading_reference=(
                    self._planner_use_initial_heading_reference
                ),
                path_clearance_weight=(
                    self._planner_path_clearance_weight
                ),
                path_clearance_target_m=(
                    self._planner_path_clearance_target_m
                ),
            ),
            exit=replace(
                config.exit,
                require_upper_evidence=self._require_upper_evidence,
                upper_open_can_confirm_exit=(
                    self._upper_open_can_confirm_exit
                ),
                require_enclosed_transition=(
                    self._require_enclosed_transition
                ),
                max_enclosed_upper_fraction=(
                    self._max_enclosed_upper_fraction
                ),
                enclosed_consecutive_updates=(
                    self._enclosed_consecutive_updates
                ),
                min_initial_heading_progress_m=(
                    self._min_initial_heading_progress_m
                    if self._min_initial_heading_progress_m > 0.0
                    else None
                ),
            ),
            planning_window_size_m=(
                self._planning_window_size_m
                if self._planning_window_size_m > 0.0
                else None
            ),
            require_geometric_exit_confirmation=(
                self._require_geometric_exit_confirmation
            ),
        )
        self._explorer = self._explorer_type(config)
        self._replan_interval_updates = replan_updates

    def _external_stop_callback(self, message: String) -> None:
        reason = message.data.strip()
        if not reason:
            self.get_logger().warning("discarding an empty external-stop reason")
            return
        with self._state_lock:
            self._invalidate_work_locked()
            self._worker.submit_control('external_stop', reason)
            self._publish_status(state="external_stop_requested",
                                 reason=f"external_stop:{reason}", should_stop=True)

    def _control_active_callback(self, message) -> None:
        with self._state_lock:
            active = bool(message.data)
            if active != self._control_active:
                self._control_active = active
                self._worker.submit_control('control_active', active)

    def _motion_status_callback(self, message) -> None:
        try:
            payload = json.loads(message.data)
            execute = payload.get('execute')
            if type(execute) is not bool:
                return
        except (ValueError, TypeError):
            return
        with self._state_lock:
            self._motion_execute = execute
            self._motion_received_monotonic = time.monotonic()

    def _reset_blocked(self):
        live_execute = (self._motion_execute and self._motion_received_monotonic is not None
                        and time.monotonic() - self._motion_received_monotonic <= 1.0)
        return self._control_active or live_execute

    async def _reset_session_callback(self, request, response):
        # Await the owner without occupying an executor thread or locking TF /
        # heartbeat callbacks. Success means the new mission has been committed.
        with self._state_lock:
            target = self._quality_gate.pending_session
            if self._reset_blocked():
                response.success = False
                response.message = 'disarm and stop the motion executor before resetting the mission'
                return response
            if target is None or self._reset_in_progress:
                response.success = False
                response.message = 'no pending localization session, or reset already in progress'
                return response
            self._reset_in_progress = True
            self._invalidate_work_locked()
            future = Future()
            if not self._worker.submit_control('reset_session', (target, future, response)):
                self._reset_in_progress = False
                response.success = False
                response.message = 'planner worker is shutting down'
                return response
            self._publish_status(state='session_reset_pending',
                                 reason='archiving old mission before new localization session',
                                 should_stop=True)
        return await future

    def _quality_callback(self, message) -> None:
        with self._state_lock:
            self._quality_gate.ingest_json(message.data, self._ros_now(), time.monotonic())
            self._refresh_quality_locked()

    def _ros_now(self):
        return self.get_clock().now().nanoseconds * 1.e-9

    def _refresh_quality_locked(self):
        reason = self._quality_gate.reason(self._ros_now(), time.monotonic())
        identity = (self._quality_gate.current_session, self._quality_gate.pending_session)
        ready = reason is None
        if identity != self._quality_identity or (self._quality_ready and not ready):
            self._invalidate_work_locked()
            if identity != self._quality_identity:
                observed_session = identity[1] or identity[0]
                self._tf_buffer.reset(observed_session[1] if observed_session else None)
                self._clear_upper_open_cache()
            self._quality_identity = identity
        changed = ready != self._quality_ready
        self._quality_ready = ready
        if not ready and (changed or self._last_status.get('reason') != 'localization_quality: ' + str(reason)):
            self._publish_status(state='localization_unavailable', should_stop=True,
                                 reason='localization_quality: ' + str(reason))
        return reason

    def _session_fields_locked(self):
        session = self._acknowledged_session
        return dict(navigation_session_id=self._navigation_session_id,
                    localization_session_id=session[0] if session else None,
                    localization_session_started_s=session[1] if session else None,
                    session_scan_not_before_s=self._session_scan_not_before_s,
                    session_acknowledged=bool(session and self._quality_ready
                                              and self._quality_gate.pending_session is None),
                    decision_id=self._decision_id)

    def _invalidate_work_locked(self):
        generation = self._worker.invalidate()
        self._presentation_worker.invalidate()
        return generation

    def _presentation_failed(self, exception):
        # Presentation is advisory diagnostics; it cannot invalidate a valid
        # decision or alter the owner map. Its fault is visible separately.
        with self._state_lock:
            self._presentation_error = repr(exception)
        self.get_logger().warning('planner presentation failed: %r' % exception)

    def _worker_error(self, exception):
        self.get_logger().error('planner worker failed: %r' % exception)
        self._publish_status(state='failed', reason='planner worker failed: %r' % exception,
                             should_stop=True)

    def _process_work(self, work):
        if work.kind == 'reset_session':
            self._reset_session_on_worker(*work.payload)
            return
        if work.kind == 'control_active':
            if hasattr(self._explorer, 'set_control_active'):
                self._explorer.set_control_active(work.payload)
            return
        if work.kind == 'return_home':
            if self._worker.current(work.generation):
                self._explorer.request_return_home()
            return
        if work.kind == 'external_stop':
            self._explorer.request_stop(work.payload)
            return
        began = time.perf_counter()
        cpu_began = time.thread_time()
        self._processing_started_wall = began
        self._owner_thread_ident = threading.get_ident()
        self._active_work_generation = work.generation
        message, callback_age = work.payload
        stamp_s = _stamp_seconds(message.header.stamp)
        self._worker_scan_id += 1
        self._working_phases = dict(
            worker_scan_id=self._worker_scan_id, scan_stamp_s=stamp_s,
            navigation_session_id=self._navigation_session_id, generation=work.generation,
            phase='quality_gate', outcome='not_published',
            queue_wait_s=began - work.submitted_monotonic,
            scan_age_at_callback_s=callback_age, scan_age_at_worker_start_s=self._ros_now()-stamp_s,
            input_deadline_s=self._worker_max_input_age_s, result_deadline_s=self._worker_max_result_age_s)
        try:
            with self._state_lock:
                if not self._worker.current(work.generation) or self._refresh_quality_locked() is not None:
                    return
                if self._lio_quality_required and self._acknowledged_session is None:
                    session = self._quality_gate.current_session
                    if session is None or not self._quality_gate.acknowledge_session(
                            *session, self._navigation_session_id):
                        return
                    self._acknowledged_session = session
                    self._session_scan_not_before_s = session[1]
            self._process_scan(message, callback_age)
        finally:
            self._working_phases.update(worker_total_s=time.perf_counter() - began,
                worker_cpu_s=time.thread_time()-cpu_began,
                worker_completed_stamp_s=self._ros_now(),
                scan_age_at_worker_finish_s=self._ros_now()-stamp_s)
            with self._state_lock:
                self._last_worker_phases = dict(self._working_phases)
            self._active_work_generation = None
            self._owner_thread_ident = None
            self._processing_started_wall = None

    def _before_session_reset(self):
        """Owner hook: subclasses archive the old map before it is discarded."""

    def _after_session_reset(self):
        """Owner hook: subclasses create a separate archive for the new frame."""

    def _reset_session_on_worker(self, target, future, response):
        old_explorer = self._explorer
        committed = False
        try:
            with self._state_lock:
                if self._reset_blocked() or target != self._quality_gate.pending_session:
                    raise RuntimeError('reset refused: control active or localization session changed')
            self._before_session_reset()
            self._reset_core()
            with self._state_lock:
                if self._reset_blocked() or target != self._quality_gate.pending_session:
                    raise RuntimeError('reset refused: control active or localization session changed')
                navigation_id = uuid.uuid4().hex
                if not self._quality_gate.acknowledge_session(*target, navigation_id):
                    raise RuntimeError('localization session cannot be acknowledged')
                self._retired_mission = old_explorer
                self._navigation_session_id = navigation_id
                self._acknowledged_session = target
                self._session_scan_not_before_s = max(target[1], self._ros_now())
                self._decision_id = 0
                self._last_scan_stamp_s = None
                self._last_integrated_scan_stamp_s = None
                self._map_load_time = None
                self._last_map_publish_stamp_s = None
                self._last_path_publish_stamp_s = None
                self._quality_ready = False
                self._quality_identity = (target, None)
                self._invalidate_work_locked()
                self._tf_buffer.reset(self._session_scan_not_before_s)
                self._clear_upper_open_cache()
                committed = True
            try:
                self._after_session_reset()
            except Exception as exc:
                self.get_logger().error('new mission archive initialization failed: %r' % exc)
            response.success = True
            response.message = ('new mission ' + navigation_id + '; localization ' + target[0]
                                + '; waiting for new corrected quality frames and fresh scans')
        except Exception as exc:
            if not committed:
                self._explorer = old_explorer
            response.success = False
            response.message = str(exc)
        finally:
            with self._state_lock:
                self._reset_in_progress = False
                self._publish_status(state='waiting_for_localization' if response.success else 'session_reset_refused',
                                     reason=response.message, should_stop=True)
            future.set_result(response)

    def _upper_open_callback(self, message: PointStamped) -> None:
        fraction = float(message.point.x)
        if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
            self._upper_open_rejected += 1
            self.get_logger().warning(
                "discarding upper-open fraction outside [0, 1]: %r" % fraction
            )
            return
        stamp_ns = _stamp_nanoseconds(message.header.stamp)
        with self._upper_open_lock:
            self._upper_open_received += 1
            self._upper_open_by_stamp_ns[stamp_ns] = fraction
            self._upper_open_by_stamp_ns.move_to_end(stamp_ns)
            while len(self._upper_open_by_stamp_ns) > self._upper_open_cache_size:
                self._upper_open_by_stamp_ns.popitem(last=False)

    def _clear_upper_open_cache(self) -> None:
        with self._upper_open_lock:
            self._upper_open_by_stamp_ns.clear()

    def _current_upper_open(
        self, scan_stamp_ns: int
    ) -> tuple[float | None, float | None]:
        # Exact stamp equality is the cross-pipeline association contract.
        # Never substitute an adjacent or latest frame: a missing match must
        # fail closed so stale open-sky evidence cannot confirm an exit.
        with self._upper_open_lock:
            fraction = self._upper_open_by_stamp_ns.get(scan_stamp_ns)
        if fraction is None:
            self._upper_open_missing += 1
            return None, None
        self._upper_open_matched += 1
        return fraction, 0.0

    def _scan_callback(self, message: LaserScan) -> None:
        began = time.perf_counter()
        stamp_s = _stamp_seconds(message.header.stamp)
        callback_age = self._ros_now() - stamp_s
        self._worker.submit_scan((message, callback_age))
        self._last_callback_total_s = time.perf_counter() - began
        self._last_callback_diagnostics = dict(scan_stamp_s=stamp_s,
            scan_age_at_callback_s=callback_age, callback_total_s=self._last_callback_total_s,
            callback_gap_s=(None if self._previous_callback_monotonic is None
                            else began-self._previous_callback_monotonic))
        self._previous_callback_monotonic = began

    def _process_scan(self, message: LaserScan, scan_age_at_callback_s: float) -> None:
        update_started_wall = time.perf_counter()
        stamp_s = _stamp_seconds(message.header.stamp)
        age = self._ros_now() - stamp_s
        self._working_phases.update(phase='input_validation', scan_age_at_processing_start_s=age,
                                   remaining_result_budget_at_start_s=self._worker_max_result_age_s-age)
        if (not math.isfinite(stamp_s) or stamp_s <= 0
                or age < -self._lio_quality_future_tolerance_s
                or age > self._worker_max_input_age_s
                or self._session_scan_not_before_s is not None and stamp_s < self._session_scan_not_before_s):
            self._publish_status(state='scan_rejected', reason='scan outside current session or input deadline',
                                 should_stop=True, scan_stamp_s=stamp_s)
            return
        scan_frame = message.header.frame_id.lstrip("/")
        if scan_frame != self._base_frame:
            self._publish_status(
                state="scan_rejected",
                reason=(
                    f"LaserScan frame must be {self._base_frame!r}, got "
                    f"{scan_frame!r}; set pointcloud_to_laserscan target_frame"
                ),
                scan_stamp_s=stamp_s,
            )
            return
        if (
            self._last_scan_stamp_s is not None
            and stamp_s < self._last_scan_stamp_s - self._time_jump_tolerance_s
        ):
            # A timestamp regression never silently discards mission/entrance.
            # A new localization identity requires the explicit reset service.
            self._scan_backwards_rejects += 1
            self._publish_status(state='scan_rejected', reason='scan clock moved backwards',
                                 should_stop=True, scan_stamp_s=stamp_s)
            return
        self._scan_backwards_rejects = 0
        self._last_scan_stamp_s = stamp_s

        try:
            self._working_phases['phase'] = 'tf_lookup'
            try:
                pose = self._lookup_pose(message)
            finally:
                pose_ready_wall = time.perf_counter()
                self._working_phases['tf_wait_s'] = pose_ready_wall-update_started_wall
            self._working_phases['phase'] = 'scan_conversion'
            try:
                scan = self._convert_scan(message, stamp_s)
                upper_open, upper_age_s = self._current_upper_open(
                    _stamp_nanoseconds(message.header.stamp))
            finally:
                core_started_wall = time.perf_counter()
                self._working_phases['scan_conversion_s'] = core_started_wall-pose_ready_wall
            self._working_phases['phase'] = 'core_update'
            core_cpu_began = time.thread_time()
            try:
                decision = self._explorer.update(
                    pose=pose, scan=scan, upper_open_fraction=upper_open)
                self._last_integrated_scan_stamp_s = stamp_s
            finally:
                self._working_phases.update(core_s=time.perf_counter()-core_started_wall,
                    core_cpu_s=time.thread_time()-core_cpu_began,
                    update_timing_s=dict(getattr(self._explorer, 'last_update_timing_s', {})))
        except (TransformException, ValueError, RuntimeError) as exc:
            self._publish_status(
                state="scan_rejected",
                reason=str(exc),
                scan_stamp_s=stamp_s,
            )
            return

        except Exception as exc:  # keep the ROS process alive, but surface core bugs
            self.get_logger().error(f"exploration update failed: {exc!r}")
            self._publish_status(
                state="failed",
                reason=f"exploration update failed: {exc!r}",
                scan_stamp_s=stamp_s,
            )
            return

        core_finished_wall = time.perf_counter()
        self._working_phases.update(phase='result_validation',
            scan_age_at_result_s=self._ros_now()-stamp_s,
            result_budget_remaining_s=self._worker_max_result_age_s-(self._ros_now()-stamp_s))
        with self._state_lock:
            if not self._worker.current(self._active_work_generation):
                return
            if self._refresh_quality_locked() is not None:
                return
            if self._ros_now() - stamp_s > self._worker_max_result_age_s:
                self._publish_status(state='result_expired', should_stop=True, scan_stamp_s=stamp_s,
                                     reason='planner result exceeded source deadline')
                return
        update_wall_s = core_finished_wall - update_started_wall
        if update_wall_s > 0.15:
            timing = getattr(self._explorer, "last_update_timing_s", {})
            self.get_logger().warning(
                "slow exploration update: scan=%.3f wall=%.3fs tf=%.3fs "
                "core=%.3fs phases=%s"
                % (
                    stamp_s,
                    update_wall_s,
                    pose_ready_wall - update_started_wall,
                    time.perf_counter() - core_started_wall,
                    json.dumps(timing, sort_keys=True),
                )
            )

        state = getattr(decision.state, "value", str(decision.state))
        # Mission metadata can share keys with this scan's status (for example
        # entry_progress_m). Merge once; the current decision is authoritative.
        status_fields = dict(self._explorer.mission_metadata(include_ledger=False))
        status_fields.update(
            state=state,
            reason=str(decision.reason),
            motion_mode=decision.motion_mode,
            target_yaw_rad=decision.target_yaw_rad,
            target_yaw_tolerance_rad=decision.target_yaw_tolerance_rad,
            turn_direction=decision.turn_direction,
            revalidation_pose_stamp_s=self._last_pose_stamp_s,
            scan_stamp_s=stamp_s,
            decision_pose_xy_yaw=[float(pose.x), float(pose.y), float(pose.yaw)],
            frontier_count=int(decision.frontier_count),
            coverage_fraction=float(decision.coverage_fraction),
            known_fraction=float(self._explorer.grid.known_fraction),
            should_stop=bool(decision.should_stop),
            exit_confidence=float(decision.exit_confidence),
            waypoint_xy=(
                list(map(float, decision.waypoint_xy))
                if decision.waypoint_xy is not None
                else None
            ),
            upper_open_fraction=upper_open,
            upper_open_age_s=upper_age_s,
            upper_open_same_stamp_required=True,
            upper_open_received=self._upper_open_received,
            upper_open_matched=self._upper_open_matched,
            upper_open_missing=self._upper_open_missing,
            upper_open_rejected=self._upper_open_rejected,
            upper_open_cache_size=self._upper_open_cache_size,
            upper_evidence_required=self._require_upper_evidence,
            exit_detection_enabled=self._exit_detection_enabled,
            unobserved_bins_are_unknown=self._unobserved_bins_are_unknown,
            upper_open_can_confirm_exit=self._upper_open_can_confirm_exit,
            enclosed_transition_required=self._require_enclosed_transition,
            enclosed_transition_observed=bool(
                self._explorer.exit_detector.enclosed_transition_observed
            ),
            initial_heading_progress_m=float(
                self._explorer.exit_detector.initial_heading_progress_m
            ),
            min_initial_heading_progress_m=(
                self._min_initial_heading_progress_m
                if self._min_initial_heading_progress_m > 0.0
                else None
            ),
            initial_heading_progress_satisfied=bool(
                self._min_initial_heading_progress_m <= 0.0
                or self._explorer.exit_detector.initial_heading_progress_m
                >= self._min_initial_heading_progress_m
            ),
            frontier_heading_reference=(
                "initial_fastlio_yaw"
                if self._explorer.entry_gate.active or self._planner_use_initial_heading_reference
                else "current_fastlio_yaw"
            ),
            entry_active=bool(self._explorer.entry_gate.active),
            entry_released=bool(self._explorer.entry_gate.released),
            entry_progress_m=float(self._explorer.entry_gate.progress_m),
            entry_distance_m=self._entry_distance_m,
            entry_half_angle_deg=self._entry_half_angle_deg,
            entry_origin_xy=self._explorer.entry_gate.origin,
            initial_heading_yaw_rad=(
                float(self._explorer.initial_heading_yaw)
                if self._explorer.initial_heading_yaw is not None
                else None
            ),
            replan_interval_updates=self._replan_interval_updates,
            planning_period_s=self._planning_period_s,
            waypoint_reached_m=self._waypoint_reached_m,
            minimum_waypoint_distance_m=self._minimum_waypoint_distance_m,
            update_wall_s=update_wall_s,
            update_timing_s=dict(getattr(self._explorer, 'last_update_timing_s', {})),
            scan_age_at_callback_s=scan_age_at_callback_s,
            scan_age_at_status_s=self.get_clock().now().nanoseconds * 1.e-9 - stamp_s,
            planning_window_size_m=(
                self._planning_window_size_m
                if self._planning_window_size_m > 0.0
                else None
            ),
            planning_grid_shape=(
                list(self._explorer.last_planning_shape)
                if self._explorer.last_planning_shape is not None
                else None
            ),
        )
        self._publish_status(**status_fields)

        # The owner only detaches immutable arrays. A separate bounded worker
        # builds ROS messages; map/path rates and stamps remain independent.
        stamp_ns = _stamp_nanoseconds(message.header.stamp)
        map_due = (self._last_map_publish_stamp_s is None
                   or stamp_s - self._last_map_publish_stamp_s >= self._map_publish_period_s)
        path_due = (self._last_path_publish_stamp_s is None
                    or stamp_s - self._last_path_publish_stamp_s >= self._path_publish_period_s)
        capture_started = time.perf_counter()
        map_layer = path_layer = waypoint_layer = None
        self._detached_checkpoint = None
        if map_due and self._map_publisher.get_subscription_count() > 0:
            if self._map_load_time is None:
                self._map_load_time = stamp_ns
            raw = self._explorer.grid.checkpoint_arrays()
            self._detached_checkpoint = (stamp_s, raw)
            map_layer = StampedLayer(stamp_ns, capture_map(
                self._explorer.grid, self._map_load_time, raw_arrays=raw))
            self._last_map_publish_stamp_s = stamp_s
        if path_due and self._path_publisher.get_subscription_count() > 0:
            path_layer = StampedLayer(stamp_ns, capture_path(decision.path_xy))
            self._last_path_publish_stamp_s = stamp_s
        if decision.waypoint_xy is not None and (
                self._waypoint_publisher.get_subscription_count() > 0
                or self._local_goal_publisher.get_subscription_count() > 0):
            waypoint_layer = StampedLayer(stamp_ns, (
                tuple(map(float, decision.waypoint_xy)),
                (float(pose.x), float(pose.y), float(pose.yaw))))
        if any(layer is not None for layer in (map_layer, path_layer, waypoint_layer)):
            with self._state_lock:
                if self._worker.current(self._active_work_generation):
                    self._presentation_worker.submit(PresentationFrame(
                        self._active_work_generation, map_layer, path_layer, waypoint_layer))
        self._working_phases['presentation_capture_s'] = time.perf_counter() - capture_started
        checkpoint_started = time.perf_counter()
        try:
            self._after_scan_processed(stamp_s)
        finally:
            self._detached_checkpoint = None
        self._working_phases['checkpoint_capture_s'] = time.perf_counter() - checkpoint_started

    def _present(self, work):
        frame = work.payload
        began = time.perf_counter()
        phases = {'queue_wait_s': began - work.submitted_monotonic}
        try:
            if not self._worker.current(frame.generation):
                return
            for name, layer, publisher in (
                    ('map', frame.map, self._map_publisher),
                    ('path', frame.path, self._path_publisher),
                    ('waypoint', frame.waypoint, self._waypoint_publisher)):
                if layer is None or not self._worker.current(frame.generation):
                    continue
                subscribed = publisher.get_subscription_count() > 0
                if name == 'waypoint':
                    subscribed = subscribed or self._local_goal_publisher.get_subscription_count() > 0
                if not subscribed:
                    continue
                started = time.perf_counter()
                stamp = Time(nanoseconds=layer.stamp_ns).to_msg()
                if name == 'map':
                    self._publish_map(layer.value, stamp, frame.generation)
                elif name == 'path':
                    self._publish_path(layer.value, stamp, frame.generation)
                else:
                    waypoint, pose = layer.value
                    self._publish_waypoints(waypoint, pose, stamp, frame.generation)
                phases[name + '_serialize_publish_s'] = time.perf_counter() - started
            with self._state_lock:
                self._presentation_error = None
        finally:
            phases['presentation_total_s'] = time.perf_counter() - began
            with self._state_lock:
                self._last_presentation_phases = phases

    def _after_scan_processed(self, stamp_s):
        """Owner hook, included in complete worker timing."""

    def _lookup_pose(self, message: LaserScan) -> Any:
        transform = self._tf_buffer.lookup_transform(
            self._global_frame,
            self._base_frame,
            Time.from_msg(message.header.stamp),
            timeout=Duration(seconds=self._tf_timeout_s),
        )
        self._last_pose_stamp_s = _stamp_seconds(transform.header.stamp)
        if (not math.isfinite(self._last_pose_stamp_s) or self._last_pose_stamp_s <= 0
                or self._session_scan_not_before_s is not None
                and self._last_pose_stamp_s < self._session_scan_not_before_s):
            raise ValueError('transform has no current-session source timestamp')
        translation = transform.transform.translation
        yaw = _yaw_from_quaternion(transform.transform.rotation)
        return self._pose_type(float(translation.x), float(translation.y), yaw)

    def _convert_scan(self, message: LaserScan, stamp_s: float) -> Any:
        ranges = np.asarray(message.ranges, dtype=np.float64).copy()
        if ranges.ndim != 1 or ranges.size == 0:
            raise ValueError("LaserScan.ranges is empty")
        if not math.isfinite(float(message.angle_increment)) or message.angle_increment == 0.0:
            raise ValueError("LaserScan.angle_increment must be finite and non-zero")

        effective_min = max(float(message.range_min), self._min_scan_range_m)
        effective_max = min(float(message.range_max), self._max_scan_range_m)
        if (
            not math.isfinite(effective_min)
            or not math.isfinite(effective_max)
            or effective_max <= effective_min
        ):
            raise ValueError("LaserScan range_max is invalid for configured scan limits")

        angles = float(message.angle_min) + np.arange(
            ranges.size, dtype=np.float64
        ) * float(message.angle_increment)
        ranges = self._sanitize_scan_ranges(
            ranges,
            effective_min,
            effective_max,
            unobserved_bins_are_unknown=self._unobserved_bins_are_unknown,
        )

        return self._scan_type(
            ranges_m=ranges,
            angles_rad=angles,
            max_range_m=effective_max,
            stamp_s=stamp_s,
        )

    def _publish_map(self, snapshot: Any, stamp: Any, generation: int) -> None:
        data = occupancy_values(snapshot)

        message = OccupancyGrid()
        message.header.stamp = stamp
        message.header.frame_id = self._global_frame
        message.info.map_load_time = Time(nanoseconds=snapshot.load_stamp_ns).to_msg()
        message.info.resolution = float(snapshot.resolution_m)
        message.info.width = int(snapshot.log_odds.shape[1])
        message.info.height = int(snapshot.log_odds.shape[0])
        message.info.origin.position.x = float(snapshot.origin_xy[0])
        message.info.origin.position.y = float(snapshot.origin_xy[1])
        message.info.origin.position.z = 0.0
        message.info.origin.orientation.w = 1.0
        message.data = data
        self._publish_worker_message(self._map_publisher, message, generation)

    def _publish_path(self, path_xy: Any, stamp: Any, generation: int) -> None:
        points = np.asarray(path_xy, dtype=np.float64)
        if points.size == 0:
            points = np.empty((0, 2), dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
            raise ValueError("exploration path must have shape [N, 2] and be finite")

        message = Path()
        message.header.stamp = stamp
        message.header.frame_id = self._global_frame
        for index, point in enumerate(points):
            if index and index % 128 == 0:
                if not self._worker.current(generation):
                    return
                time.sleep(0)  # Let control/heartbeat callbacks run during long paths.
            pose = PoseStamped()
            pose.header = message.header
            pose.pose.position.x = float(point[0])
            pose.pose.position.y = float(point[1])
            if index + 1 < len(points):
                delta = points[index + 1] - point
                yaw = math.atan2(float(delta[1]), float(delta[0]))
            else:
                yaw = 0.0
            _set_planar_orientation(pose.pose, yaw)
            message.poses.append(pose)
        self._publish_worker_message(self._path_publisher, message, generation)

    def _publish_waypoints(self, waypoint_xy: Any, pose: tuple, stamp: Any, generation: int) -> None:
        waypoint_x, waypoint_y = map(float, waypoint_xy)
        pose_x, pose_y, pose_yaw = pose
        delta_x = waypoint_x - pose_x
        delta_y = waypoint_y - pose_y
        world_heading = math.atan2(delta_y, delta_x)

        global_goal = PoseStamped()
        global_goal.header.stamp = stamp
        global_goal.header.frame_id = self._global_frame
        global_goal.pose.position.x = waypoint_x
        global_goal.pose.position.y = waypoint_y
        _set_planar_orientation(global_goal.pose, world_heading)
        if self._waypoint_publisher.get_subscription_count() > 0:
            self._publish_worker_message(self._waypoint_publisher, global_goal, generation)

        cos_yaw = math.cos(pose_yaw)
        sin_yaw = math.sin(pose_yaw)
        local_x = cos_yaw * delta_x + sin_yaw * delta_y
        local_y = -sin_yaw * delta_x + cos_yaw * delta_y

        local_goal = PoseStamped()
        local_goal.header.stamp = stamp
        local_goal.header.frame_id = self._base_frame
        local_goal.pose.position.x = local_x
        local_goal.pose.position.y = local_y
        _set_planar_orientation(local_goal.pose, math.atan2(local_y, local_x))
        if self._local_goal_publisher.get_subscription_count() > 0:
            self._publish_worker_message(self._local_goal_publisher, local_goal, generation)

    def _publish_worker_message(self, publisher, message, generation):
        with self._state_lock:
            if self._worker.current(generation):
                publisher.publish(message)

    def _publish_status(self, **fields: Any) -> None:
        # JSON is the immutable decision snapshot; the heartbeat never reads
        # mutable core/map arrays or refreshes any source/revalidation stamp.
        worker_publication = threading.get_ident() == self._owner_thread_ident
        generation = self._active_work_generation if worker_publication else None
        if worker_publication and self._processing_started_wall is not None:
            self._working_phases.update(outcome=fields.get('state', 'unknown'),
                reason=fields.get('reason'), scan_age_at_status_s=(
                    self._ros_now()-self._working_phases['scan_stamp_s']),
                processing_wall_at_status_s=time.perf_counter()-self._processing_started_wall)
            processing = dict(self._working_phases)
            fields.setdefault('planner_processing', processing)
            for key in ('scan_age_at_callback_s', 'scan_age_at_worker_start_s',
                        'scan_age_at_status_s', 'update_timing_s'):
                if key in processing:
                    fields.setdefault(key, processing[key])
            fields.setdefault('update_wall_s', processing['processing_wall_at_status_s'])
        with self._state_lock:
            if generation is not None and not self._worker.current(generation):
                return
            self._decision_id += 1
            if worker_publication:
                self._working_phases['decision_id'] = self._decision_id
                if 'planner_processing' in fields:
                    fields['planner_processing']['decision_id'] = self._decision_id
            session_fields = self._session_fields_locked()
        payload = dict(shadow_only=self._shadow_only, actuation_enabled=False,
                       global_frame=self._global_frame, base_frame=self._base_frame,
                       planning_status_policy='every-decision-v1', **session_fields)
        payload.update(fields)
        try:
            encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError, OverflowError):
            stamp = payload.get('scan_stamp_s')
            payload = dict(shadow_only=self._shadow_only, actuation_enabled=False,
                           global_frame=self._global_frame, base_frame=self._base_frame,
                           planning_status_policy='every-decision-v1', **session_fields,
                           state='failed', reason='planner status serialization failed',
                           should_stop=True, waypoint_xy=None,
                           scan_stamp_s=stamp if isinstance(stamp, (int, float)) and math.isfinite(stamp) else None)
            encoded = json.dumps(payload, sort_keys=True, allow_nan=False)
        message = String(data=encoded)
        with self._state_lock:
            if generation is not None and not self._worker.current(generation):
                return
            self._last_status = payload
            self._last_status_message = message
            self._last_status_signature = (payload.get('state'), payload.get('reason'))
            self._status_publisher.publish(message)

    def _publish_last_status(self) -> None:
        with self._state_lock:
            self._refresh_quality_locked()
            if self._last_status_message is None:
                self._publish_status(**self._last_status)
            else:
                self._status_publisher.publish(self._last_status_message)
            runtime = {**self._worker.status(), **self._last_worker_phases,
                       'last_callback_total_s': self._last_callback_total_s,
                       'latest_scan_callback': dict(self._last_callback_diagnostics),
                       'last_completed_scan': dict(self._last_worker_phases),
                       **self._session_fields_locked(),
                       'quality': self._quality_gate.snapshot(self._ros_now(), time.monotonic()),
                       'presentation': dict(self._presentation_worker.status(),
                                            **self._last_presentation_phases,
                                            error=self._presentation_error)}
        if self._runtime_publisher.get_subscription_count() > 0:
            self._runtime_publisher.publish(String(data=json.dumps(runtime, sort_keys=True, allow_nan=False)))

    def _stop_worker(self):
        # Join before accessing/checkpointing the mutable mission at shutdown.
        # Python cannot safely cancel an in-progress grid mutation.
        self._worker.close()
        self._presentation_worker.close()

    def destroy_node(self):
        self._stop_worker()
        return super().destroy_node()


def main(args: list[str] | None = None) -> None:
    affinity = _configure_cpu_affinity_from_environment()
    rclpy.init(args=args)
    node: ExplorationNode | None = None
    executor: MultiThreadedExecutor | None = None
    try:
        node = ExplorationNode()
        if affinity is not None:
            node.get_logger().info(
                f"feedback CPU affinity reserved on logical CPUs {affinity}"
            )
        # A scan callback may wait briefly for the transform at the scan stamp.
        # Keep TF and stamped upper-evidence subscriptions runnable while the
        # latest scan performs bounded planning.  Three workers prevent either
        # transport from being starved by that CPU-heavy callback.
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        # Humble's MultiThreadedExecutor dispatch loop can repeatedly reacquire
        # the GIL while the submitted scan callback is doing NumPy-heavy work.
        # Yielding for 1 ms after every dispatch gives the worker callbacks a
        # deterministic opportunity to run.  This changes only scheduling: TF,
        # scan, map, hard-mask, line-of-sight, and waypoint-freshness checks are
        # still executed exactly as before.
        while rclpy.ok():
            executor.spin_once(timeout_sec=0.05)
            time.sleep(0.001)
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            try:
                executor.shutdown(timeout_sec=1.0)
            except (KeyboardInterrupt, RuntimeError):
                pass
        if node is not None:
            try:
                node.destroy_node()
            except KeyboardInterrupt:
                # ros2 launch and the terminal process group can deliver the
                # same Ctrl-C while rclpy is already tearing subscriptions down.
                pass
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except (KeyboardInterrupt, RuntimeError):
                pass


if __name__ == "__main__":
    main()
