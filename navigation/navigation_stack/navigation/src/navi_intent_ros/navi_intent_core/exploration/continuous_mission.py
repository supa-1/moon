"""Continuous, interruptible advice around the existing exploration planners.

This module does not drive the robot.  A temporary takeover changes neither the
map nor the mission origin.  Each input scan reaches the wrapped mapper exactly
once.  Recovery deadlines use a local monotonic clock, never sensor timestamps.
"""
from dataclasses import dataclass, replace
from collections import deque
from contextlib import nullcontext
from copy import deepcopy
import heapq
import math
import time

import numpy as np

from .frontier import extract_frontier_clusters
from .branch_memory import choose_branch
from .junction_observer import JunctionObserver
from .entry_gate import EntryGate
from .arrival_region import choose_arrival_region
from .entrance_departure import shortest_path_departure_flags, REAR_DEPARTURE
from .forward_escape import FORWARD_ESCAPE_RESERVE_M, observed_clearance_escape
from .oriented_footprint import (footprint_arc_clear, footprint_reverse_arc_clear,
                                 footprint_turn_clear, footprint_pose_clear)
from .route_alignment import (current_pose_traversable, nominal_tracking_arc_clear,
                              straight_heading_waypoint)
from .planning import (dijkstra_distances, dijkstra_grid, path_to_world, reconstruct_path, path_clearance_cost_multiplier,
                       supercover_line_cells, traversable_line_of_sight, traversable_lookahead_waypoint)
from .traversability import inflate_occupied, traversable_mask
from .turn_return import angle_error
from .types import ExplorationDecision, ExplorationState, FREE, OCCUPIED

RECOVERY_POLICY = 'observed-junction-route-v2'
LEDGER_REFRESH_POLICY = 'shared-shortest-departures-v2'
BRANCH_SELECTION_POLICY = 'committed-task-otherwise-global-route-cost-v2'
ADMITTED_TURN_BLOCK_CONFIRM_SCANS = 3
ADMITTED_TURN_RECHECK_REASON = 'continuous_turn_footprint_rechecking'
ADMITTED_TURN_BLOCK_POLICY = 'admitted-block-confirm-v2'
REVERSE_RETRACE_REASON = 'continuous_trail_retrace'
TURN_STAGING_REASON = 'continuous_turn_staging_backtrack'
SINGLE_BRANCH_DIRECT_TURN_REASON = 'continuous_single_branch_terminal_turnaround'
SINGLE_BRANCH_DIRECT_TURN_POLICY = 'single-branch-direct-180-v1'
BRANCH_EXIT_DIRECT_TURN_REASON = 'continuous_branch_exit_turnaround'
BRANCH_EXIT_DIRECT_TURN_POLICY = 'branch-exit-direct-180-v1'
BRANCH_EXIT_TURN_TRACE_RETURN_REASON = 'continuous_branch_exit_turn_trace_return'
BRANCH_EXIT_TRAIL_RETURN_REASON = 'continuous_branch_exit_trail_return'
BRANCH_EXIT_HANDOFF_REASON = 'continuous_branch_exit_handoff'
FAILSAFE_TRAIL_RETURN_REASON = 'continuous_failsafe_trail_return'
FAILSAFE_TRAIL_ALIGN_REASON = 'continuous_failsafe_trail_align'
FAILSAFE_TRAIL_POLICY = 'executed-trail-graph-v1'
SINGLE_BRANCH_TERMINAL_REASONS = frozenset((
    'continuous_recovery_targets_exhausted',
    'continuous_no_observed_forward_route',
))
BRANCH_EXIT_COMPLETION_REASONS = frozenset((
    'selected_task_arrived',
    'selected_frontier_observation_resolved',
    'selected_obsolete_goal_traversed',
))


@dataclass(frozen=True)
class ContinuousConfig:
    # The circular planner mask proposes routes; this independent rectangle
    # checks the actual swept body before ANY moving decision is published.
    oriented_footprint_enabled: bool = False
    footprint_length_m: float = .40
    footprint_width_m: float = .30
    startup_gate_enabled: bool = True
    startup_min_scans: int = 3
    startup_min_valid_beams: int = 8
    startup_forward_min_m: float = .30
    # Build the initial branch ledger from a fixed number of valid scans.  Once
    # that window closes, stationary preview keeps integrating/revalidating
    # sensor data but cannot add, retire or reselect persistent obligations
    # until the first actuator takeover.  This removes operator wait time from
    # the initial branch choice without clearing the live map at takeover.
    preactivation_ledger_freeze_enabled: bool = False
    preactivation_warmup_scans: int = 20
    route_coverage_radius_m: float = .25
    completion_confirm_s: float = 2.0
    stuck_s: float = 4.0
    progress_distance_m: float = .08
    forward_recovery_distance_m: float = .45
    forward_recovery_half_angle_deg: float = 75.
    recovery_target_timeout_s: float = 15.
    recovery_failed_target_radius_m: float = .30
    recovery_retry_s: float = 20.
    alignment_grace_s: float = 40.
    # Accepted for compatibility with installed parameter files. Automatic
    # reverse and fixed-angle scanning are no longer recovery actions.
    back_distance_m: float = .25
    back_timeout_s: float = 4.0
    # Unknown-cave dead ends retrace the measured centre trajectory in reverse
    # instead of requesting a fixed-centre 180-degree gait turn.  Fixed course
    # mode keeps its existing scripted turns.
    reverse_retrace_enabled: bool = False
    # A quadruped's gait turn can translate the body centre even when the SDK
    # command is nominally in-place.  Reserve that uncertainty only for a
    # near-180 turn; ordinary corridor tracking keeps the measured rectangle.
    turn_center_drift_reserve_m: float = 0.
    turn_staging_backtrack_m: float = .30
    sweep_angle_deg: float = 35.
    sweep_timeout_s: float = 15.
    turn_timeout_s: float = 40.
    external_displacement_m: float = .35
    branch_merge_radius_m: float = .45
    branch_visit_radius_m: float = .25
    # Keep the original task endpoint by default. The clearance-only endpoint
    # experiment changed the approach path, but its endpoint clearance did not
    # describe the earlier pose where the existing visit rule starts a return.
    arrival_region_enabled: bool = False
    # The ROS launcher derives this from the SAME intent-output configuration.
    # Zero keeps the exact target for unsupported parameter-file layouts.
    arrival_stop_slack_m: float = .05
    branch_retry_s: float = 20.
    branch_blocked_confirm_s: float = 3.
    branch_blocked_min_scans: int = 3
    frontier_refresh_s: float = 1.
    # Bound work admitted by each global ledger refresh and each route-choice
    # pass.  Existing pending/deferred obligations remain in the ledger; an
    # overflow frontier is reconsidered on the next refresh.
    ledger_max_new_tasks_per_refresh: int = 2
    ledger_candidate_workset_size: int = 8
    route_replan_s: float = .5
    local_validation_size_m: float = 8.
    recovery_cycles_before_defer: int = 2
    known_unvisited_routes_enabled: bool = True
    # Dedicated field-trial policy: after one committed physical branch has
    # ended in repeatedly failed, observed recovery, keep the remaining ledger
    # for diagnostics but route back to the recorded mission origin.  The core
    # default is deliberately off; dedicated single-branch trials may enable it.
    single_branch_return_enabled: bool = False
    single_branch_terminal_confirm_s: float = 3.0
    single_branch_terminal_min_scans: int = 3
    # Exhausted recovery is not physical dead-end evidence when the forward
    # sector itself is barely observed.  The field profile uses 20: the false
    # mid-corridor turn on 2026-11-12 had only 12--18 finite forward returns,
    # while the recorded physical terminals had at least 21.
    physical_terminal_min_forward_beams: int = 20
    # Multi-branch missions need the same deterministic terminal turn without
    # inheriting the older single-branch shortcut.  Zero keeps the generic
    # mission unbounded; a field profile sets its required completed-exit count.
    required_physical_branch_exits: int = 0
    # Mission-level return guard.  The clock starts at the first actuator
    # takeover, not when the planner process starts.  Only the reserved return
    # window freezes a route over the actually executed centre trajectory and
    # gives that route exclusive ownership until the recorded origin is
    # reached.  Ordinary planner pauses never trigger this policy early.
    failsafe_return_enabled: bool = False
    mission_timeout_s: float = 600.0
    return_reserve_s: float = 180.0
    failsafe_trail_merge_radius_m: float = .12
    failsafe_trail_lookahead_m: float = .30

    def __post_init__(self):
        for name, value in vars(self).items():
            if name in ('arrival_stop_slack_m', 'turn_center_drift_reserve_m'):
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0.:
                    raise ValueError('continuous arrival_stop_slack_m must be finite and nonnegative')
                continue
            if name in ('known_unvisited_routes_enabled', 'startup_gate_enabled',
                        'preactivation_ledger_freeze_enabled', 'arrival_region_enabled',
                        'oriented_footprint_enabled', 'reverse_retrace_enabled',
                        'single_branch_return_enabled', 'failsafe_return_enabled'):
                if type(value) is not bool:
                    raise ValueError('continuous known-unvisited switch must be boolean')
                continue
            if name == 'required_physical_branch_exits':
                if type(value) is not int or value < 0:
                    raise ValueError('continuous required_physical_branch_exits must be a nonnegative integer')
                continue
            if name in ('startup_min_scans', 'startup_min_valid_beams',
                        'preactivation_warmup_scans', 'branch_blocked_min_scans',
                        'ledger_max_new_tasks_per_refresh',
                        'ledger_candidate_workset_size',
                        'single_branch_terminal_min_scans',
                        'physical_terminal_min_forward_beams') and type(value) is not int:
                raise ValueError('continuous ' + name + ' must be an integer')
            if not math.isfinite(value) or value <= 0:
                raise ValueError('continuous ' + name + ' must be finite and positive')
        if not (.05 <= self.footprint_width_m <= 2. and .05 <= self.footprint_length_m <= 2.):
            raise ValueError('continuous footprint dimensions must be in [0.05, 2] metres')
        if not 5. <= self.sweep_angle_deg <= 90.:
            raise ValueError('continuous sweep angle must be in [5, 90] degrees')
        if self.back_distance_m > .5:
            raise ValueError('continuous back distance must not exceed 0.5 m')
        if type(self.recovery_cycles_before_defer) is not int:
            raise ValueError('continuous recovery cycle count must be an integer')
        if not 5. <= self.forward_recovery_half_angle_deg < 90.:
            raise ValueError('continuous forward recovery half angle must be in [5, 90)')
        if self.return_reserve_s >= self.mission_timeout_s:
            raise ValueError('continuous return reserve must be less than mission timeout')
        if self.failsafe_trail_merge_radius_m > .30:
            raise ValueError('continuous failsafe trail merge radius must not exceed 0.30 m')


class ContinuousExplorer:
    """Proxy with preserved maps, explicit takeover, and bounded recovery.

    ``config`` remains the wrapped ExplorerConfig for existing ROS adapters;
    new settings are exposed as ``continuous_config``.  ``clock`` is injectable
    for deterministic tests and defaults to ``time.monotonic``.
    """

    def __init__(self, base, config=ContinuousConfig(), clock=None):
        self.base = base
        self.continuous_config = config
        self._clock = clock or time.monotonic
        self._course = hasattr(base, 'course_config')
        if self._course:
            # Keep the course endpoint event, but NEVER forward its unchecked
            # drawing-only fallback.  One supervisor owns recovery and keeps
            # the configured physical footprint at its original size.
            base.course_config = replace(base.course_config, fallback_motion=True,
                adaptive_radius_enabled=False, recover_enabled=False)
        self._initialize()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def _initialize(self):
        self._footprint_context = None
        self._footprint_verdicts = {}
        self._footprint_diagnostics = {}
        self.control_active = True
        self.strategy = 'initializing'
        self.last_pose_xy_yaw = None
        self._home = None
        self._initial_yaw = None
        self._actual_trail = []
        self._reverse_retrace = None
        self._reverse_retrace_candidate = None
        self._reverse_retrace_consumed_switch_sequence = 0
        self._turn_staging = None
        self._trail_buckets = {}
        self._trail_cell_origin = getattr(self.grid, 'origin_xy', None)
        self._travelled_away = False
        self._clock_previous = None
        self._time = 1.
        self._last_sensor_stamp = None
        self._sensor_clock_resets = 0
        self._last_refresh = -math.inf
        self._ledger = []
        self._junction_observer = JunctionObserver()
        self._selected_id = None
        self._branch_commitment = None
        self._branch_switch = None
        self._branch_switch_sequence = 0
        self._route_block_evidence = None
        self._explicit_return = False
        self._auto_return = False
        self._single_branch_terminal_proof = None
        self._single_branch_return_latched = False
        self._single_branch_return_trigger = None
        self._branch_exit_terminal_proof = None
        self._branch_exit_pending = None
        self._branch_exit_turn_latched = False
        self._branch_exit_trigger = None
        self._branch_exit_return = None
        self._completed_branch_exits = []
        self._mission_started_s = None
        self._failsafe_return_latched = False
        self._failsafe_return_trigger = None
        self._failsafe_home_path = None
        self._last_completed_branch = None
        self._ever_departed = False
        self._first_branch_committed = False
        self._mission_result = None
        self._forced_stop = None
        self._phase = None
        self._phase_since = self._time
        self._phase_origin = None
        self._recovery_target = None
        self._recovery_escape = False
        self._recovery_side_route = False
        self._recovery_escape_heading = None
        self._junction_alignment_goal = None
        self._tracking_action = None
        self._tracking_diagnostics = {}
        self._failed_turn_yaw = None
        self._failed_turn_origin = None
        self._recovery_alternative_attempts = 0
        self._recovery_alternative_result = None
        self._recovery_rejection = None
        self._recovery_failed_targets = []
        self._recovery_search_after = self._time
        self._recovery_retry_after = self._time
        self._recovery_alignment_allowance = 0.
        self._recovery_wait_reason = 'continuous_no_observed_forward_route'
        self._recovery_failure_count = 0
        self._recovery_cycles = 0
        self._recovery_due_to_block = False
        self._progress_origin = None
        self._progress_yaw = None
        self._progress_since = self._time
        self._alignment_since = None
        self._alignment_finished = False
        self._translation_progress_m = 0.
        self._turn_signature = None
        self._turn_since = self._time
        self._turn_best_error = math.inf
        self._inactive_yaw = None
        self._decision = None
        self._startup_complete = not self.continuous_config.startup_gate_enabled
        self._startup_valid_scans = 0
        self._startup_required_scans = max(
            self.continuous_config.startup_min_scans,
            (self.continuous_config.preactivation_warmup_scans
             if self.continuous_config.preactivation_ledger_freeze_enabled else 0))
        self._activation_session_started = False
        self._preactivation_ledger_frozen = False
        self._preactivation_ledger_signature = None
        self._preactivation_selected_id = None
        self._candidate_workset_offset = 0
        self._candidate_workset_ids = ()
        self._entry_gate = getattr(self.base, 'entry_gate',
            EntryGate(self.config.entry_distance_m, self.config.entry_half_angle_deg))
        self._entry_goal_xy = None
        self._entry_block_reason = None
        self._entry_blocked_since = None
        self._entry_blocked_scans = 0
        self._input_diagnostics = {}
        self._coverage_empty_since = None
        self._home_confirm_since = None
        # Report the complete wrapper, not only the wrapped single-frontier
        # planner exposed by __getattr__. No sensor stamps are rewritten.
        self.last_update_timing_s = {}
        self._update_started_wall = None
        self._decision_started_wall = None
        self._route_cache = None
        self._last_tracking_rejection = None
        self._failed_route_key = None
        self._failed_route_time = -math.inf
        self._failed_route_wait_reason = None
        self._global_layers_this_update = None
        self._local_layer_snapshot = None
        self._local_layer_border = 0
        self._global_plan_stamp_s = None
        self._base_plan_token = None
        self._base_plan_source_stamp = None
        self._revalidation_stamp_s = None
        self._route_revalidated = False
        self._planning_metrics = dict(global_searches=0, route_cache_hits=0,
            route_cache_misses=0, route_invalidations=0, local_validations=0,
            global_layer_builds=0, local_layer_builds=0, mapping_only_updates=0,
            ledger_refreshes=0, failed_search_waits=0,
            ledger_new_tasks=0, ledger_new_tasks_deferred=0,
            ledger_candidate_total=0, ledger_candidate_workset=0,
            entry_searches=0, entry_invalidations=0, entry_retargets=0, entry_window_cells=0,
            last_invalidation=None, local_cells=0, global_cells=0,
            global_layers_s=0., global_route_search_s=0.)

    def reset(self, start_pose=None):
        self.base.reset(start_pose)
        self._initialize()

    def request_stop(self, reason):
        self._forced_stop = str(reason)
        self.base.request_stop(reason)
        self._turn_staging = None
        self._branch_exit_pending = None
        self._branch_exit_return = None
        self._cancel_recovery()

    def set_control_active(self, active):
        if type(active) is not bool:
            raise ValueError('control_active must be boolean')
        if active and not self._activation_session_started:
            # Takeover is deliberately only a latch transition.  The motion
            # relay can publish control_active after sending its first command;
            # clearing the map or entering another invalid warmup here would
            # therefore create a one-command-then-stop window.
            self._activation_session_started = True
            self._mission_started_s = self._time
            self._preactivation_ledger_frozen = False
        if active != self.control_active:
            if (self._last_sensor_stamp is not None
                    and float(self._clock()) > self._clock_previous):
                # Account for the interval under its previous control state,
                # including pauses during which no scans reached the owner.
                self._tick(self._last_sensor_stamp)
            self.control_active = active
            if not active:
                self._junction_observer.pause()
            # A brief output watchdog pause is not a new mission or a failed
            # recovery cycle. Keep its target/debt; _tick freezes deadlines.
            # Actual displacement still invalidates geometry in _remember_pose.
            self._inactive_yaw = None

    def request_return_home(self):
        self._invalidate_route('return_requested')
        self._turn_staging = None
        self._explicit_return = True
        self._auto_return = False
        self._single_branch_terminal_proof = None
        self._single_branch_return_latched = False
        self._single_branch_return_trigger = None
        self._branch_exit_terminal_proof = None
        self._branch_exit_pending = None
        self._branch_exit_turn_latched = False
        self._branch_exit_return = None
        self._selected_id = None
        self._branch_commitment = None
        self._cancel_recovery()
        self._clear_base_local_action()

    def mission_metadata(self, include_ledger=True):
        result = dict(self.base.mission_metadata())
        result.update(
            local_footprint_policy=('oriented-rectangle-sweep-v1'
                if self.continuous_config.oriented_footprint_enabled else 'legacy-circle-v1'),
            footprint_length_m=self.continuous_config.footprint_length_m,
            footprint_width_m=self.continuous_config.footprint_width_m,
            proposal_radius_m=self.config.traversability.robot_radius_m,
            local_footprint_validation=dict(self._footprint_diagnostics))
        counts = {state: sum(item['status'] == state for item in self._ledger)
                  for state in ('pending', 'visited', 'deferred', 'resolved_observation')}
        result.update(continuous_enabled=True, control_active=self.control_active,
            strategy=self.strategy, last_pose_xy_yaw=self.last_pose_xy_yaw,
            continuous_home_xy=self._home, return_home_requested=self._explicit_return,
            continuous_returning_home=self._explicit_return or self._auto_return,
            single_branch_return_enabled=self.continuous_config.single_branch_return_enabled,
            single_branch_return_latched=self._single_branch_return_latched,
            single_branch_terminal_proof=(None if self._single_branch_terminal_proof is None
                                          else dict(self._single_branch_terminal_proof)),
            single_branch_return_trigger=(None if self._single_branch_return_trigger is None
                                           else dict(self._single_branch_return_trigger)),
            required_physical_branch_exits=(
                self.continuous_config.required_physical_branch_exits),
            physical_terminal_min_forward_beams=(
                self.continuous_config.physical_terminal_min_forward_beams),
            completed_physical_branch_exits=len(self._completed_branch_exits),
            physical_branch_exit_records=[dict(item) for item in self._completed_branch_exits],
            branch_exit_turn_latched=self._branch_exit_turn_latched,
            branch_exit_pending=(None if self._branch_exit_pending is None
                                 else dict(self._branch_exit_pending)),
            branch_exit_terminal_proof=(None if self._branch_exit_terminal_proof is None
                                        else dict(self._branch_exit_terminal_proof)),
            branch_exit_trigger=(None if self._branch_exit_trigger is None
                                 else dict(self._branch_exit_trigger)),
            branch_exit_return=(None if self._branch_exit_return is None else dict(
                policy=self._branch_exit_return.get('policy'),
                phase=('turn_trace_rejoin'
                       if self._branch_exit_return.get('turn_trace_active')
                       else 'pre_turn_trail_return'),
                goal_xy=list(self._branch_exit_return['goal_xy']),
                frozen_pose_count=len(self._branch_exit_return['path_xy']),
                turn_trace_pose_count=len(
                    self._branch_exit_return.get('turn_trace_xy') or ()),
                turn_trace_cursor_index=self._branch_exit_return.get(
                    'turn_trace_cursor'),
                turn_trace_target_index=self._branch_exit_return.get(
                    'turn_trace_target_index'),
                anchor_trail_index=self._branch_exit_return.get(
                    'anchor_trail_index'),
                terminal_trail_index=self._branch_exit_return.get(
                    'terminal_trail_index'),
                cursor_index=self._branch_exit_return['cursor'],
                target_index=self._branch_exit_return.get('target_index'))),
            failsafe_return_enabled=self.continuous_config.failsafe_return_enabled,
            mission_timeout_s=self.continuous_config.mission_timeout_s,
            return_reserve_s=self.continuous_config.return_reserve_s,
            mission_elapsed_s=(None if self._mission_started_s is None else
                               max(0., self._time-self._mission_started_s)),
            failsafe_return_latched=self._failsafe_return_latched,
            failsafe_return_policy=FAILSAFE_TRAIL_POLICY,
            failsafe_return_trigger=(None if self._failsafe_return_trigger is None
                                     else dict(self._failsafe_return_trigger)),
            failsafe_home_path=(None if self._failsafe_home_path is None else dict(
                active=True,
                frozen_pose_count=len(self._failsafe_home_path['path_xy']),
                cursor_index=self._failsafe_home_path['cursor'],
                target_index=self._failsafe_home_path.get('target_index'),
                graph_node_count=self._failsafe_home_path['graph_node_count'],
                graph_merge_edge_count=self._failsafe_home_path['graph_merge_edge_count'],
                remaining_path_m=self._failsafe_remaining_path_m())),
            last_completed_branch=(None if self._last_completed_branch is None
                                   else dict(self._last_completed_branch)),
            pending_count=counts['pending'], visited_count=counts['visited'],
            deferred_count=counts['deferred'],
            resolved_observation_count=counts['resolved_observation'],
            selected_branch_id=self._selected_id,
            branch_commitment_policy=('configured-course-terminals' if self._course else 'branch-commitment-v1'),
            branch_selection_policy=BRANCH_SELECTION_POLICY,
            global_planning_policy=('configured-course-layers' if self._course else 'observed-bounds-v1'),
            ledger_refresh_policy=LEDGER_REFRESH_POLICY,
            branch_arrival_policy=('clearance-in-existing-visit-region-v1'
                if self.continuous_config.arrival_region_enabled else 'original-task-endpoint-v1'),
            branch_arrival_region=(None if self._route_cache is None else
                                  self._route_cache.get('arrival_region')),
            branch_commitment=(None if self._branch_commitment is None
                               else dict(self._branch_commitment)),
            branch_switch=(None if self._branch_switch is None else dict(self._branch_switch)),
            route_block_evidence=self._route_block_evidence,
            recovery_phase=self._phase, recovery_cycles=self._recovery_cycles,
            recovery_policy=RECOVERY_POLICY,
            recovery_trigger=(None if self._phase is None else
                ('route_unavailable' if self._recovery_due_to_block else 'translation_stalled')),
            recovery_target_xy=self._recovery_target,
            recovery_exiting_inflation=self._recovery_escape,
            recovery_route_kind=(None if self._phase != 'forward' else
                ('clearance_escape' if self._recovery_escape else
                 'observed_side_route' if self._recovery_side_route else 'observed_forward_route')),
            recovery_alternative_attempts=self._recovery_alternative_attempts,
            recovery_alternative_result=self._recovery_alternative_result,
            recovery_rejection=self._recovery_rejection,
            recovery_target_yaw_rad=self._recovery_escape_heading,
            junction_alignment_active=self._junction_alignment_goal is not None,
            tracking_geometry_policy='separate-turn-and-translation-v1',
            tracking_geometry=dict(self._tracking_diagnostics),
            last_tracking_rejection=self._last_tracking_rejection,
            blocked_observation_policy='fresh-scan-during-recovery-v1',
            recovery_failed_turn_yaw_rad=self._failed_turn_yaw,
            recovery_failed_target_count=len(self._recovery_failed_targets),
            recovery_failure_count=self._recovery_failure_count,
            recovery_retry_after_s=self._recovery_retry_after,
            translation_progress_m=self._translation_progress_m,
            translation_stalled_for_s=max(0., self._time-self._progress_since),
            alignment_grace_active=(self._alignment_since is not None
                and not self._alignment_finished
                and self._time-self._alignment_since < self.continuous_config.alignment_grace_s),
            recorded_actual_pose_count=len(self._actual_trail),
            reverse_retrace_enabled=self.continuous_config.reverse_retrace_enabled,
            turn_center_drift_reserve_m=self.continuous_config.turn_center_drift_reserve_m,
            turn_staging_backtrack_m=self.continuous_config.turn_staging_backtrack_m,
            turn_staging=(None if self._turn_staging is None else dict(
                phase=self._turn_staging['phase'],
                goal_xy=list(self._turn_staging['goal_xy']),
                target_yaw_rad=self._turn_staging['target_yaw'],
                direction=self._turn_staging['direction'],
                policy=self._turn_staging.get('policy', 'clearance-staged-v1'))),
            reverse_retrace=(None if self._reverse_retrace is None else dict(
                active=True,
                trigger_source=self._reverse_retrace.get('trigger_source'),
                goal_kind=self._reverse_retrace['goal_kind'],
                goal_xy=list(self._reverse_retrace['goal_xy']),
                frozen_pose_count=len(self._reverse_retrace['path_xy']),
                cursor_index=self._reverse_retrace['cursor'],
                target_index=self._reverse_retrace.get('target_index'))),
            reverse_retrace_candidate=(None if self._reverse_retrace_candidate is None else dict(
                switch_sequence=self._reverse_retrace_candidate['switch_sequence'],
                scan_count=self._reverse_retrace_candidate['scan_count'],
                confirming_for_s=max(0., self._time-
                    self._reverse_retrace_candidate['since_s']))),
            monotonic_mission_time_s=self._time,
            sensor_clock_reset_count=self._sensor_clock_resets,
            mission_result=self._mission_result,
            startup_complete=self._startup_complete,
            startup_valid_scans=self._startup_valid_scans,
            startup_required_scans=self._startup_required_scans,
            activation_session_started=self._activation_session_started,
            preactivation_ledger_frozen=self._preactivation_ledger_frozen,
            preactivation_ledger_signature=self._preactivation_ledger_signature,
            preactivation_selected_id=self._preactivation_selected_id,
            ledger_candidate_workset_limit=(
                self.continuous_config.ledger_candidate_workset_size),
            ledger_candidate_workset_ids=list(self._candidate_workset_ids),
            entry_commitment_active=self._entry_active(),
            entry_progress_m=self._entry_gate.progress_m,
            entry_goal_xy=self._entry_goal_xy,
            entry_block_reason=self._entry_block_reason,
            input_diagnostics=dict(self._input_diagnostics),
            junction_passages=self._junction_observer.passages,
            last_junction_exit_bearings_deg=self._junction_observer.last_exits,
            route_coverage_radius_m=self.continuous_config.route_coverage_radius_m,
            coverage_scope=('configured_course_terminals' if self._course
                            else 'observed_frontiers_and_unvisited_reachable_routes'),
            coverage_claim='no_claim_about_unobserved_physical_branches')
        if include_ledger:
            result['branch_ledger'] = [dict(item) for item in self._ledger]
        result.update(planning_metrics=dict(self._planning_metrics),
            global_plan_stamp_s=self._global_plan_stamp_s,
            revalidation_stamp_s=self._revalidation_stamp_s,
            route_revalidated=self._route_revalidated)
        return result

    def _tick(self, stamp):
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError('continuous clock must be finite')
        delta = 0. if self._clock_previous is None else max(0., now-self._clock_previous)
        self._clock_previous = now
        elapsed = max(delta, 1.e-6)
        self._time += elapsed
        if not self.control_active:
            self._phase_since += elapsed
            self._progress_since += elapsed
            self._turn_since += elapsed
            if self._alignment_since is not None:
                self._alignment_since += elapsed
        if self._last_sensor_stamp is not None and stamp < self._last_sensor_stamp:
            self._sensor_clock_resets += 1
        self._last_sensor_stamp = stamp

    def _clear_base_local_action(self, preserve_turn=False):
        # Do not touch the map, home, initial heading or completed terminal list.
        base = self.base
        for field in ('_return_plan_stamp', '_end_since', '_stuck_since',
                      '_recover_back_since', '_recover_target_xy', '_recover_phase'):
            if hasattr(base, field):
                setattr(base, field, None)
        for field in ('_return_path', '_path_xy'):
            if hasattr(base, field):
                setattr(base, field, np.empty((0, 2)))
        for field in ('_waypoint_xy', '_active_frontier_xy'):
            if hasattr(base, field):
                setattr(base, field, None)
        if hasattr(base, '_updates_since_plan'):
            base._updates_since_plan = base.config.planner.replan_interval_updates
        if getattr(base, 'mission_phase', '') == 'stopped':
            return
        if hasattr(base, '_completion_reason'):
            base._completion_reason = None
        if preserve_turn:
            return
        if getattr(base, '_course_turn_pending', False):
            base._course_turn_pending = False
            base._turn_done = True
            base.mission_phase = 'course_' + base.STAGES[base._course_index]
        elif getattr(base, 'mission_phase', '') == 'turnaround':
            base._turn_done = True
            base.mission_phase = 'returning'

    def _cancel_recovery(self, *, preserve_tracking=False):
        if not preserve_tracking:
            self._tracking_action = None
        self._phase = None
        self._phase_origin = None
        self._recovery_target = None
        self._recovery_escape = False
        self._recovery_side_route = False
        self._recovery_escape_heading = None
        if not preserve_tracking:
            self._junction_alignment_goal = None
        self._progress_since = self._time
        self._alignment_since = None
        self._alignment_finished = False
        # A completed local route starts a fresh translation baseline.
        if self.last_pose_xy_yaw is not None:
            self._progress_origin = self.last_pose_xy_yaw[:2]
            self._progress_yaw = self.last_pose_xy_yaw[2]

    def _release_completed_selection(self, item, reason):
        """End every local action owned by a task which just completed."""
        if self._selected_id != item['id']:
            return
        commitment = (None if self._branch_commitment is None
                      else deepcopy(self._branch_commitment))
        approach = (None if commitment is None else
                    list(commitment.get('approach_xy', ())))
        stored_index = (None if commitment is None else
                        commitment.get('approach_trail_index'))
        approach_index = max(0, len(self._actual_trail)-1)
        if stored_index is not None and self._actual_trail:
            approach_index = min(max(0, int(stored_index)),
                                 len(self._actual_trail)-1)
        elif approach and self._actual_trail:
            approach_index = min(range(len(self._actual_trail)),
                key=lambda index: (math.dist(self._actual_trail[index], approach),
                                   -index))
        target = (None if commitment is None else
                  commitment.get('target_xy'))
        target_distance = (None if target is None
            or self.last_pose_xy_yaw is None else
            math.dist(self.last_pose_xy_yaw[:2], target))
        # Task completion only closes one observation objective.  It is useful
        # context if a physical terminal is proved later, but it is never, by
        # itself, permission to turn around.  In the 2026-11-12 field run a
        # disappearing frontier still 0.631 m away took terminal ownership and
        # generic route alignment looked like an early U-turn.  Preserve the
        # diagnostic distance gate, while leaving route ownership to the normal
        # ledger until a complete front-wall observation is sustained.
        terminal_allowance = max(
            .75, self.continuous_config.forward_recovery_distance_m+.25)
        physical_exit_candidate = (
            reason != 'selected_frontier_observation_resolved'
            or (target_distance is not None
                and target_distance <= terminal_allowance))
        self._last_completed_branch = dict(id=item['id'], reason=reason,
            completed_s=self._time,
            pose_xy=(None if self.last_pose_xy_yaw is None
                     else list(self.last_pose_xy_yaw[:2])),
            trail_index=max(0, len(self._actual_trail)-1),
            approach_xy=approach,
            approach_trail_index=approach_index,
            heading_rad=(None if commitment is None else
                         commitment.get('heading_rad')),
            target_xy=(None if target is None else list(target)),
            target_distance_m=target_distance,
            physical_exit_candidate=physical_exit_candidate,
            physical_exit_candidate_allowance_m=terminal_allowance)
        self._last_completed_branch['physical_exit_requires_wall_proof'] = True
        if (self._branch_exit_pending is not None
                and self._branch_exit_pending.get('id') == item['id']):
            self._branch_exit_pending = None
        self._selected_id = None
        self._branch_commitment = None
        self._recovery_cycles = 0
        if (reason == 'selected_task_arrived' and self._phase == 'forward'
                and self._recovery_target is not None):
            # Arrival completes the branch obligation, but an active terminal
            # recovery remains the locally validated way out of the branch
            # end.  _recover owns this short route until it reaches or rejects
            # the target.  Clearing it here can replace it immediately with a
            # single large near-reversal toward the next distant task.
            self._invalidate_route(reason)
            return
        # The selected task owns its recovery phase and pinned tracking action.
        # Leaving either alive after an observation disappears prevents the
        # next pending branch from taking over.
        self._cancel_recovery()
        self._invalidate_route(reason)

    def _remember_pose(self, pose):
        point = (float(pose.x), float(pose.y))
        preactivation_entry = (
            not self._course and not self._explicit_return
            and not self.control_active and not self._activation_session_started
            and self._entry_active())
        if preactivation_entry:
            # The quadruped may be localized while sitting and be stood up
            # before the motion relay takes control.  The rigidly mounted LiDAR
            # then moves backwards as well as upwards even though no navigation
            # command was executed.  Keep the mission start at the latest
            # pre-takeover pose so that this posture change cannot consume, or
            # move behind, the one-way entrance gate.  Once takeover is latched,
            # watchdog pauses must never re-anchor an active mission.
            # Measure from the last accepted anchor, not the previous sensor
            # sample.  Otherwise a slow posture transition made of subthreshold
            # steps can move the anchor while leaving its old entry goal alive.
            significant_shift = (
                math.dist(point, self._entry_gate.origin) >= .02
                or abs(math.atan2(
                    math.sin(float(pose.yaw)-self._entry_gate.yaw),
                    math.cos(float(pose.yaw)-self._entry_gate.yaw)))
                    >= math.radians(2.))
            if significant_shift:
                self._entry_gate.reset(pose)
                self._home = point
                self._initial_yaw = float(pose.yaw)
                # No command-owned trajectory exists before takeover.  Do not
                # let sitting-to-standing motion count as route coverage or
                # departure.
                self._actual_trail = []
                self._trail_buckets = {}
                self._travelled_away = False
                self._ever_departed = False
                self._entry_goal_xy = None
                self._entry_blocked_since = None
                self._entry_blocked_scans = 0
                self._invalidate_route('preactivation_entry_origin_shift')
            else:
                self._entry_gate.update(pose)
        else:
            self._entry_gate.update(pose)
        if (self._failed_turn_origin is not None and math.dist(point, self._failed_turn_origin)
                >= self.continuous_config.progress_distance_m):
            self._failed_turn_yaw = None
            self._failed_turn_origin = None
        if self._home is None:
            self._home = point
            self._initial_yaw = float(pose.yaw)
        if math.dist(point, self._home) >= self.config.return_min_departure_m:
            self._ever_departed = True
        previous = self.last_pose_xy_yaw
        displaced = previous is not None and math.dist(point, previous[:2]) > self.continuous_config.external_displacement_m
        if not self._course and getattr(self.base, 'mission_phase', '') == 'turnaround':
            origin = getattr(self.base, '_turn_origin', None)
            # An external job may move smoothly in small increments. Compare
            # with the latched turn origin, not only the last sensor frame.
            displaced |= (origin is not None and math.dist(point, origin)
                          > self.continuous_config.external_displacement_m)
        if displaced:
            self._invalidate_route('external_displacement')
            self._entry_goal_xy = None
            self._entry_blocked_since = None
            self._entry_blocked_scans = 0
            self._cancel_recovery()
            self._junction_alignment_goal = None
            self._recovery_failed_targets = []
            self._recovery_retry_after = self._time
            self._clear_base_local_action()
            self._progress_origin = None
            self._turn_signature = None
            self._inactive_yaw = None
        if not self._actual_trail or math.dist(point, self._actual_trail[-1]) >= .05:
            self._actual_trail.append(point)
            origin = self._trail_cell_origin
            resolution = self.config.map.resolution_m
            key = (point if origin is None else
                   (math.floor((point[0]-origin[0])/resolution),
                    math.floor((point[1]-origin[1])/resolution)))
            # One observed point per immutable world-grid cell is sufficient
            # for the trail exception. The full actual trajectory is retained.
            self._trail_buckets.setdefault((math.floor(point[0]), math.floor(point[1])), {})[key] = point
        self._travelled_away |= math.dist(point, self._home) > self.continuous_config.progress_distance_m
        self.last_pose_xy_yaw = (point[0], point[1], float(pose.yaw))

    def _trail_in_snapshot(self, snapshot, local=False):
        if not local:
            return self._actual_trail
        x0, y0 = snapshot.origin_xy
        x1 = x0+snapshot.shape[1]*snapshot.resolution_m
        y1 = y0+snapshot.shape[0]*snapshot.resolution_m
        return (point for x in range(math.floor(x0), math.floor(x1)+1)
                for y in range(math.floor(y0), math.floor(y1)+1)
                for point in self._trail_buckets.get((x, y), {}).values())

    def _layers(self, *, include_inflation=False, local_pose=None):
        local = local_pose is not None and hasattr(self.grid, 'snapshot_window')
        if local:
            # Preserve a complete obstacle halo. Never clear an artificial
            # window edge before footprint inflation has seen its neighbours.
            cfg = self.config.traversability
            halo = self._geometry_radius()+cfg.safety_margin_m+self.config.map.resolution_m
            size = max(self.continuous_config.local_validation_size_m,
                       2.*(self.config.planner.waypoint_lookahead_m+halo+.2))
            snapshot = self.grid.snapshot_window((local_pose.x, local_pose.y), size+2.*halo)
            if self._course and self.base.course_anchor_xy_yaw is not None:
                snapshot = self.base._planning_snapshot(snapshot)
            inflated = inflate_occupied(snapshot, cfg)
            mask = (snapshot.classification == FREE) & ~inflated
            if self._course and self.base.course_anchor_xy_yaw is not None:
                _, planes = self.base._geometry_masks(snapshot)
                mask &= planes
            # No executable point can approach the crop boundary without the
            # halo needed to classify its inflated footprint.
            border = int(math.ceil(halo/snapshot.resolution_m))
            mask[:border] = mask[-border:] = False
            mask[:, :border] = mask[:, -border:] = False
            self._local_layer_snapshot, self._local_layer_border = snapshot, border
        elif self._course and self.base.course_anchor_xy_yaw is not None:
            snapshot, mask = self.base._course_layers(self.config.traversability)
        else:
            if not self._course and hasattr(self.grid, 'snapshot_observed'):
                halo = max(self.config.frontier.information_radius_m,
                    self.config.planner.path_clearance_target_m,
                    self._geometry_radius()
                    + self.config.traversability.safety_margin_m+self.config.map.resolution_m)
                points = list(self._actual_trail)
                points.extend(item['target_xy'] for item in self._ledger)
                if self._home is not None:
                    points.append(self._home)
                if self.last_pose_xy_yaw is not None:
                    points.append(self.last_pose_xy_yaw[:2])
                snapshot = self.grid.snapshot_observed(halo, include_points=points)
            else:
                snapshot = self.base._planning_snapshot()
            # Keep the inflation for the actual-trail exception below instead
            # of computing the same full map dilation twice in this scan.
            inflated = inflate_occupied(snapshot, self.config.traversability)
            mask = (snapshot.classification == FREE) & ~inflated
        # A recorded actual centre is physically traversed evidence, even if
        # an arm occludes that cell.  Never promote surrounding unknown space,
        # bridge unsampled trajectory gaps, or erase a known occupied cell.
        if not local and self._course and self.base.course_anchor_xy_yaw is not None:
            inflated = inflate_occupied(snapshot, self.config.traversability)
        for point in self._trail_in_snapshot(snapshot, local):
            if self._course and not self.base.point_allowed(*point):
                continue
            cell = snapshot.world_to_cell(point)
            if local and cell is not None and (cell[0] < border or cell[1] < border
                    or cell[0] >= mask.shape[0]-border or cell[1] >= mask.shape[1]-border):
                continue
            if cell is not None and not inflated[cell] and snapshot.classification[cell] != OCCUPIED:
                mask[cell] = True
        if include_inflation:
            return snapshot, mask, inflated
        return snapshot, mask

    def _global_layers(self):
        if self._global_layers_this_update is None:
            started = time.perf_counter()
            self._global_layers_this_update = self._layers(include_inflation=True)
            self._planning_metrics['global_layer_builds'] += 1
            self._planning_metrics['global_cells'] = int(self._global_layers_this_update[1].size)
            self._planning_metrics['global_layers_s'] = time.perf_counter()-started
        return self._global_layers_this_update

    def _observe_inputs(self, pose, scan, snapshot, mask, base_decision, *, inflated=None):
        ranges = np.asarray(scan.ranges_m)
        angles = np.asarray(scan.angles_rad)
        valid = np.isfinite(ranges) & (ranges > 0.) & (ranges <= scan.max_range_m)
        relative = np.arctan2(np.sin(angles), np.cos(angles))
        terminal_sector = np.abs(relative) <= math.radians(30.)
        terminal_ranges = ranges[terminal_sector]
        terminal_angles = relative[terminal_sector]
        terminal_coverage = (terminal_ranges.size >=
            self.continuous_config.physical_terminal_min_forward_beams
            and np.any(terminal_angles < -.2) and np.any(terminal_angles > .2))
        terminal_hits = (np.isfinite(terminal_ranges)
            & (terminal_ranges > 0.) & (terminal_ranges < scan.max_range_m)
            & (terminal_ranges <= self.config.dead_end_wall_distance_m))
        terminal_hit_count = int(np.count_nonzero(terminal_hits))
        terminal_hit_ratio = (0. if not terminal_ranges.size else
                              terminal_hit_count/float(terminal_ranges.size))
        terminal_wall = bool(terminal_coverage and terminal_hit_ratio >= .80)
        self._startup_valid_scans = (self._startup_valid_scans + 1
            if np.count_nonzero(valid) >= self.continuous_config.startup_min_valid_beams else 0)
        start = snapshot.world_to_cell((pose.x, pose.y))
        if inflated is None:
            inflated = inflate_occupied(snapshot, self.config.traversability)
        self._input_diagnostics = dict(
            base_reason=base_decision.reason,
            finite_hit_beams=int(np.count_nonzero(valid)),
            finite_forward_beams=int(np.count_nonzero(valid & (np.abs(angles) <= math.pi/3))),
            physical_terminal_sector_beams=int(terminal_ranges.size),
            physical_terminal_wall_hits=terminal_hit_count,
            physical_terminal_wall_hit_ratio=terminal_hit_ratio,
            physical_terminal_angular_coverage=bool(terminal_coverage),
            physical_terminal_wall_observed=terminal_wall,
            nan_beams=int(np.count_nonzero(np.isnan(ranges))),
            positive_infinite_beams=int(np.count_nonzero(np.isposinf(ranges))),
            known_free_cells=int(np.count_nonzero(snapshot.classification == FREE)),
            traversable_cells=int(np.count_nonzero(mask)),
            start_cell=None if start is None else list(start),
            start_classification=None if start is None else int(snapshot.classification[start]),
            start_traversable=False if start is None else bool(mask[start]),
            start_in_obstacle_inflation=False if start is None else bool(inflated[start]),
            robot_radius_m=self.config.traversability.robot_radius_m,
            safety_margin_m=self.config.traversability.safety_margin_m,
            footprint_frame='base_link', scan_ray_model='virtual_base_link_origin',
            map_resolution_m=snapshot.resolution_m,
            grid_inflation_radius_m=(self.config.traversability.robot_radius_m
                +self.config.traversability.safety_margin_m+snapshot.resolution_m/math.sqrt(2.)),
            nearest_occupied_square_distance_m=None, nearest_occupied_world_xy=None,
            nearest_occupied_body_xy=None)
        if start is not None and not mask[start]:
            # Only inspect the footprint neighbourhood, never a new full-map
            # distance transform. A blocked start's causative occupied cell is
            # necessarily within this inflation-sized ROI (if it is in this map).
            reach = int(math.ceil(self._input_diagnostics['grid_inflation_radius_m']
                                 /snapshot.resolution_m))+2
            r0, c0 = max(0, start[0]-reach), max(0, start[1]-reach)
            local = snapshot.classification[r0:start[0]+reach+1, c0:start[1]+reach+1]
            occupied = np.argwhere(local == OCCUPIED)
            if len(occupied):
                cells = occupied+np.asarray((r0, c0))
                lower = np.column_stack((snapshot.origin_xy[0]+cells[:, 1]*snapshot.resolution_m,
                                         snapshot.origin_xy[1]+cells[:, 0]*snapshot.resolution_m))
                distances = np.linalg.norm(np.asarray((pose.x, pose.y))-np.clip(
                    (pose.x, pose.y), lower, lower+snapshot.resolution_m), axis=1)
                nearest = int(np.argmin(distances))
                point = lower[nearest]+snapshot.resolution_m/2.
                dx, dy = point-np.asarray((pose.x, pose.y))
                self._input_diagnostics.update(
                    nearest_occupied_square_distance_m=float(distances[nearest]),
                    nearest_occupied_world_xy=list(map(float, point)),
                    nearest_occupied_body_xy=[float(dx*math.cos(pose.yaw)+dy*math.sin(pose.yaw)),
                                             float(-dx*math.sin(pose.yaw)+dy*math.cos(pose.yaw))])

    def _startup_decision(self, pose, snapshot, mask, base_decision):
        """Await real mapping evidence before permitting recovery or departure.

        The initial known-free entry route is allowed to bend around holes.
        It never inserts a drawing-only/unknown path into the occupancy map.
        """
        if self._startup_complete and not self._entry_active():
            return None
        if not self._startup_complete:
            self._cancel_recovery()
        if (not self._startup_complete and self._startup_valid_scans
                < self._startup_required_scans):
            return self._wait('continuous_startup_waiting_for_scan')
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not mask[start]:
            if self._entry_active():
                self._entry_block_reason = 'current_pose_not_connected'
            return self._wait('continuous_startup_pose_not_connected')
        if self._entry_active():
            return self._entry_decision(pose, snapshot, mask)
        if self._usable(base_decision, pose, snapshot, mask) and base_decision.motion_mode == 'track':
            w = base_decision.waypoint_xy
            projection = (w[0]-pose.x)*math.cos(self._initial_yaw)+(w[1]-pose.y)*math.sin(self._initial_yaw)
            if projection >= min(.10, self.continuous_config.startup_forward_min_m):
                self._startup_complete = True
                self._progress_origin = (pose.x, pose.y)
                self._progress_since = self._time
                return base_decision
        # A fully observed short passage need not contain an unknown frontier.
        # Find a connected forward goal without requiring every drawing-centre
        # cell before it to be observed. The route itself must be observed free.
        distance, parents = dijkstra_grid(mask, start, snapshot.resolution_m)
        cells = np.argwhere(np.isfinite(distance))
        if len(cells):
            points = np.asarray([snapshot.cell_to_world(c) for c in cells])
            delta = points-np.asarray((pose.x, pose.y))
            forward = delta[:, 0]*math.cos(self._initial_yaw)+delta[:, 1]*math.sin(self._initial_yaw)
            lateral = -delta[:, 0]*math.sin(self._initial_yaw)+delta[:, 1]*math.cos(self._initial_yaw)
            minimum = self.continuous_config.startup_forward_min_m
            horizon = max(minimum, self.config.planner.waypoint_lookahead_m)
            eligible = ((forward >= minimum) & (forward <= horizon+snapshot.resolution_m)
                        & (np.abs(lateral) <= forward*math.tan(math.radians(self.config.entry_half_angle_deg))))
            choices = np.flatnonzero(eligible)
            if len(choices):
                score = forward[choices]-2.*np.abs(lateral[choices])
                goal = tuple(map(int, cells[choices[int(np.argmax(score))]]))
                route = reconstruct_path(parents, start, goal)
                # A route which first turns out of the entrance is not entry.
                xy = path_to_world(snapshot, route)
                projections = ((xy[:,0]-self._home[0])*math.cos(self._initial_yaw)
                               +(xy[:,1]-self._home[1])*math.sin(self._initial_yaw))
                if len(route) and np.all(projections >= -.15):
                    waypoint = traversable_lookahead_waypoint(snapshot, mask, route,
                        self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
                        minimum_distance_m=.05)
                    if waypoint is not None and (not self._course or self.base.point_allowed(*waypoint)):
                        self._startup_complete = True
                        self._progress_origin = (pose.x, pose.y)
                        self._progress_since = self._time
                        return self._motion(pose, 'continuous_entry_tracking', waypoint, xy)
        return self._wait('continuous_startup_no_forward_route')

    def _entry_active(self):
        return not self._course and self._entry_gate.active and not self._explicit_return

    def _entry_decision(self, pose, snapshot, mask):
        """Commit to an observed world goal until measured entry displacement.

        Previewing/aligning does not consume entry. Side branches stay in the
        global map/ledger and become selectable after the existing entry gate
        releases. A blocked goal is reported explicitly, never driven blindly.
        """
        travel, targets = self._entry_gate.masks(snapshot, pose)
        mask = mask & travel
        # A sub-metre entry must not flood-fill an entire visible room. This
        # bounded search only restricts planning extent; occupancy/inflation
        # above still uses the unchanged physical footprint and a full halo.
        remaining = max(0., self.config.entry_distance_m-self._entry_gate.progress_m)
        extent = max(1., remaining+.35, self.config.planner.waypoint_lookahead_m+.35)
        rows, columns = np.ogrid[:snapshot.shape[0], :snapshot.shape[1]]
        xs = snapshot.origin_xy[0]+(columns+.5)*snapshot.resolution_m
        ys = snapshot.origin_xy[1]+(rows+.5)*snapshot.resolution_m
        window = (np.abs(xs-pose.x) <= extent) & (np.abs(ys-pose.y) <= extent)
        mask &= window
        self._planning_metrics['entry_window_cells'] = int(np.count_nonzero(window))
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not mask[start]:
            self._entry_block_reason = 'current_pose_outside_entry_travel_region'
            return self._wait('continuous_entry_pose_not_connected')
        tolerance = max(.05, snapshot.resolution_m*1.5)
        if self._entry_goal_xy is not None and math.dist(
                (pose.x, pose.y), self._entry_goal_xy) <= tolerance:
            self._entry_goal_xy = None
            self._invalidate_route('entry_progress_goal_reached')
        if self._entry_goal_xy is not None:
            cached = self._reuse_route(pose, self._entry_goal_xy, snapshot, mask,
                                      'continuous_entry_tracking')
            if cached is not None:
                self._entry_block_reason = None
                self._entry_blocked_since = None
                self._entry_blocked_scans = 0
                return cached
        # This graph is the bounded CURRENT local snapshot, never a full map
        # ledger/frontier search. A still-visible committed goal keeps its id.
        self._planning_metrics['entry_searches'] += 1
        distance, parents = dijkstra_grid(mask, start, snapshot.resolution_m)
        goal = (None if self._entry_goal_xy is None else
                snapshot.world_to_cell(self._entry_goal_xy))
        if self._entry_goal_xy is not None and (goal is None or not np.isfinite(distance[goal])):
            self._entry_block_reason = 'committed_goal_not_currently_reachable'
            self._planning_metrics['entry_invalidations'] += 1
            self._invalidate_route('entry_route_blocked')
            if self._entry_blocked_since is None:
                self._entry_blocked_since = self._time
            self._entry_blocked_scans += 1
            # A single noisy frame must not reverse the yaw target. Persistent
            # blockage may choose another CURRENT observed inward route after
            # one normal route-planning interval, without discarding branches.
            if (self._entry_blocked_scans < 3 or self._time-self._entry_blocked_since
                    < self.continuous_config.route_replan_s):
                return self._wait('continuous_entry_route_temporarily_blocked')
            self._entry_goal_xy = None
            goal = None
            self._planning_metrics['entry_retargets'] += 1
        if goal is None:
            cells = np.argwhere(np.isfinite(distance) & targets)
            if not len(cells):
                self._entry_block_reason = 'no_observed_forward_route'
                return self._wait('continuous_startup_no_forward_route')
            points = np.asarray([snapshot.cell_to_world(c) for c in cells])
            delta = points-np.asarray((pose.x, pose.y))
            forward = delta[:, 0]*math.cos(self._initial_yaw)+delta[:, 1]*math.sin(self._initial_yaw)
            lateral = -delta[:, 0]*math.sin(self._initial_yaw)+delta[:, 1]*math.cos(self._initial_yaw)
            minimum = self.continuous_config.startup_forward_min_m
            remaining = max(0., self.config.entry_distance_m-self._entry_gate.progress_m)
            horizon = max(minimum, self.config.planner.waypoint_lookahead_m, remaining+.15)
            eligible = np.flatnonzero((forward >= minimum)
                & (forward <= horizon+snapshot.resolution_m))
            if not len(eligible):
                self._entry_block_reason = 'no_observed_forward_route'
                return self._wait('continuous_startup_no_forward_route')
            score = forward[eligible]-2.*np.abs(lateral[eligible])
            goal = tuple(map(int, cells[eligible[int(np.argmax(score))]]))
            self._entry_goal_xy = snapshot.cell_to_world(goal)
        result = self._route(pose, self._entry_goal_xy, snapshot, mask,
                             'continuous_entry_tracking', search=(distance, parents))
        if result is None:
            self._entry_block_reason = 'no_current_visible_entry_waypoint'
            return self._wait('continuous_entry_route_temporarily_blocked')
        self._entry_block_reason = None
        self._entry_blocked_since = None
        self._entry_blocked_scans = 0
        self._startup_complete = True
        return result

    def _wait(self, reason):
        return ExplorationDecision(ExplorationState.BOOTSTRAP, None, np.empty((0, 2)),
            len(self._pending()), self.grid.known_fraction, True, reason, 0.)

    def _preactivation_ledger_locked(self):
        return (self.continuous_config.preactivation_ledger_freeze_enabled
                and self._preactivation_ledger_frozen
                and not self._activation_session_started)

    def _freeze_initial_preactivation_ledger(self, pose, snapshot, mask, inflated):
        """Close the fixed initial-observation window exactly once.

        The map keeps receiving scans after this point so current geometry can
        be revalidated.  Only persistent branch discovery/lifecycle/selection
        is frozen.  First takeover releases the lock without resetting either
        map or startup state.
        """
        if (not self.continuous_config.preactivation_ledger_freeze_enabled
                or self._activation_session_started or self.control_active
                or self._preactivation_ledger_frozen
                or self._startup_valid_scans < self._startup_required_scans):
            return None
        seed = None
        # Entry commitment deliberately uses bounded local work.  No branch is
        # selectable until measured entry displacement releases that gate, so
        # preserve any existing obligations and close the window without a
        # premature full-map refresh.  The first active frame resumes ordinary
        # discovery while following the already revalidated entry intent.
        if not self._entry_active():
            if self._update_started_wall is not None:
                snapshot, mask, inflated = self._global_layers()
            self._refresh_ledger(pose, snapshot, mask, inflated=inflated)
            if (self._startup_complete and not self._explicit_return
                    and not self._auto_return):
                seed = self._choose_pending(pose, snapshot, mask)
        self._preactivation_selected_id = self._selected_id
        self._preactivation_ledger_signature = [dict(
            id=item['id'], kind=item['kind'], status=item['status'],
            target_xy=list(item['target_xy'])) for item in self._ledger]
        self._preactivation_ledger_frozen = True
        return seed

    def _add_branch(self, identifier, point, kind):
        self._ledger.append(dict(id=identifier, target_xy=tuple(map(float, point)),
            kind=kind, status='pending', first_seen_s=self._time,
            last_seen_s=self._time, visited_s=None, attempts=0,
            retry_after_s=0., last_failure=None))

    def _confirm_obsolete_frontier(self, item, obsolete):
        """Confirm vanished observation viewpoints, never actual route coverage."""
        if item['kind'] != 'observed_frontier':
            return False
        if not obsolete:
            item.pop('obsolete_observation', None)
            return False
        proof = item.setdefault('obsolete_observation', dict(since_s=self._time,
            scan_count=0, last_scan_s=None))
        if self._last_sensor_stamp != proof['last_scan_s']:
            proof['scan_count'] += 1
            proof['last_scan_s'] = self._last_sensor_stamp
        return (self._time-proof['since_s'] >= self.continuous_config.branch_blocked_confirm_s
            and proof['scan_count'] >= self.continuous_config.branch_blocked_min_scans)

    def _refresh_ledger(self, pose, snapshot, mask, *, inflated=None):
        if self._preactivation_ledger_locked():
            return
        # These timings describe this call. Entrance time is a child of the
        # matching/coverage phases, not an additional summable phase.
        self._planning_metrics.update(ledger_connectivity_s=0., ledger_frontiers_s=0.,
            ledger_matching_s=0., ledger_coverage_s=0., ledger_visits_s=0.,
            ledger_entrance_s=0., ledger_entrance_build_s=0., ledger_entrance_queries=0,
            ledger_entrance_proofs=0, ledger_entrance_astar_calls=0,
            ledger_entrance_component_cells=0)
        if self._course:
            if not self._ledger and self.base._course_routes is not None:
                self._add_branch('course_right', self.base._course_routes[1][-1], 'course_terminal')
                self._add_branch('course_left', self.base._course_routes[3][-1], 'course_terminal')
        elif self._time-self._last_refresh >= self.continuous_config.frontier_refresh_s:
            self._planning_metrics['ledger_refreshes'] += 1
            self._last_refresh = self._time
            addition_budget = self.continuous_config.ledger_max_new_tasks_per_refresh
            start = snapshot.world_to_cell((pose.x, pose.y))
            if start is not None and mask[start]:
                from .frontier import frontier_mask
                phase_started = time.perf_counter()
                # Ledger maintenance needs reachability and exact distances,
                # never predecessor reconstruction.  Avoid allocating/writing
                # a two-channel parent grid on the global hot path.
                distance = dijkstra_distances(mask, start, snapshot.resolution_m)
                reachable = np.isfinite(distance)
                self._planning_metrics['ledger_connectivity_s'] = time.perf_counter()-phase_started
                # Explicitly shared only within this refresh. No proof can
                # survive changed occupancy, a new pose or another scan.
                entrance_context = dict(snapshot=snapshot, mask=mask, start=start,
                    home=tuple(self._home), initial_yaw=self._initial_yaw,
                    pose=tuple(self.last_pose_xy_yaw), reachable=reachable,
                    distances=distance, departure_flags=None, results={})
                phase_started = time.perf_counter()
                current_frontier = frontier_mask(snapshot, reachable)
                if inflated is None:
                    inflated = inflate_occupied(snapshot, self.config.traversability)
                clusters = extract_frontier_clusters(snapshot, reachable, mask,
                    replace(self.config.frontier, min_cluster_cells=1),
                    precomputed_frontier_mask=current_frontier)
                # Frontier identifiers are deterministic row-major labels, not
                # route priorities.  With a small admission budget, consuming
                # that order directly can admit only entrance/rear boundaries
                # and defer the actually inward route.  Before the first real
                # departure, prefer observations in the current forward/side
                # field.  Existing ledger matching below is unchanged, and
                # later branch discovery keeps its original ordering.
                if self._initial_branch_selection_pending():
                    def initial_admission_key(cluster):
                        point = snapshot.cell_to_world(cluster.representative_cell)
                        bearing = abs(angle_error(
                            math.atan2(point[1]-pose.y, point[0]-pose.x), pose.yaw))
                        progress = ((point[0]-self._home[0])*math.cos(self._initial_yaw)
                                    +(point[1]-self._home[1])*math.sin(self._initial_yaw))
                        return (bearing > math.radians(75.), bearing, -progress,
                                float(distance[cluster.representative_cell]),
                                cluster.identifier)
                    clusters = sorted(clusters, key=initial_admission_key)
                self._planning_metrics['ledger_frontiers_s'] = time.perf_counter()-phase_started
                phase_started = time.perf_counter()
                matched_ids = set()
                for cluster in clusters:
                    point = snapshot.cell_to_world(cluster.representative_cell)
                    # Do not repeatedly nominate the entrance behind P0 as a
                    # cave branch; lateral branches near the entrance survive.
                    if self._leaves_home_backwards(point, snapshot, mask, context=entrance_context):
                        continue
                    matched = False
                    for item in self._ledger:
                        if item['kind'] != 'observed_frontier':
                            continue
                        radius = (self.continuous_config.branch_visit_radius_m
                                  if item['status'] == 'visited'
                                  else self.continuous_config.branch_merge_radius_m)
                        other = snapshot.world_to_cell(item['target_xy'])
                        if (math.dist(point, item['target_xy']) <= radius and other is not None
                                and traversable_line_of_sight(mask, other, cluster.representative_cell)):
                            item['last_seen_s'] = self._time
                            self._confirm_obsolete_frontier(item, False)
                            # Frontiers move as observations extend. An old
                            # pixel is not a physical branch endpoint which
                            # the robot must touch after it becomes a wall.
                            if (item['status'] != 'visited' and item['id'] not in matched_ids
                                    and not item.get('blocked_branch_obligation', False)):
                                item['target_xy'] = tuple(map(float, point))
                            matched_ids.add(item['id'])
                            if item['status'] == 'resolved_observation':
                                item['status'] = 'pending'
                                # This is new observation work, not a retry of
                                # the obsolete viewpoint's confirmed blockage.
                                for name in ('resolved_s', 'resolution_reason', 'resolution_evidence',
                                        'blocked_branch_obligation', 'blocked_confirmed_s',
                                        'blocked_approach_xy', 'blocked_heading_rad',
                                        'blocked_target_xy', 'successor_id'):
                                    item.pop(name, None)
                                item['target_xy'] = tuple(map(float, point))
                            matched = True
                            break
                    if not matched:
                        if addition_budget > 0:
                            self._add_branch('frontier_' + str(len(self._ledger)+1), point,
                                             'observed_frontier')
                            matched_ids.add(self._ledger[-1]['id'])
                            addition_budget -= 1
                            self._planning_metrics['ledger_new_tasks'] += 1
                        else:
                            # The live frontier remains in the occupancy map
                            # and is reconsidered next refresh.  No existing
                            # mission obligation is removed to make room.
                            self._planning_metrics['ledger_new_tasks_deferred'] += 1
                # Observation tasks and actual route traversal have different
                # completion evidence. Retire a vanished boundary only when
                # new observed geometry explains it. Never turn an unseen,
                # uncertain or disconnected cell into a visited branch.
                for item in self._ledger:
                    if (item['kind'] not in ('observed_frontier', 'observed_unvisited_route')
                            or item['status'] in ('visited', 'resolved_observation')
                            or item['id'] in matched_ids):
                        continue
                    cell = snapshot.world_to_cell(item['target_xy'])
                    if cell is None or not snapshot.observed[cell]:
                        self._confirm_obsolete_frontier(item, False)
                        continue
                    classification = snapshot.classification[cell]
                    if classification not in (FREE, OCCUPIED):
                        self._confirm_obsolete_frontier(item, False)
                        continue
                    row, column = cell
                    neighbors = [(r, c) for r, c in ((row-1, column), (row+1, column),
                        (row, column-1), (row, column+1))
                        if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]]
                    surrounded_by_observation = (len(neighbors) == 4
                        and all(snapshot.observed[n] for n in neighbors))
                    obsolete_observed_goal = (classification == OCCUPIED or inflated[cell]
                            or (item['kind'] == 'observed_frontier'
                                and np.isfinite(distance[cell]) and not current_frontier[cell]
                                and surrounded_by_observation))
                    observation_confirmed = self._confirm_obsolete_frontier(item, obsolete_observed_goal)
                    if obsolete_observed_goal:
                        traversal = (self._obsolete_goal_traversal_evidence(item, snapshot)
                            if item['kind'] == 'observed_unvisited_route'
                            and item.get('blocked_branch_obligation', False)
                            and (classification == OCCUPIED or inflated[cell]) else None)
                        if traversal is not None:
                            item['status'] = 'resolved_observation'
                            item['resolved_s'] = self._time
                            item['resolution_reason'] = 'obsolete_goal_beside_actual_branch_traversal'
                            item['resolution_evidence'] = traversal
                            if self._selected_id == item['id']:
                                self._record_branch_switch(item, None, 'obsolete_goal_actual_traversal')
                                self._release_completed_selection(
                                    item, 'selected_obsolete_goal_traversed')
                            continue
                        if item['kind'] == 'observed_unvisited_route':
                            # A route is a physical traversal obligation.  Its
                            # moving representative becoming occupied or
                            # inflated cannot prove that the passage was
                            # walked.  Keep the obligation until recorded
                            # trajectory covers it (or a later refresh retargets
                            # the same unwalked component).
                            item['target_observation_invalidated_s'] = self._time
                            continue
                        confirmed_observation_task = (item['kind'] == 'observed_frontier'
                            and (item.get('blocked_confirmed_s') is not None or observation_confirmed))
                        if not confirmed_observation_task and ((self._branch_commitment is not None
                                and item['id'] == self._selected_id)
                                or item.get('blocked_branch_obligation', False)):
                            # A vanished viewpoint does not finish the passage.
                            # The selected task first searches forward or earns
                            # an explicit, repeatedly observed blocked deferral.
                            item['target_observation_invalidated_s'] = self._time
                            continue
                        item['status'] = 'resolved_observation'
                        item['resolved_s'] = self._time
                        item['resolution_reason'] = (
                            'goal_replaced_by_observed_obstacle' if classification == OCCUPIED
                            or inflated[cell] else 'frontier_area_observed')
                        if self._selected_id == item['id']:
                            self._record_branch_switch(item, None, 'confirmed_frontier_observation_resolved')
                            self._release_completed_selection(
                                item, 'selected_frontier_observation_resolved')
                self._planning_metrics['ledger_matching_s'] = time.perf_counter()-phase_started
                if self.continuous_config.known_unvisited_routes_enabled:
                    phase_started = time.perf_counter()
                    added, deferred = self._remember_unvisited_routes(
                        snapshot, mask, distance, entrance_context=entrance_context,
                        addition_budget=addition_budget)
                    self._planning_metrics['ledger_new_tasks'] += added
                    self._planning_metrics['ledger_new_tasks_deferred'] += deferred
                    self._planning_metrics['ledger_coverage_s'] = time.perf_counter()-phase_started
        phase_started = time.perf_counter()
        start = snapshot.world_to_cell((pose.x, pose.y))
        for item in self._ledger:
            if item['status'] == 'visited':
                continue
            goal = snapshot.world_to_cell(item['target_xy'])
            tolerance = (self.base.course_config.goal_tolerance_m if self._course
                         else self.continuous_config.branch_visit_radius_m)
            # Course terminals are surveyed task positions; actual arrival is
            # sufficient even when the endpoint grid cell is occluded.
            actual_arrival = math.dist((pose.x, pose.y), item['target_xy']) <= tolerance
            if actual_arrival and (self._course or (start is not None and goal is not None
                    and traversable_line_of_sight(mask, start, goal))):
                item['status'] = 'visited'
                item['visited_s'] = self._time
                if self._selected_id == item['id']:
                    self._release_completed_selection(item, 'selected_task_arrived')
            elif item['status'] == 'deferred' and self._time >= item['retry_after_s']:
                item['status'] = 'pending'
        self._planning_metrics['ledger_visits_s'] = time.perf_counter()-phase_started

    def _remember_unvisited_routes(self, snapshot, mask, distances, *,
                                   entrance_context=None, addition_budget=None):
        """Remember fully observed side passages even with zero frontiers.

        A bounded multi-source walk grows the actual trajectory tube through
        traversable cells only. A nearby parallel passage across a wall is not
        marked travelled. Each remaining connected component contributes its
        farthest reachable target; walking one arm separates other arms on the
        next update. These are geometric route candidates, not semantic labels.
        """
        # Coverage is actual travel, not the legacy frontier/junction matching
        # radius. A .75 m trail tube can swallow an entire short side branch.
        radius = self.continuous_config.route_coverage_radius_m
        if addition_budget is None:
            addition_budget = self.continuous_config.ledger_max_new_tasks_per_refresh
        additions = deferred_additions = 0
        tube_cost = np.full(snapshot.shape, np.inf)
        queue = []
        for point in self._actual_trail:
            cell = snapshot.world_to_cell(point)
            if cell is not None and mask[cell] and tube_cost[cell] != 0.:
                tube_cost[cell] = 0.
                heapq.heappush(queue, (0., *cell))
        offsets = tuple((dy, dx, snapshot.resolution_m*(math.sqrt(2.) if dx and dy else 1.))
                        for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1),
                                       (0, 1), (1, -1), (1, 0), (1, 1)))
        height, width = mask.shape

        def neighbors(row, column):
            for dy, dx, step in offsets:
                ny, nx = row+dy, column+dx
                if not (0 <= ny < height and 0 <= nx < width and mask[ny, nx]):
                    continue
                if dx and dy and not (mask[row+dy, column] and mask[row, column+dx]):
                    continue
                yield ny, nx, step

        while queue:
            cost, row, column = heapq.heappop(queue)
            if cost != tube_cost[row, column]:
                continue
            for ny, nx, step in neighbors(row, column):
                candidate = cost+step
                if candidate <= radius and candidate < tube_cost[ny, nx]:
                    tube_cost[ny, nx] = candidate
                    heapq.heappush(queue, (candidate, ny, nx))
        # A target first recorded while occluded can become traversable only
        # after the robot passed it. The actual trajectory remains valid visit
        # evidence; observing a target from afar does not.
        for item in self._ledger:
            if (item['kind'] != 'observed_unvisited_route'
                    or item['status'] not in ('pending', 'deferred')):
                continue
            cell = snapshot.world_to_cell(item['target_xy'])
            if cell is not None and np.isfinite(tube_cost[cell]):
                item['status'] = 'visited'
                item['visited_s'] = self._time
                item['visit_evidence'] = 'recorded_actual_trajectory'
                if self._selected_id == item['id']:
                    self._release_completed_selection(
                        item, 'selected_route_covered_by_actual_trajectory')
        remaining = np.isfinite(distances) & ~np.isfinite(tube_cost)
        for seed in np.argwhere(remaining):
            row, column = map(int, seed)
            if not remaining[row, column]:
                continue
            remaining[row, column] = False
            component = deque([(row, column)])
            component_cells = set()
            best = (row, column)
            count = 0
            while component:
                row, column = component.popleft()
                component_cells.add((row, column))
                count += 1
                if distances[row, column] > distances[best]:
                    best = (row, column)
                for ny, nx, _ in neighbors(row, column):
                    if remaining[ny, nx]:
                        remaining[ny, nx] = False
                        component.append((ny, nx))
            # Ignore isolated discretization slivers smaller than a footprint.
            if count*snapshot.resolution_m**2 < .04:
                continue
            point = snapshot.cell_to_world(best)
            if self._leaves_home_backwards(point, snapshot, mask, context=entrance_context):
                continue
            already_known = False
            # A physical route representative can later land on a newly
            # measured wall or inside inflation.  Preserve that same duty by
            # moving it to the farthest point of the adjacent unwalked
            # component, rather than resolving it or creating an unrelated
            # second task.  The free observed ray (with only the obsolete end
            # cell exempt) prevents a nearby parallel passage across a wall
            # from stealing the obligation.
            for item in self._ledger:
                if (item['kind'] != 'observed_unvisited_route'
                        or item['status'] not in ('pending', 'deferred')
                        or 'target_observation_invalidated_s' not in item):
                    continue
                old_cell = snapshot.world_to_cell(item['target_xy'])
                if old_cell is None or not snapshot.observed[old_cell]:
                    continue
                # Without a persistent same-passage anchor, an occupied old
                # endpoint is topologically ambiguous: the nearest unwalked
                # component can be a parallel corridor on the other side of a
                # one-cell wall.  Never exempt that wall cell and transfer the
                # physical duty through it.  A FREE endpoint excluded only by
                # footprint inflation may still move within the connected
                # observed-free component below.
                if snapshot.classification[old_cell] != FREE:
                    continue
                nearest = min(component_cells,
                    key=lambda cell: ((cell[0]-old_cell[0])**2
                                      +(cell[1]-old_cell[1])**2))
                separation = snapshot.resolution_m*math.hypot(
                    nearest[0]-old_cell[0], nearest[1]-old_cell[1])
                if separation > self.continuous_config.branch_merge_radius_m:
                    continue
                ray = supercover_line_cells(nearest, old_cell)
                if any(not snapshot.observed[cell]
                       or (cell != old_cell
                           and snapshot.classification[cell] != FREE)
                       for cell in ray):
                    continue
                item['target_xy'] = tuple(map(float, point))
                item['last_seen_s'] = self._time
                item['retargeted_from_obsolete_goal_s'] = self._time
                item.pop('target_observation_invalidated_s', None)
                if self._selected_id == item['id']:
                    self._invalidate_route('physical_route_obligation_retargeted')
                    if self._branch_commitment is not None:
                        self._branch_commitment['target_xy'] = list(point)
                already_known = True
                break
            for item in self._ledger:
                if (item['kind'] != 'observed_unvisited_route'
                        or item['status'] not in ('pending', 'deferred')):
                    continue
                cell = snapshot.world_to_cell(item['target_xy'])
                # Merge nearby changing representatives in one unwalked
                # component. Do not merge distant arms merely because a wide
                # junction or narrow wall-side strip still connects them.
                if (cell in component_cells and math.dist(point, item['target_xy'])
                        <= self.continuous_config.branch_merge_radius_m):
                    item['last_seen_s'] = self._time
                    already_known = True
                    break
            if not already_known:
                if additions < addition_budget:
                    self._add_branch('route_' + str(len(self._ledger)+1), point,
                                     'observed_unvisited_route')
                    additions += 1
                else:
                    # This connected untravelled component is still present in
                    # ``remaining`` and will be reconsidered on the next global
                    # refresh.  Existing obligations are never evicted.
                    deferred_additions += 1
        return additions, deferred_additions

    def _leaves_home_backwards(self, point, snapshot, mask, *, context=None):
        """Share one current shortest-route summary across the whole ledger.

        Only an unambiguous rear departure is excluded. Equal shortest routes
        that enter the cave or avoid home retain the task. There is no search
        per frontier and no cached classification surviving a changed map.
        """
        started = time.perf_counter()
        if context is not None:
            self._planning_metrics['ledger_entrance_queries'] += 1
        try:
            progress = ((point[0]-self._home[0])*math.cos(self._initial_yaw)
                        +(point[1]-self._home[1])*math.sin(self._initial_yaw))
            if progress >= -.5:
                return False
            start = snapshot.world_to_cell(self.last_pose_xy_yaw[:2])
            goal = snapshot.world_to_cell(point)
            if start is None or goal is None or not mask[start] or not mask[goal]:
                return False
            scoped = (context is not None and context['snapshot'] is snapshot
                      and context['mask'] is mask and context['start'] == start
                      and context['home'] == tuple(self._home)
                      and context['initial_yaw'] == self._initial_yaw
                      and context['pose'] == tuple(self.last_pose_xy_yaw))
            if scoped and goal in context['results']:
                return context['results'][goal]
            flags = context.get('departure_flags') if scoped else None
            if flags is None:
                build_started = time.perf_counter()
                distances = context.get('distances') if scoped else None
                if distances is None:
                    distances, _ = dijkstra_grid(mask, start, snapshot.resolution_m)
                flags = shortest_path_departure_flags(snapshot, mask, distances,
                    start, self._home, self._initial_yaw)
                if scoped:
                    context['departure_flags'] = flags
                if context is not None:
                    self._planning_metrics['ledger_entrance_build_s'] += time.perf_counter()-build_started
                    self._planning_metrics['ledger_entrance_component_cells'] = int(np.count_nonzero(flags))
            result = int(flags[goal]) == REAR_DEPARTURE
            if scoped:
                context['results'][goal] = result
                self._planning_metrics['ledger_entrance_proofs'] += 1
            return result
        finally:
            if context is not None:
                self._planning_metrics['ledger_entrance_s'] += time.perf_counter()-started

    def _pending(self):
        return [item for item in self._ledger if item['status'] == 'pending']

    def _unresolved(self):
        return [item for item in self._ledger if item['status'] not in
                ('visited', 'resolved_observation')]

    def _route_search(self, pose, snapshot, mask):
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not mask[start]:
            return None
        multiplier = path_clearance_cost_multiplier(mask, snapshot.resolution_m,
            self.config.planner.path_clearance_target_m,
            self.config.planner.path_clearance_weight)
        started = time.perf_counter()
        result = dijkstra_grid(mask, start, snapshot.resolution_m,
                               cost_multiplier=multiplier)
        self._planning_metrics['global_searches'] += 1
        self._global_plan_stamp_s = self._last_sensor_stamp
        self._planning_metrics['global_route_search_s'] = time.perf_counter()-started
        return result

    def _invalidate_route(self, reason):
        if self._route_cache is not None:
            self._planning_metrics['route_invalidations'] += 1
            self._planning_metrics['last_invalidation'] = reason
        self._route_cache = None

    def _reuse_route(self, pose, point, snapshot, mask, reason):
        cache = self._route_cache
        if cache is None:
            return None
        if cache['goal'] != tuple(point) or cache['reason'] != reason:
            self._invalidate_route('goal_changed')
            return None
        # Reuse the selected route while CURRENT local geometry is valid.
        # The .5 s retry cadence is for failed searches, not route expiration.
        # Refresh by 10 s, before the existing 15 s global-route source limit.
        if self._time-cache['time'] >= 10.:
            self._invalidate_route('global_route_refresh')
            return None
        # Bounded route progress search. Large displacement invalidates this
        # cache before use; ordinary progress cannot skip across a remote loop.
        path, cursor = cache['path'], cache['cursor']
        limit = max(8, int(self.continuous_config.local_validation_size_m/snapshot.resolution_m)*2)
        nearby = path[cursor:cursor+limit]
        if not len(nearby):
            self._invalidate_route('route_exhausted')
            return None
        cursor += int(np.argmin(np.sum((nearby-np.asarray((pose.x, pose.y)))**2, axis=1)))
        cache['cursor'] = cursor
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not mask[start]:
            self._invalidate_route('current_pose_blocked')
            return None
        # A route may finish inside the branch's existing arrival region.
        # Its original observation/coverage target still owns the task. Once
        # both are inside this scan's local window, that connection must remain
        # traversable; a cached stance cannot silently finish a blocked branch.
        if cache.get('arrival_region') is not None:
            original = snapshot.world_to_cell(cache['goal'])
            endpoint = snapshot.world_to_cell(cache['endpoint'])
            if original is not None and endpoint is not None and not (
                    mask[original] and mask[endpoint]
                    and traversable_line_of_sight(mask, endpoint, original)):
                self._invalidate_route('arrival_region_connection_changed')
                return None
        cells = [start]
        border = self._local_layer_border if snapshot is self._local_layer_snapshot else 0
        for point_on_path in path[cursor:cursor+limit]:
            cell = snapshot.world_to_cell(point_on_path)
            if cell is None:
                break
            if border and (cell[0] < border or cell[1] < border
                    or cell[0] >= mask.shape[0]-border or cell[1] >= mask.shape[1]-border):
                break
            if not mask[cell] or not traversable_line_of_sight(mask, cells[-1], cell):
                # A crop's halo is not an obstacle. Stop at the inner horizon;
                # never issue a segment whose footprint depends on outside data.
                self._invalidate_route('current_local_obstacle')
                self._route_block_evidence = self._blocked_cell_evidence(
                    snapshot, mask, cell, 'cached_route_not_traversable')
                return None
            if cell != cells[-1]:
                cells.append(cell)
        waypoint = traversable_lookahead_waypoint(snapshot, mask, cells,
            self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
            minimum_distance_m=.05)
        if waypoint is None:
            self._invalidate_route('local_route_exhausted')
            return None
        self._planning_metrics['route_cache_hits'] += 1
        self._planning_metrics['local_validations'] += 1
        self._route_revalidated = True
        self._revalidation_stamp_s = self._last_sensor_stamp
        return self._motion(pose, reason, waypoint, path[cursor:])

    def _route(self, pose, point, snapshot, mask, reason, *, search=None,
               arrival_radius_m=None):
        start, goal = snapshot.world_to_cell((pose.x, pose.y)), snapshot.world_to_cell(point)
        if start is None or goal is None or not mask[start] or not mask[goal]:
            return None
        if search is None:
            search = self._route_search(pose, snapshot, mask)
        distances, parents = search
        arrival_region = None
        endpoint = tuple(point)
        physical_radius = (self.config.traversability.robot_radius_m
                           + self.config.traversability.safety_margin_m)
        configured_slack = self.continuous_config.arrival_stop_slack_m
        stop_slack = max(.05, configured_slack)
        # Optional endpoint optimization has a bounded geometry domain. For
        # other valid robot/arrival configurations retain the exact old route.
        if (self.continuous_config.arrival_region_enabled
                and configured_slack > 0. and arrival_radius_m is not None
                and stop_slack < arrival_radius_m <= 1.
                and 0. < physical_radius <= .5):
            # Use the same arrival semantics as _refresh_ledger, leaving the
            # controller's goal tolerance (at least 5 cm for local lookahead)
            # inside that region. This
            # changes only the endpoint of this already required search.
            # Home/course/escape targets retain their exact original contract.
            selected, arrival_region = choose_arrival_region(snapshot, mask,
                distances, point, arrival_radius_m=arrival_radius_m,
                stop_slack_m=stop_slack, physical_radius_m=physical_radius)
            if selected is None:
                return None
            if selected != goal:
                goal = selected
                endpoint = tuple(snapshot.cell_to_world(goal))
            else:
                arrival_region = None
        cells = reconstruct_path(parents, start, goal)
        if not len(cells):
            return None
        waypoint = traversable_lookahead_waypoint(snapshot, mask, cells,
            self.config.planner.waypoint_lookahead_m, robot_xy=(pose.x, pose.y),
            minimum_distance_m=.05)
        if waypoint is None:
            if (math.dist((pose.x, pose.y), endpoint) < .05
                    or not traversable_line_of_sight(mask, start, goal)):
                return None
            waypoint = endpoint
        if self._course and not self.base.point_allowed(*waypoint):
            return None
        path = path_to_world(snapshot, cells)
        self._route_cache = dict(goal=tuple(point), reason=reason, path=path,
            cursor=0, time=self._time, source_stamp=self._last_sensor_stamp,
            endpoint=endpoint, arrival_region=arrival_region)
        self._failed_route_key = None
        self._failed_route_wait_reason = None
        self._planning_metrics['route_cache_misses'] += 1
        return self._motion(pose, reason, waypoint, path)

    def _blocked_cell_evidence(self, snapshot, mask, cell, reason):
        evidence = dict(reason=reason, scan_stamp_s=self._last_sensor_stamp,
                        selected_branch_id=self._selected_id)
        if cell is None:
            return dict(evidence, cell_xy=None, classification=None, outside_map=True)
        row, column = cell
        radius = (self.config.traversability.robot_radius_m
                  + self.config.traversability.safety_margin_m
                  + snapshot.resolution_m/math.sqrt(2.))
        n = int(math.ceil(radius/snapshot.resolution_m))
        y0, y1 = max(0, row-n), min(snapshot.shape[0], row+n+1)
        x0, x1 = max(0, column-n), min(snapshot.shape[1], column+n+1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        nearby = ((yy-row)**2+(xx-column)**2)*snapshot.resolution_m**2 <= radius**2+1.e-12
        inflated = bool(np.any(nearby & (snapshot.classification[y0:y1, x0:x1] == OCCUPIED)))
        return dict(evidence, cell_xy=list(snapshot.cell_to_world(cell)),
            classification=int(snapshot.classification[cell]), observed=bool(snapshot.observed[cell]),
            traversable=bool(mask[cell]), in_obstacle_inflation=inflated, outside_map=False)

    def _record_branch_switch(self, old, new, reason):
        self._branch_switch_sequence += 1
        self._branch_switch = dict(sequence=self._branch_switch_sequence,
            monotonic_s=self._time, scan_stamp_s=self._last_sensor_stamp,
            old_id=None if old is None else old['id'],
            old_target_xy=None if old is None else list(old['target_xy']),
            new_id=None if new is None else new['id'],
            new_target_xy=None if new is None else list(new['target_xy']),
            switch_reason=reason, blocked_evidence=self._route_block_evidence)

    def _save_blocked_branch_approach(self, item):
        commitment = self._branch_commitment
        if commitment is not None and 'blocked_approach_xy' not in item:
            item['blocked_approach_xy'] = list(commitment['approach_xy'])
            item['blocked_heading_rad'] = commitment['heading_rad']
            item['blocked_target_xy'] = list(item['target_xy'])

    def _successor_would_cycle(self, item, successor):
        records = {record['id']: record for record in self._ledger}
        seen, cursor = {item['id']}, successor['id']
        while cursor is not None:
            if cursor in seen:
                return True
            seen.add(cursor)
            cursor = records.get(cursor, {}).get('successor_id')
        return False

    def _obsolete_goal_traversal_evidence(self, item, snapshot):
        """Resolve a wall-side viewpoint, never an unwalked passage or a visit.

        The task's frozen approach/depth is paid by recorded ACTUAL centres.
        Nearby poses in another passage cannot pay it: the complete connecting
        supercover ray must be observed free (only its final wall cell is exempt).
        No map cell, footprint, command or collision check is changed here.
        """
        origin, target = item.get('blocked_approach_xy'), item.get('blocked_target_xy')
        heading = item.get('blocked_heading_rad')
        if origin is None or target is None or heading is None:
            return None
        goal = snapshot.world_to_cell(target)
        if goal is None or not snapshot.observed[goal]:
            return None
        cfg = self.config.traversability
        reach = (cfg.robot_radius_m+cfg.safety_margin_m
                 + self.continuous_config.route_coverage_radius_m
                 + snapshot.resolution_m/math.sqrt(2.))
        terminal_allowance = cfg.robot_radius_m+snapshot.resolution_m
        dx, dy = math.cos(heading), math.sin(heading)
        goal_depth = (target[0]-origin[0])*dx+(target[1]-origin[1])*dy
        for actual in reversed(self._actual_trail):
            if math.dist(actual, target) > reach:
                continue
            depth = (actual[0]-origin[0])*dx+(actual[1]-origin[1])*dy
            if depth < goal_depth-terminal_allowance:
                continue
            start = snapshot.world_to_cell(actual)
            if start is None or snapshot.classification[start] != FREE or not snapshot.observed[start]:
                continue
            ray = supercover_line_cells(start, goal)
            if any(not snapshot.observed[cell]
                   or (cell != goal and snapshot.classification[cell] != FREE) for cell in ray):
                continue
            return dict(actual_xy=list(actual), target_xy=list(target), approach_xy=list(origin),
                heading_rad=heading, goal_depth_m=goal_depth, actual_depth_m=depth,
                terminal_allowance_m=terminal_allowance, observed_free_connection=True)
        return None

    def _accept_branch_route(self, item, pose, decision, reason='selected_executable_task'):
        same_commitment = (self._branch_commitment is not None
            and self._branch_commitment.get('id') == item['id'])
        forward_successor = (self._branch_commitment is not None
            and reason == 'observed_forward_successor')
        old = next((record for record in self._ledger if record['id'] == self._selected_id), None)
        if (old is None and self._branch_switch is not None
                and self._branch_switch['switch_reason'] == 'confirmed_blockage_deferred'
                and self._branch_switch['monotonic_s'] == self._time):
            old = next((record for record in self._ledger
                        if record['id'] == self._branch_switch['old_id']), None)
            reason = 'confirmed_blockage_switch_to_remaining_task'
        if self._selected_id != item['id']:
            self._record_branch_switch(old, item, reason)
        self._selected_id = item['id']
        self._first_branch_committed = True
        self._failed_route_wait_reason = None
        self._candidate_workset_offset = 0
        if not self._course:
            if not item.get('blocked_branch_obligation', False):
                # A transient interruption that recovered is not the evidence
                # anchor for a later, farther frontier interruption.
                for name in ('blocked_approach_xy', 'blocked_heading_rad', 'blocked_target_xy',
                        'blocked_confirmed_s'):
                    item.pop(name, None)
            waypoint = decision.waypoint_xy
            heading = math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x)
            if same_commitment or forward_successor:
                # A frontier can move deeper on every replan.  Its physical
                # branch entrance cannot: moving this anchor with the robot
                # can make a post-turn pose look as if it already exited.
                self._branch_commitment['id'] = item['id']
                self._branch_commitment['target_xy'] = list(item['target_xy'])
                if ('approach_trail_index' not in self._branch_commitment
                        and self._actual_trail):
                    approach = self._branch_commitment.get('approach_xy')
                    self._branch_commitment['approach_trail_index'] = (
                        max(0, len(self._actual_trail)-1) if not approach else
                        min(range(len(self._actual_trail)), key=lambda index:
                            (math.dist(self._actual_trail[index], approach),
                             -index)))
                self._branch_commitment.update(
                    blocked_since_s=None, blocked_scans=0,
                    last_blocked_scan_s=None)
            else:
                self._branch_commitment = dict(
                    id=item['id'], target_xy=list(item['target_xy']),
                    approach_xy=[pose.x, pose.y],
                    approach_trail_index=max(0, len(self._actual_trail)-1),
                    heading_rad=heading, blocked_since_s=None,
                    blocked_scans=0, last_blocked_scan_s=None)
        return decision

    def _initial_branch_selection_pending(self):
        """True only before the mission has committed to its first cave route."""
        return (not self._course and not self._explicit_return and not self._auto_return
                and self._home is not None and self._initial_yaw is not None
                and not self._ever_departed and not self._first_branch_committed
                and self._selected_id is None
                and self._branch_commitment is None
                and not any(item['status'] == 'visited' for item in self._ledger))

    def _initial_rear_fallback_blocked(self, item, decision, pose):
        """Reject an entrance-behind near-180-degree first route.

        The route's first executable waypoint owns the turn test, so a curved
        passage whose endpoint happens to lie behind the entrance is still
        allowed when it initially proceeds forward.  Side turns remain valid.
        """
        if (not self._initial_branch_selection_pending()
                or decision is None or decision.waypoint_xy is None
                or self._home is None or self._initial_yaw is None):
            return False
        target = item.get('target_xy')
        if target is None:
            return False
        target_progress = ((target[0]-self._home[0])*math.cos(self._initial_yaw)
                           +(target[1]-self._home[1])*math.sin(self._initial_yaw))
        dx = decision.waypoint_xy[0]-pose.x
        dy = decision.waypoint_xy[1]-pose.y
        first_bearing = abs(angle_error(math.atan2(dy, dx), pose.yaw))
        return (target_progress < -EntryGate.BACKWARD_MARGIN_M
                and first_bearing >= math.radians(135.))

    def _commitment_forward(self, point, pose):
        commitment = self._branch_commitment
        if commitment is None or point is None:
            return False
        yaw = commitment['heading_rad']
        dx, dy = point[0]-pose.x, point[1]-pose.y
        forward = dx*math.cos(yaw)+dy*math.sin(yaw)
        lateral = -dx*math.sin(yaw)+dy*math.cos(yaw)
        return forward >= .05 and abs(lateral) <= forward*math.tan(math.radians(75.))

    def _observe_branch_blockage(self, item):
        """Record evidence even when the occupied start prevents route search."""
        if self._preactivation_ledger_locked():
            return
        commitment = self._branch_commitment
        self._save_blocked_branch_approach(item)
        if commitment['blocked_since_s'] is None:
            commitment['blocked_since_s'] = self._time
            self._record_branch_switch(item, item, 'selected_route_blocked_reobserving')
        if (self._last_sensor_stamp is not None and
                (commitment['last_blocked_scan_s'] is None or
                 self._last_sensor_stamp > commitment['last_blocked_scan_s'])):
            commitment['blocked_scans'] += 1
            commitment['last_blocked_scan_s'] = self._last_sensor_stamp
        commitment['blocked_evidence'] = self._route_block_evidence

    def _defer_confirmed_branch(self, item):
        if self._preactivation_ledger_locked():
            return False
        commitment = self._branch_commitment
        confirmed = (self._time-commitment['blocked_since_s']
                     >= self.continuous_config.branch_blocked_confirm_s
                     and commitment['blocked_scans'] >= self.continuous_config.branch_blocked_min_scans)
        if not confirmed:
            return False
        item['status'] = 'deferred'
        item['attempts'] += 1
        item['retry_after_s'] = self._time+self.continuous_config.branch_retry_s
        item['last_failure'] = 'selected_route_persistently_blocked'
        item['blocked_branch_obligation'] = True
        item['blocked_confirmed_s'] = self._time
        item['blocked_evidence'] = self._route_block_evidence
        self._record_branch_switch(item, None, 'confirmed_blockage_deferred')
        self._selected_id = None
        self._branch_commitment = None
        self._invalidate_route('confirmed_branch_blockage')
        return True

    def _hold_or_defer_branch(self, item, pose, snapshot, mask):
        self._observe_branch_blockage(item)
        # A blocked distant goal may still have useful observed space before it.
        # Reuse the existing footprint-checked forward recovery, freezing the
        # original approach heading rather than following a later yaw oscillation.
        self._phase_origin = (pose.x, pose.y, self._branch_commitment['heading_rad'])
        forward = self._select_forward_recovery(pose, snapshot, mask)
        if forward is not None:
            return forward
        self._phase = None
        if not self._defer_confirmed_branch(item):
            return self._wait('continuous_branch_blocked_reobserving')
        return None

    def _observe_blocked_recovery_start(self, pose, snapshot, mask):
        # A blocked start used to bypass _choose_pending forever: its selected
        # task stayed at blocked_scans=1. Keep the unfinished task, but release
        # the commitment after repeated current observations. This grants no
        # permission to drive out of an occupied footprint.
        if (self._phase != 'waiting' or self._course or self._explicit_return
                or self._entry_active() or self._branch_commitment is None):
            return
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is not None and mask[start]:
            return
        item = next((item for item in self._ledger
                     if item['id'] == self._selected_id and item['status'] == 'pending'
                     and item['id'] == self._branch_commitment['id']), None)
        if item is None:
            return
        self._route_block_evidence = self._blocked_cell_evidence(
            snapshot, mask, start, 'recovery_start_not_traversable')
        self._observe_branch_blockage(item)
        self._defer_confirmed_branch(item)

    def _choose_pending(self, pose, snapshot, mask, *, avoid_failed=False,
                        forward_only=False):
        if self._entry_active():
            return self._entry_decision(pose, snapshot, mask)
        all_candidates = sorted(self._pending(), key=lambda item:
            (item['id'] != self._selected_id, math.dist((pose.x, pose.y), item['target_xy'])))
        self._planning_metrics['ledger_candidate_total'] = len(all_candidates)
        if self._preactivation_ledger_locked():
            # Revalidate only the task selected when the fixed observation
            # window closed.  A later preview frame may report a temporary
            # stop, but cannot silently switch or retire the initial duty.
            selected = next((item for item in all_candidates
                             if item['id'] == self._selected_id), None)
            self._candidate_workset_ids = (() if selected is None else
                                           (selected['id'],))
            self._planning_metrics['ledger_candidate_workset'] = len(
                self._candidate_workset_ids)
            if selected is None:
                return None
            cached = self._reuse_route(pose, selected['target_xy'], snapshot, mask,
                                       'continuous_revisit_pending_branch')
            if cached is not None:
                return cached
            if self._update_started_wall is not None:
                snapshot, mask, _ = self._global_layers()
            decision = self._route(pose, selected['target_xy'], snapshot, mask,
                'continuous_revisit_pending_branch',
                arrival_radius_m=(None if self._course else
                                  self.continuous_config.branch_visit_radius_m))
            return (decision if decision is not None else
                    self._wait('continuous_preactivation_selected_route_unavailable'))
        if not all_candidates:
            self._candidate_workset_ids = ()
            self._planning_metrics['ledger_candidate_workset'] = 0
            self._failed_route_wait_reason = None
            self._invalidate_route('no_pending_branches')
            return None

        # A live commitment keeps ownership.  Otherwise endpoint distance is
        # the wrong metric at a T junction: an old task near the entrance may
        # be closer in Euclidean metres while its executable route passes the
        # still-unvisited side arm.  Rank every pending obligation with the
        # same global distance field used to construct the route, before the
        # bounded workset is sliced.  This also prevents a small workset from
        # paging the shorter side route out merely because its endpoint is
        # farther away in a straight line.
        selected_all = next((item for item in all_candidates
                             if item['id'] == self._selected_id), None)
        committed = (not self._course and not self._explicit_return
                     and selected_all is not None
                     and self._branch_commitment is not None
                     and self._branch_commitment['id'] == selected_all['id'])
        search = None
        if not committed:
            if self._update_started_wall is not None:
                snapshot, mask, _ = self._global_layers()
            search = self._route_search(pose, snapshot, mask)
            if (isinstance(search, (tuple, list)) and len(search) >= 1
                    and isinstance(search[0], np.ndarray)):
                route_distance = search[0]

                def candidate_key(item):
                    goal = snapshot.world_to_cell(item['target_xy'])
                    cost = (math.inf if goal is None or not mask[goal]
                            else float(route_distance[goal]))
                    return (cost, math.dist((pose.x, pose.y), item['target_xy']),
                            item['first_seen_s'], item['id'])

                all_candidates.sort(key=candidate_key)
        limit = self.continuous_config.ledger_candidate_workset_size
        if committed:
            selected = selected_all
            # Commitment ownership is never paged out.  Fill the remaining
            # bounded workset with the existing deterministic alternatives.
            candidates = [selected] + [item for item in all_candidates
                                       if item is not selected][:max(0, limit-1)]
        elif len(all_candidates) <= limit:
            candidates = all_candidates
            self._candidate_workset_offset = 0
        else:
            offset = self._candidate_workset_offset % len(all_candidates)
            candidates = (all_candidates[offset:offset+limit]
                + all_candidates[:max(0, offset+limit-len(all_candidates))])
        self._candidate_workset_ids = tuple(item['id'] for item in candidates)
        self._planning_metrics['ledger_candidate_workset'] = len(candidates)
        selected = next((item for item in candidates
                         if item['id'] == self._selected_id), None)
        if selected is not None:
            cached = self._reuse_route(pose, selected['target_xy'], snapshot, mask,
                                      'continuous_revisit_pending_branch')
            if cached is not None and (not avoid_failed or not self._recovery_action_failed(pose, cached)):
                return self._accept_branch_route(selected, pose, cached)
        committed = (committed and selected is not None)
        key = tuple((item['id'], tuple(item['target_xy'])) for item in candidates)
        if (not committed and key == self._failed_route_key and self._time-self._failed_route_time
                < self.continuous_config.route_replan_s):
            self._planning_metrics['failed_search_waits'] += 1
            return (self._wait(self._failed_route_wait_reason)
                    if self._failed_route_wait_reason is not None else None)
        if search is None:
            if self._update_started_wall is not None:
                snapshot, mask, _ = self._global_layers()
            search = self._route_search(pose, snapshot, mask)

        def route(item):
            if search is None:
                return None
            goal = snapshot.world_to_cell(item['target_xy'])
            if goal is None or not mask[goal]:
                return None
            result = self._route(pose, item['target_xy'], snapshot, mask,
                'continuous_revisit_pending_branch', search=search,
                arrival_radius_m=(None if self._course else
                                  self.continuous_config.branch_visit_radius_m))
            if result is not None and avoid_failed and self._recovery_action_failed(pose, result):
                return None
            return result

        if committed:
            decision = route(selected)
            if decision is not None:
                return self._accept_branch_route(selected, pose, decision)
            if (self._route_block_evidence is None
                    or self._route_block_evidence.get('scan_stamp_s') != self._last_sensor_stamp):
                goal = snapshot.world_to_cell(selected['target_xy'])
                self._route_block_evidence = self._blocked_cell_evidence(snapshot, mask, goal,
                    'selected_goal_not_traversable' if goal is None or not mask[goal]
                    else 'selected_goal_no_executable_route')
            # Distant endpoint coordinates alone do not identify a passage.
            # Require both the new endpoint and its actual first route segment
            # to continue on the frozen approach side; never select a rearward
            # fallback while a selected branch is only temporarily blocked.
            for item in candidates:
                if (item is selected or self._successor_would_cycle(selected, item)
                        or not self._commitment_forward(item['target_xy'], pose)):
                    continue
                decision = route(item)
                if decision is not None and self._commitment_forward(decision.waypoint_xy, pose):
                    self._save_blocked_branch_approach(selected)
                    selected['blocked_branch_obligation'] = True
                    selected['successor_id'] = item['id']
                    return self._accept_branch_route(item, pose, decision, 'observed_forward_successor')
            held = self._hold_or_defer_branch(selected, pose, snapshot, mask)
            if held is not None:
                return held
            candidates = [item for item in candidates if item['status'] == 'pending']

        fallback = None
        rear_fallback_rejected = []
        initial_rear_rejected = False
        for item in candidates:
            decision = route(item)
            if decision is None:
                continue
            dx, dy = decision.waypoint_xy[0]-pose.x, decision.waypoint_xy[1]-pose.y
            bearing = abs(angle_error(math.atan2(dy, dx), pose.yaw))
            if item['id'] == self._selected_id or bearing <= math.radians(75.):
                return self._accept_branch_route(item, pose, decision)
            if forward_only and bearing >= math.radians(120.):
                rear_fallback_rejected.append(dict(
                    id=item['id'], bearing_deg=math.degrees(bearing)))
                continue
            if fallback is None:
                if self._initial_rear_fallback_blocked(item, decision, pose):
                    initial_rear_rejected = True
                    self._tracking_diagnostics.update(
                        initial_rear_fallback_rejected=True,
                        initial_rear_fallback_id=item['id'],
                        initial_rear_fallback_bearing_deg=math.degrees(bearing))
                else:
                    fallback = (item, decision, self._route_cache)
        if fallback is not None:
            item, decision, self._route_cache = fallback
            return self._accept_branch_route(item, pose, decision)
        if rear_fallback_rejected:
            # While the current physical branch is not yet proved complete, a
            # task reached only through a near-reversal is not a continuation.
            # Selecting it here recreates the generic alignment that looked
            # like an early U-turn in the field.  Keep those tasks pending and
            # let recovery plus current front-wall evidence decide whether this
            # corridor really ended.
            self._tracking_diagnostics.update(
                physical_branch_rear_tasks_deferred=rear_fallback_rejected,
                physical_branch_forward_continuation_limit_deg=120.)
            self._invalidate_route('physical_branch_rear_task_deferred')
        if selected is None and len(all_candidates) > len(candidates):
            # No route in this page. Advance deterministically so a cluster of
            # currently blocked nearby goals cannot starve retained distant
            # obligations forever.
            self._candidate_workset_offset = (
                self._candidate_workset_offset+len(candidates)) % len(all_candidates)
        if initial_rear_rejected:
            # Own the zero-command result. Returning None would hand control to
            # the wrapped single-frontier planner, which can choose the same
            # rear route and recreate the 180-degree entrance reversal.
            self._invalidate_route('initial_rear_fallback_rejected')
            self._failed_route_key, self._failed_route_time = key, self._time
            self._failed_route_wait_reason = 'continuous_initial_forward_route_pending'
            return self._wait(self._failed_route_wait_reason)
        self._failed_route_key, self._failed_route_time = key, self._time
        self._failed_route_wait_reason = None
        return None

    def _physical_branch_forward_only(self):
        """Whether new work must continue the not-yet-completed branch."""
        return (not self._course
            and not self.continuous_config.single_branch_return_enabled
            and self.continuous_config.required_physical_branch_exits > 0
            and len(self._completed_branch_exits)
                < self.continuous_config.required_physical_branch_exits
            and self._activation_session_started and self._startup_complete
            and self._first_branch_committed and self._ever_departed
            and not self._explicit_return and not self._auto_return
            and not self._failsafe_return_latched
            and self._branch_exit_terminal_proof is None
            and not self._branch_exit_turn_latched
            and self._branch_exit_return is None)

    def _reverse_retrace_goal_tolerance(self, goal_kind):
        return (self.config.branch_junction_tolerance_m
                if goal_kind == 'junction' else self.config.return_home_tolerance_m)

    @staticmethod
    def _reverse_target_geometry(pose, target):
        dx, dy = target[0]-pose.x, target[1]-pose.y
        c, s = math.cos(pose.yaw), math.sin(pose.yaw)
        body_x, body_y = c*dx+s*dy, -s*dx+c*dy
        reverse_error = math.atan2(-body_y, -body_x)
        return body_x, reverse_error, math.hypot(body_x, body_y)

    def _start_reverse_retrace(self, pose, *, trigger_source='base_dead_end'):
        """Freeze the travelled centreline before replacing a dead-end turn.

        The wrapped mission has already selected either its saved junction or
        home.  Its goal is matched to the latest pre-return occurrence in the
        measured trail; later poses recorded while reversing cannot move this
        frozen path or its cursor.
        """
        goal = getattr(self.base, '_return_goal_xy', None)
        goal_kind = getattr(self.base, '_return_goal_kind', None)
        if (goal_kind not in ('junction', 'home') or goal is None
                or len(goal) != 2 or not all(math.isfinite(float(v)) for v in goal)):
            return self._wait('continuous_reverse_retrace_goal_unavailable')
        trail = [tuple(map(float, point)) for point in self._actual_trail]
        current = (float(pose.x), float(pose.y))
        if not trail or math.dist(current, trail[-1]) >= .025:
            trail.append(current)
        if len(trail) < 2:
            return self._wait('continuous_reverse_retrace_trail_unavailable')
        # Prefer the latest occurrence when the actual route crosses itself.
        goal_index = min(range(len(trail)),
            key=lambda index: (math.dist(trail[index], goal), -index))
        tolerance = self._reverse_retrace_goal_tolerance(goal_kind)
        if math.dist(trail[goal_index], goal) > max(tolerance, .30):
            return self._wait('continuous_reverse_retrace_goal_not_on_trail')
        frozen = tuple(trail[goal_index:])
        self._reverse_retrace = dict(path_xy=frozen, cursor=len(frozen)-1,
            target_index=None, goal_xy=tuple(map(float, goal)), goal_kind=goal_kind,
            trigger_source=trigger_source,
            started_s=self._time, progress_active=False,
            progress_xy=current, progress_cursor=len(frozen)-1,
            progress_s=self._time)
        self._cancel_recovery()
        self._invalidate_route('reverse_retrace_started')
        self._clear_base_local_action(preserve_turn=True)
        # Do not let the wrapped planner wait for, or restart, its old 180-degree
        # command.  It resumes its existing junction/home state machine only
        # after the frozen trail reaches the saved goal.
        self.base._turn_done = True
        self.base._turn_yaw = None
        self.base._turn_origin = None
        self.base.mission_phase = ('backtracking_to_junction'
            if goal_kind == 'junction' else 'returning')
        self._reset_translation_progress(pose)
        return self._reverse_retrace_decision(pose)

    def _continuous_reverse_retrace_ready(self, pose):
        """True only after this wrapper has exhausted a confirmed branch.

        The continuous planner normally owns branch selection, so the wrapped
        TurnReturnExplorer receives mapping-only updates and cannot enter its
        legacy dead-end state.  A confirmed branch switch is the persistent
        evidence owned by this layer; a generic no-route frame is not.
        """
        switch = self._branch_switch
        switch_reason = None if switch is None else switch.get('switch_reason')
        switch_owned = (switch is not None and (
            (switch_reason == 'confirmed_blockage_switch_to_remaining_task'
             and switch.get('new_id') is not None
             and switch.get('new_id') == self._selected_id)
            or (switch_reason in ('confirmed_blockage_deferred',
                                  'recovery_exhausted_deferred')
                and switch.get('new_id') is None
                and self._selected_id is None)))
        structural_match = not (not self.continuous_config.reverse_retrace_enabled or self._course
                or self._explicit_return or self._auto_return
                or not self._activation_session_started or self._entry_active()
                or not self._ever_departed or self._home is None
                or self._initial_yaw is None
                or math.dist((pose.x, pose.y), self._home)
                    < self.config.return_min_departure_m
                or len(self._actual_trail) < 2 or self._phase != 'waiting'
                or self._recovery_target is not None or not self._recovery_due_to_block
                or self._recovery_wait_reason not in (
                    'continuous_recovery_targets_exhausted',
                    'continuous_no_observed_forward_route')
                or not switch_owned
                or int(switch.get('sequence', 0))
                    <= self._reverse_retrace_consumed_switch_sequence)
        if not structural_match:
            self._reverse_retrace_candidate = None
            return False
        key = (int(switch.get('sequence', 0)), switch.get('new_id'),
               self._recovery_wait_reason)
        proof = self._reverse_retrace_candidate
        if proof is None or proof['key'] != key:
            proof = dict(key=key, switch_sequence=key[0], since_s=self._time,
                         scan_count=0, last_scan_s=None)
            self._reverse_retrace_candidate = proof
        if self._last_sensor_stamp != proof['last_scan_s']:
            proof['scan_count'] += 1
            proof['last_scan_s'] = self._last_sensor_stamp
        return (self._time-proof['since_s']
                    >= self.continuous_config.branch_blocked_confirm_s
                and proof['scan_count']
                    >= self.continuous_config.branch_blocked_min_scans)

    def _start_continuous_reverse_retrace(self, pose):
        """Freeze a wrapper-owned junction goal, then reuse trail retracing."""
        base = self.base
        required = ('_initialize_return', '_return_goal_xy', '_return_goal_kind')
        if not all(hasattr(base, name) for name in required):
            return self._wait('continuous_reverse_retrace_goal_unavailable')

        # TurnReturnExplorer did not record these while this wrapper owned the
        # mission through observe_only().  Synchronize exactly once at the
        # confirmed transition; the frozen retrace below never follows later
        # ledger refreshes or poses recorded during reverse motion.
        base.home_xy = tuple(map(float, self._home))
        base._initial_heading_yaw = float(self._initial_yaw)
        base._trail = [tuple(map(float, point)) for point in self._actual_trail]
        base._ever_departed = bool(self._ever_departed)
        base._return_trigger = 'continuous_confirmed_branch_recovery_exhausted'
        if hasattr(base, '_completion_reason'):
            base._completion_reason = None
        base._initialize_return(pose)

        # The wrapped planner uses a different map view.  Its branch is only a
        # provisional fallback calculation; make the deterministic fallback
        # explicit before accepting a junction from the continuous layers.
        base._branch_target = None
        base._return_goal_xy = base.home_xy
        base._return_goal_kind = 'home'

        # The continuous layers include the measured-trail exception used by
        # this planner.  Re-evaluate the junction with that same global view;
        # the base mask can reject a wall-side current pose and fall back to
        # home even when an unexplored branch is still connected.
        snapshot, mask, _ = self._global_layers()
        branch = choose_branch(snapshot, mask, pose, self._actual_trail,
                               self._home, self._initial_yaw, self.config)
        if branch is not None:
            base._branch_target = branch
            base._return_goal_xy = branch.junction_xy
            base._return_goal_kind = 'junction'
        base.mission_phase = 'turnaround'
        sequence = int(self._branch_switch.get('sequence', 0))
        decision = self._start_reverse_retrace(
            pose, trigger_source='continuous_confirmed_branch_recovery_exhausted')
        if self._reverse_retrace is not None:
            self._reverse_retrace_candidate = None
            self._reverse_retrace_consumed_switch_sequence = sequence
        return decision

    def _complete_reverse_retrace(self):
        state = self._reverse_retrace
        self._reverse_retrace = None
        self._invalidate_route('reverse_retrace_handoff')
        self._cancel_recovery()
        if (state.get('trigger_source')
                == 'continuous_confirmed_branch_recovery_exhausted'):
            # The continuous ledger owns both remaining work and mission
            # completion. Re-enter that state machine even if the last pending
            # observation was resolved while reversing; the wrapped fallback
            # must never create an untracked post-retrace branch task.
            self._selected_id = None
            self._branch_commitment = None
            self._auto_return = False
            self.base._branch_target = None
            self.base._return_goal_xy = None
            self.base._return_goal_kind = 'home'
            self.base._return_trigger = None
            self.base._turn_done = True
            self.base._turn_yaw = None
            self.base._turn_origin = None
            self.base.mission_phase = 'exploring'
            self._clear_base_local_action()
            return self._wait('continuous_reverse_retrace_handoff')
        if hasattr(self.base, '_goal_reached'):
            return self.base._goal_reached()
        self.base.mission_phase = 'exploring'
        return self._wait('continuous_reverse_retrace_handoff')

    def _reverse_retrace_decision(self, pose):
        state = self._reverse_retrace
        if state is None:
            return None
        goal = state['goal_xy']
        if math.dist((pose.x, pose.y), goal) <= self._reverse_retrace_goal_tolerance(
                state['goal_kind']):
            return self._complete_reverse_retrace()

        path = state['path_xy']
        cursor = int(state['cursor'])
        # Match only a bounded preceding section.  This prevents a crossing or
        # parallel passage elsewhere in the trail from jumping the cursor.
        lower = cursor
        along = 0.
        while lower > 0 and along < .60:
            along += math.dist(path[lower], path[lower-1])
            lower -= 1
        nearest = min(range(lower, cursor+1),
            key=lambda index: math.dist((pose.x, pose.y), path[index]))
        track_tolerance = max(.25, self.config.traversability.robot_radius_m
                              + self.config.traversability.safety_margin_m+.05)
        if math.dist((pose.x, pose.y), path[nearest]) > track_tolerance:
            return self._wait('continuous_reverse_retrace_off_path')
        cursor = min(cursor, nearest)
        state['cursor'] = cursor

        # A long branch has no absolute retrace timeout, but a commanded robot
        # that makes no measured progress must not receive reverse velocity
        # forever.  Only active-control time counts; preview/watchdog pauses
        # reset this local progress lease without changing the frozen trail.
        point = (float(pose.x), float(pose.y))
        progressed = (math.dist(point, state['progress_xy'])
                      >= self.continuous_config.progress_distance_m
                      or cursor < state['progress_cursor'])
        if not self.control_active:
            state.update(progress_active=False, progress_xy=point,
                         progress_cursor=cursor, progress_s=self._time)
        elif not state['progress_active'] or progressed:
            state.update(progress_active=True, progress_xy=point,
                         progress_cursor=cursor, progress_s=self._time)
        elif self._time-state['progress_s'] >= self.continuous_config.stuck_s:
            return self._wait('continuous_reverse_retrace_stalled')
        if cursor <= 0:
            return self._complete_reverse_retrace()

        lookbehind = self.continuous_config.back_distance_m
        minimum = min(.15, max(.10, .60*lookbehind))
        last_target = state.get('target_index')
        maximum_index = min(cursor-1, cursor-1 if last_target is None else last_target)
        candidate = None
        travelled = math.dist((pose.x, pose.y), path[cursor])
        for index in range(cursor-1, -1, -1):
            travelled += math.dist(path[index+1], path[index])
            if travelled > lookbehind+.05:
                break
            if index > maximum_index:
                continue
            body_x, reverse_error, distance = self._reverse_target_geometry(pose, path[index])
            if (minimum <= distance <= lookbehind+.025 and body_x < 0.
                    and abs(reverse_error) < math.pi/3.):
                candidate = index
        if candidate is None:
            return self._wait('continuous_reverse_retrace_geometry_unavailable')
        state['target_index'] = candidate
        route = [(float(pose.x), float(pose.y))]
        route.extend(path[index] for index in range(cursor, candidate-1, -1))
        return self._motion(pose, REVERSE_RETRACE_REASON, path[candidate],
                            np.asarray(route, dtype=float), mode='back_up')

    def _maybe_reverse_retrace(self, pose):
        if self._reverse_retrace is not None:
            return self._reverse_retrace_decision(pose)
        legacy_ready = (self.continuous_config.reverse_retrace_enabled
            and not self._course
            and getattr(self.base, '_return_trigger', None)
                == 'persistent_closed_front_without_forward_route'
            and getattr(self.base, 'mission_phase', None)
                in ('turnaround', 'return_blocked'))
        if legacy_ready:
            return self._start_reverse_retrace(pose)
        if self._continuous_reverse_retrace_ready(pose):
            return self._start_continuous_reverse_retrace(pose)
        return None

    def _failsafe_remaining_path_m(self):
        state = self._failsafe_home_path
        if state is None:
            return None
        path = state['path_xy']
        cursor = min(max(0, int(state['cursor'])), len(path)-1)
        return sum(math.dist(path[index], path[index+1])
                   for index in range(cursor, len(path)-1))

    def _freeze_failsafe_home_path(self, pose):
        """Shortest route home over the centre positions actually traversed.

        Sequential samples are always graph edges.  A small proximity edge
        joins a later visit to an earlier visit of the same junction, so a
        trajectory O-J-R-J-L returns L-J-O instead of replaying R.  This graph
        never contains an unvisited map shortcut.
        """
        if self._home is None:
            return None
        points = [tuple(map(float, point)) for point in self._actual_trail]
        current = (float(pose.x), float(pose.y))
        if not points or math.dist(current, points[-1]) >= .025:
            points.append(current)
        if len(points) < 2:
            return None
        goal_index = min(range(len(points)),
            key=lambda index: (math.dist(points[index], self._home), index))
        if math.dist(points[goal_index], self._home) > max(
                self.config.return_home_tolerance_m, .30):
            return None

        adjacency = [[] for _ in points]
        prefix = [0.]
        maximum_step = max(.50, self.continuous_config.external_displacement_m)
        for index in range(1, len(points)):
            distance = math.dist(points[index-1], points[index])
            prefix.append(prefix[-1]+distance)
            if distance <= maximum_step:
                weight = max(distance, 1.e-6)
                adjacency[index-1].append((index, weight))
                adjacency[index].append((index-1, weight))

        radius = self.continuous_config.failsafe_trail_merge_radius_m
        merge_edges = 0
        for newer in range(len(points)):
            for older in range(newer-1):
                # Nearby points on one ordinary curve are already connected.
                # A merge edge is only for a genuine loop/junction revisit.
                if prefix[newer]-prefix[older] < .40:
                    continue
                distance = math.dist(points[newer], points[older])
                if distance <= radius:
                    weight = max(distance, 1.e-6)
                    adjacency[newer].append((older, weight))
                    adjacency[older].append((newer, weight))
                    merge_edges += 1

        start = len(points)-1
        distances = [math.inf]*len(points)
        previous = [None]*len(points)
        distances[start] = 0.
        queue = [(0., start)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue
            if node == goal_index:
                break
            for neighbour, weight in adjacency[node]:
                candidate = distance+weight
                if candidate < distances[neighbour]:
                    distances[neighbour] = candidate
                    previous[neighbour] = node
                    heapq.heappush(queue, (candidate, neighbour))
        if not math.isfinite(distances[goal_index]):
            return None

        indices = []
        node = goal_index
        while node is not None:
            indices.append(node)
            if node == start:
                break
            node = previous[node]
        if not indices or indices[-1] != start:
            return None
        indices.reverse()
        frozen = []
        for index in indices:
            point = points[index]
            if not frozen or math.dist(point, frozen[-1]) >= .015:
                frozen.append(point)
        if not frozen:
            return None
        if math.dist(frozen[0], current) >= .015:
            frozen.insert(0, current)
        return dict(path_xy=tuple(frozen), cursor=0, target_index=None,
                    started_s=self._time, graph_node_count=len(points),
                    graph_merge_edge_count=merge_edges)

    def _latch_failsafe_return(self, pose, trigger_reason):
        if self._failsafe_return_latched:
            return
        elapsed = (None if self._mission_started_s is None else
                   max(0., self._time-self._mission_started_s))
        self._failsafe_return_latched = True
        self._failsafe_return_trigger = dict(
            reason=str(trigger_reason), triggered_s=self._time,
            mission_elapsed_s=elapsed,
            pose_xy=[float(pose.x), float(pose.y)])
        self._explicit_return = True
        self._auto_return = False
        self._selected_id = None
        self._branch_commitment = None
        direct_turn = (self._turn_staging is not None
            and self._turn_staging.get('policy') in (
                SINGLE_BRANCH_DIRECT_TURN_POLICY,
                BRANCH_EXIT_DIRECT_TURN_POLICY))
        if not direct_turn:
            self._turn_staging = None
        self._branch_exit_pending = None
        self._branch_exit_return = None
        self._branch_exit_terminal_proof = None
        self._invalidate_route('failsafe_return_latched')
        self._cancel_recovery()
        self._clear_base_local_action(preserve_turn=direct_turn)
        self._failsafe_home_path = self._freeze_failsafe_home_path(pose)

    def _maybe_latch_failsafe_return(self, pose):
        if (not self.continuous_config.failsafe_return_enabled
                or self._failsafe_return_latched
                or not self._activation_session_started
                or self._mission_started_s is None or self._home is None
                or self._forced_stop):
            return
        elapsed = self._time-self._mission_started_s
        return_at = (self.continuous_config.mission_timeout_s
                     - self.continuous_config.return_reserve_s)
        if elapsed >= return_at:
            self._latch_failsafe_return(pose, 'mission_return_reserve_reached')

    def _executed_trail_mask(self, state, snapshot, pose, target_index, waypoint):
        """Admit only the frozen, physically traversed centreline.

        Inflation is a route-proposal margin and can reject a centre pose that
        the robot has already occupied.  The exact 0.40 x 0.30 m rectangle is
        still checked against every known occupied cell by ``_finish``.
        """
        allowed = snapshot.observed & (snapshot.classification != OCCUPIED)
        path = state['path_xy']
        cursor = int(state['cursor'])
        points = [(float(pose.x), float(pose.y))]
        indices = (range(cursor, target_index+1)
                   if target_index >= cursor
                   else range(cursor, target_index-1, -1))
        points.extend(path[index] for index in indices)
        if not points or math.dist(points[-1], waypoint) >= .015:
            points.append(tuple(map(float, waypoint)))
        for first, second in zip(points, points[1:]):
            a, b = snapshot.world_to_cell(first), snapshot.world_to_cell(second)
            if a is None or b is None:
                continue
            for cell in supercover_line_cells(a, b):
                if snapshot.classification[cell] != OCCUPIED:
                    allowed[cell] = True
        return allowed

    def _failsafe_trail_mask(self, snapshot, pose, target_index, waypoint):
        return self._executed_trail_mask(
            self._failsafe_home_path, snapshot, pose, target_index, waypoint)

    def _branch_exit_trail_mask(self, snapshot, pose, target_index, waypoint):
        return self._executed_trail_mask(
            self._branch_exit_return, snapshot, pose, target_index, waypoint)

    def _branch_exit_turn_trace_mask(self, snapshot, pose, target_index,
                                     waypoint):
        state = self._branch_exit_return
        trace_state = dict(
            path_xy=state['turn_trace_xy'],
            cursor=int(state['turn_trace_cursor']))
        return self._executed_trail_mask(
            trace_state, snapshot, pose, target_index, waypoint)

    def _failsafe_home_decision(self, pose, snapshot, mask):
        tolerance = (self.base.course_config.goal_tolerance_m if self._course
                     else self.config.return_home_tolerance_m)
        if math.dist((pose.x, pose.y), self._home) <= tolerance:
            self._mission_result = 'failsafe_return_home_reached'
            self.base.mission_phase = 'home_reached'
            return self._stop('continuous_failsafe_home_reached', complete=True)
        state = self._failsafe_home_path
        if state is None:
            state = self._failsafe_home_path = self._freeze_failsafe_home_path(pose)
        if state is None:
            candidate = self._home_decision(pose, snapshot, mask)
            return (candidate if candidate is not None else
                    self._wait('continuous_failsafe_trail_unavailable'))

        path = state['path_xy']
        cursor = int(state['cursor'])
        upper = cursor
        along = 0.
        while upper+1 < len(path) and along < .80:
            along += math.dist(path[upper], path[upper+1])
            upper += 1
        nearest = min(range(cursor, upper+1),
            key=lambda index: math.dist((pose.x, pose.y), path[index]))
        track_tolerance = max(.35, self.continuous_config.footprint_width_m)
        if math.dist((pose.x, pose.y), path[nearest]) > track_tolerance:
            return self._wait('continuous_failsafe_trail_off_path')
        cursor = max(cursor, nearest)
        state['cursor'] = cursor
        if cursor >= len(path)-1:
            target_index = cursor
            target = tuple(self._home)
        else:
            target_index = cursor+1
            travelled = math.dist((pose.x, pose.y), path[cursor])
            while target_index+1 < len(path):
                next_distance = math.dist(path[target_index], path[target_index+1])
                if travelled+next_distance > self.continuous_config.failsafe_trail_lookahead_m:
                    break
                travelled += next_distance
                target_index += 1
            target = path[target_index]
        state['target_index'] = target_index
        yaw = math.atan2(target[1]-pose.y, target[0]-pose.x)
        error = angle_error(yaw, pose.yaw)
        if abs(error) >= math.radians(30.):
            result = self._motion(pose, FAILSAFE_TRAIL_ALIGN_REASON,
                                  mode='turn_in_place', yaw=yaw)
            return replace(result, turn_direction=(1 if error >= 0. else -1),
                           target_yaw_tolerance_rad=math.radians(5.))
        route = [(float(pose.x), float(pose.y))]
        route.extend(path[index] for index in range(cursor, target_index+1))
        return self._motion(pose, FAILSAFE_TRAIL_RETURN_REASON, target,
                            np.asarray(route, dtype=float), mode='track')

    def _motion(self, pose, reason, waypoint=None, path=None, mode='track', yaw=None):
        if waypoint is None:
            waypoint = (float(pose.x), float(pose.y))
        if path is None:
            path = np.asarray(((pose.x, pose.y), waypoint), dtype=float)
        error = 0. if yaw is None else angle_error(yaw, pose.yaw)
        return ExplorationDecision(ExplorationState.TRACK, tuple(waypoint), path,
            len(self._pending()), self.grid.known_fraction, False, reason, 0., mode,
            yaw, math.radians(5.) if yaw is not None else None,
            0 if yaw is None else (1 if error >= 0 else -1))

    def _stop(self, reason, complete=False):
        return ExplorationDecision(ExplorationState.COMPLETE if complete else ExplorationState.FAILED,
            None, np.empty((0, 2)), len(self._pending()), self.grid.known_fraction,
            True, reason, 0.)

    def _usable(self, decision, pose, snapshot, mask):
        if (decision.should_stop or decision.reason.startswith('course_fallback_')):
            return False
        if decision.motion_mode == 'back_up':
            return (decision.reason == TURN_STAGING_REASON
                    and self._turn_staging is not None
                    and decision.waypoint_xy is not None)
        if decision.motion_mode == 'turn_in_place':
            return decision.target_yaw_rad is not None and math.isfinite(decision.target_yaw_rad)
        if decision.waypoint_xy is None:
            return False
        start = snapshot.world_to_cell((pose.x, pose.y))
        goal = snapshot.world_to_cell(decision.waypoint_xy)
        return (start is not None and goal is not None
                and traversable_line_of_sight(mask, start, goal)
                and (not self._course or self.base.point_allowed(*decision.waypoint_xy)))

    def _reset_translation_progress(self, pose):
        self._progress_origin = (pose.x, pose.y)
        self._progress_yaw = float(pose.yaw)
        self._progress_since = self._time
        self._alignment_since = None
        self._alignment_finished = False
        self._turn_signature = None
        self._translation_progress_m = 0.

    def _stalled(self, pose, decision):
        """Translation pays the progress debt; yaw only gets one bounded grace.

        The grace allows a real route to turn a corner or return home. Changing
        yaw/waypoints repeatedly cannot renew it without measured displacement.
        """
        point = (pose.x, pose.y)
        moved = (0. if self._progress_origin is None
                 else math.dist(point, self._progress_origin))
        if (not self.control_active or self._progress_origin is None
                or moved >= self.continuous_config.progress_distance_m):
            if moved >= self.continuous_config.progress_distance_m:
                self._recovery_cycles = 0
            self._reset_translation_progress(pose)
            if not self.control_active:
                return False
        self._translation_progress_m = moved
        if decision.motion_mode == 'turn_in_place':
            # Mission-directed turns (for example a course return) are still
            # allowed, but angular progress alone cannot extend them forever.
            if self._alignment_since is None:
                self._alignment_since = self._time
            return self._time-self._alignment_since >= self.continuous_config.turn_timeout_s
        bearing = 0.
        if decision.waypoint_xy is not None:
            dx, dy = decision.waypoint_xy[0]-pose.x, decision.waypoint_xy[1]-pose.y
            bearing = abs(angle_error(math.atan2(dy, dx), pose.yaw))
        if bearing > math.radians(30.) and self._alignment_since is None:
            self._alignment_since = self._time
        if self._alignment_since is not None and not self._alignment_finished:
            if (bearing > math.radians(30.)
                    and self._time-self._alignment_since < self.continuous_config.alignment_grace_s):
                return False
            self._alignment_finished = True
            # Alignment may legitimately consume most of the grace. Give the
            # executable direction one ordinary translation window afterwards.
            self._progress_since = self._time
        return self._time-self._progress_since >= self.continuous_config.stuck_s

    def _quarantine_recovery_target(self, point):
        if point is None:
            return
        point = tuple(map(float, point))
        expiry = self._time+self.continuous_config.recovery_retry_s
        radius = self.continuous_config.recovery_failed_target_radius_m
        self._recovery_failed_targets = [item for item in self._recovery_failed_targets
            if item['retry_after_s'] > self._time and math.dist(point, item['xy']) > radius*.5]
        self._recovery_failed_targets.append(dict(xy=point, retry_after_s=expiry))
        self._recovery_failed_targets = self._recovery_failed_targets[-32:]

    def _recovery_point_failed(self, point):
        self._recovery_failed_targets = [item for item in self._recovery_failed_targets
                                        if item['retry_after_s'] > self._time]
        return point is not None and any(math.dist(point, item['xy'])
            <= self.continuous_config.recovery_failed_target_radius_m
            for item in self._recovery_failed_targets)

    def _remember_failed_turn(self, pose, decision):
        if decision is not None and decision.motion_mode == 'turn_in_place':
            self._failed_turn_yaw = decision.target_yaw_rad
            self._failed_turn_origin = (pose.x, pose.y)

    def _recovery_action_failed(self, pose, decision):
        if self._recovery_point_failed(decision.waypoint_xy):
            return True
        if self._failed_turn_yaw is None:
            return False
        yaw = decision.target_yaw_rad
        if yaw is None and decision.waypoint_xy is not None:
            yaw = math.atan2(decision.waypoint_xy[1]-pose.y, decision.waypoint_xy[0]-pose.x)
        return yaw is not None and abs(angle_error(yaw, self._failed_turn_yaw)) <= math.radians(3.)

    def _recovery_candidate_state(self):
        """Snapshot ownership changed while previewing a recovery candidate."""
        return dict(selected_id=self._selected_id,
            branch_commitment=deepcopy(self._branch_commitment),
            branch_switch=deepcopy(self._branch_switch),
            branch_switch_sequence=self._branch_switch_sequence,
            route_cache=self._route_cache,
            route_cache_cursor=(None if self._route_cache is None else
                                self._route_cache.get('cursor')),
            route_invalidation_count=self._planning_metrics['route_invalidations'],
            route_block_evidence=deepcopy(self._route_block_evidence),
            failed_route_key=self._failed_route_key,
            failed_route_time=self._failed_route_time,
            auto_return=self._auto_return,
            junction_alignment_goal=self._junction_alignment_goal,
            tracking_action=deepcopy(self._tracking_action),
            tracking_diagnostics=deepcopy(self._tracking_diagnostics),
            last_tracking_rejection=deepcopy(self._last_tracking_rejection),
            global_plan_stamp_s=self._global_plan_stamp_s,
            revalidation_stamp_s=self._revalidation_stamp_s,
            route_revalidated=self._route_revalidated,
            ledger=[dict(item) for item in self._ledger])

    def _restore_recovery_candidate_state(self, state):
        """Roll back a candidate whose local turn/translation guard rejected it."""
        cursor = state.get('route_cache_cursor')
        invalidated = (self._planning_metrics['route_invalidations']
                       > state.get('route_invalidation_count', 0))
        for name, value in state.items():
            if name in ('route_cache_cursor', 'route_invalidation_count'):
                continue
            setattr(self, '_'+name, value)
        if invalidated:
            # Keep the current geometry verdict: ownership is restored, but an
            # invalidated path must be planned again from the next fresh scan.
            self._route_cache = None
        if self._route_cache is not None and cursor is not None:
            self._route_cache['cursor'] = cursor

    def _align_junction_route(self, pose, decision, snapshot, mask, *,
                              side_recovery=False, recovery_route=False):
        """Apply exactly one guard, including when old junction ownership ends."""
        forced = side_recovery or recovery_route
        if not forced and self._junction_alignment_goal is not None:
            if (decision.should_stop or decision.motion_mode != 'track'
                    or self._route_cache is None
                    or self._route_cache['goal'] != self._junction_alignment_goal):
                self._junction_alignment_goal = None
            else:
                forced = True
        if decision.should_stop or decision.motion_mode != 'track' or decision.waypoint_xy is None:
            return decision
        yaw = math.atan2(decision.waypoint_xy[1]-pose.y, decision.waypoint_xy[0]-pose.x)
        reason = ('continuous_observed_side_align' if side_recovery else
            'continuous_forward_route_align' if recovery_route else 'continuous_junction_route_align')
        result = self._guard_tracking_route(pose, decision, snapshot, mask,
            force_alignment=forced and abs(angle_error(yaw, pose.yaw)) > math.radians(30.),
            alignment_reason=reason if forced else 'continuous_route_corner_align')
        if result.motion_mode != 'turn_in_place':
            self._junction_alignment_goal = None
        return result

    def _tracking_owner(self, decision):
        # Frontier coordinates can move with each scan; identity, not a new
        # grid-cell centre, owns the bounded local action.
        if self._phase == 'forward' and self._recovery_target is not None:
            return ('recovery', self._selected_id, tuple(self._recovery_target))
        if self._explicit_return or self._auto_return:
            return ('home', self._explicit_return)
        if self._course:
            return ('course', getattr(self.base, '_course_index', None))
        if self._selected_id is not None:
            return ('branch', self._selected_id)
        goal = (tuple(self._route_cache['goal']) if self._route_cache is not None
                else tuple(decision.path_xy[-1]) if len(decision.path_xy)
                else tuple(decision.waypoint_xy))
        return ('route', goal)

    def _reject_tracking(self, pose, reason, waypoint):
        # Recovery may replace the current status in this same scan. Preserve
        # the rejected local action so the triggering geometry remains visible.
        action = self._tracking_action
        previous = self._last_tracking_rejection
        if previous is None or previous['scan_stamp_s'] != self._last_sensor_stamp:
            self._last_tracking_rejection = dict(reason=reason,
                scan_stamp_s=self._last_sensor_stamp, pose_xy_yaw=[pose.x, pose.y, pose.yaw],
                waypoint_xy=None if waypoint is None else list(waypoint),
                action_origin_xy=None if action is None else list(action['origin']),
                action_displacement_m=None if action is None else
                    math.dist((pose.x, pose.y), action['origin']))
        self._tracking_action = None
        return self._wait(reason)

    def _confirmed_admitted_turn_block_is_current(self):
        """Keep a confirmed blocked map frame at zero until a fresh scan.

        A duplicate sensor stamp can reach ``update`` after the third blocked
        observation.  Recovery must not publish motion from that same map
        frame.  The first different stamp releases this one-frame latch; the
        ordinary bounded recovery policy then decides what to do next.
        """
        rejection = self._last_tracking_rejection
        if (rejection is None
                or not rejection.get('hold_until_fresh_scan', False)):
            return False
        if rejection['scan_stamp_s'] == self._last_sensor_stamp:
            return True
        rejection['hold_until_fresh_scan'] = False
        return False

    def _footprint_options(self):
        return dict(length_m=self.continuous_config.footprint_length_m,
                    width_m=self.continuous_config.footprint_width_m,
                    margin_m=self.config.traversability.safety_margin_m)

    def _geometry_radius(self):
        radius = self.config.traversability.robot_radius_m
        if self.continuous_config.oriented_footprint_enabled:
            radius = max(radius, math.hypot(self.continuous_config.footprint_length_m,
                                           self.continuous_config.footprint_width_m)/2.)
        return radius

    def _current_turn_pose_clear(self, snapshot, mask, pose):
        return all(self._current_turn_pose_verdicts(snapshot, mask, pose).values())

    def _current_turn_pose_verdicts(self, snapshot, mask, pose):
        """Return the three independent current-pose checks used mid-turn."""
        radius = (self.config.traversability.robot_radius_m
                  + self.config.traversability.safety_margin_m)
        return dict(
            center_clear=bool(current_pose_traversable(snapshot, mask, pose)),
            rectangle_clear=bool(footprint_pose_clear(
                snapshot, pose, **self._footprint_options())),
            stationary_disk_clear=bool(nominal_tracking_arc_clear(
                snapshot, mask, pose, (pose.x, pose.y), physical_radius_m=radius)))

    def _check_admitted_turn_pose(self, snapshot, mask, pose, action):
        """Stop on one blocked scan without immediately discarding the turn.

        A rear turn has already passed its complete oriented sweep.  A single
        map frame can nevertheless move the measured centre or an occupancy
        boundary by one cell.  The command must be zero on every blocked frame,
        while the admitted owner/target/direction survive two fresh frames so a
        clear next scan can resume the same transaction.  Persistent blocking
        still follows the existing rejection and recovery path.
        """
        count = action.get('blocked_scan_count', 0)
        if (count > 0
                and action.get('blocked_scan_stamp_s') == self._last_sensor_stamp):
            # Re-running planning for the same sensor stamp cannot turn a
            # blocked observation into new clearance evidence.  Keep the zero
            # command and the admitted transaction until a different scan
            # stamp is evaluated.
            self._tracking_diagnostics = dict(
                reason='admitted_turn_duplicate_blocked_scan_hold',
                phase='align',
                turn_validation_policy=ADMITTED_TURN_BLOCK_POLICY,
                committed_waypoint_xy=list(action['waypoint']),
                blocked_scan_count=count,
                blocked_confirm_scans=ADMITTED_TURN_BLOCK_CONFIRM_SCANS,
                duplicate_blocked_scan_hold=True)
            return self._wait(ADMITTED_TURN_RECHECK_REASON)
        verdicts = self._current_turn_pose_verdicts(snapshot, mask, pose)
        if all(verdicts.values()):
            action.pop('blocked_scan_count', None)
            action.pop('blocked_scan_stamp_s', None)
            return None
        if action.get('blocked_scan_stamp_s') != self._last_sensor_stamp:
            action['blocked_scan_count'] = action.get('blocked_scan_count', 0)+1
            action['blocked_scan_stamp_s'] = self._last_sensor_stamp
        count = action.get('blocked_scan_count', 0)
        self._tracking_diagnostics = dict(
            reason=('admitted_turn_current_footprint_rechecking'
                    if count < ADMITTED_TURN_BLOCK_CONFIRM_SCANS else
                    'admitted_turn_current_footprint_blocked'),
            phase='align', turn_validation_policy=ADMITTED_TURN_BLOCK_POLICY,
            committed_waypoint_xy=list(action['waypoint']),
            blocked_scan_count=count,
            blocked_confirm_scans=ADMITTED_TURN_BLOCK_CONFIRM_SCANS,
            **verdicts)
        if count < ADMITTED_TURN_BLOCK_CONFIRM_SCANS:
            return self._wait(ADMITTED_TURN_RECHECK_REASON)
        # The confirming frame ends this admitted local action.  Enter the
        # existing waiting recovery now, while still publishing a zero command
        # for this frame, so the next scan cannot immediately re-admit the same
        # blocked owner before recovery gets a chance to choose another route.
        failed_waypoint = action['waypoint']
        blocked = self._reject_tracking(
            pose, 'continuous_turn_footprint_blocked', failed_waypoint)
        rejection = self._last_tracking_rejection
        if (rejection is not None
                and rejection['scan_stamp_s'] == self._last_sensor_stamp):
            rejection.update(
                turn_validation_policy=ADMITTED_TURN_BLOCK_POLICY,
                hold_until_fresh_scan=True)
        self._start_recovery(
            pose, snapshot, mask, due_to_block=True,
            failed_decision=None)
        # This is a map-frame obstruction, not evidence that the mechanical
        # turn direction itself is permanently unusable.  Quarantine only the
        # local waypoint for the bounded recovery retry interval.  Recording a
        # failed turn yaw here would require translation to clear it and could
        # make a dead-end U-turn impossible forever.
        self._quarantine_recovery_target(failed_waypoint)
        return blocked

    def _arc_clear(self, snapshot, mask, pose, waypoint, *, physical_radius_m=0.):
        if not self.continuous_config.oriented_footprint_enabled:
            return nominal_tracking_arc_clear(snapshot, mask, pose, waypoint,
                                               physical_radius_m=physical_radius_m)
        key = ('arc', id(snapshot), id(mask), pose.x, pose.y, pose.yaw, tuple(waypoint))
        if key not in self._footprint_verdicts:
            self._footprint_verdicts[key] = footprint_arc_clear(
                snapshot, mask, pose, waypoint, **self._footprint_options())
        return self._footprint_verdicts[key]

    def _turn_clear(self, snapshot, mask, pose, target_yaw, direction=0):
        if not self.continuous_config.oriented_footprint_enabled:
            return nominal_tracking_arc_clear(snapshot, mask, pose, (pose.x, pose.y),
                physical_radius_m=(self.config.traversability.robot_radius_m
                                   + self.config.traversability.safety_margin_m))
        # Match IntentEngine: preserve the selected direction only near +/-pi;
        # otherwise it uses the current shortest signed heading error.
        if target_yaw is not None and math.isfinite(target_yaw):
            if abs(angle_error(target_yaw, pose.yaw)) < math.pi-.1:
                direction = 0
        key = ('turn', id(snapshot), pose.x, pose.y, pose.yaw, target_yaw, direction)
        if key not in self._footprint_verdicts:
            self._footprint_verdicts[key] = footprint_turn_clear(
                snapshot, pose, target_yaw, turn_direction=direction,
                **self._footprint_options())
        return self._footprint_verdicts[key]

    def _safe_forward_path_prefix(self, pose, decision, snapshot, mask, *,
                                  maximum_distance_m=.20):
        """Return a short executable prefix before rejecting an ordinary bend.

        A lookahead waypoint can already lie around a corner even though the
        first cells of its global path still run forward.  Requiring the whole
        heading change at the current pose then turns a traversable bend into a
        false branch failure.  Only points already present in the current
        globally planned path are considered; the method never invents a scan
        or side-step recovery target.
        """
        path = np.asarray(decision.path_xy, dtype=float)
        if path.ndim != 2 or path.shape[1:] != (2,) or not len(path):
            return None
        radius = (self.config.traversability.robot_radius_m
                  + self.config.traversability.safety_margin_m)
        best = None
        for raw in path:
            point = (float(raw[0]), float(raw[1]))
            if not all(math.isfinite(value) for value in point):
                continue
            dx, dy = point[0]-pose.x, point[1]-pose.y
            distance = math.hypot(dx, dy)
            if distance < .08 or distance > maximum_distance_m+1.e-9:
                continue
            bearing = angle_error(math.atan2(dy, dx), pose.yaw)
            if abs(bearing) > math.radians(30.):
                continue
            if self._course and not self.base.point_allowed(*point):
                continue
            if self._arc_clear(snapshot, mask, pose, point,
                               physical_radius_m=radius):
                if best is None or distance > best[0]:
                    best = (distance, point)
        if best is not None:
            return best[1]
        # A coarse lookahead can contain only the pose and a point already
        # around the bend.  Preserve the previous bounded current-heading ray
        # fallback, but require its complete rectangle arc to be observed and
        # clear before publishing it.
        point = (pose.x+maximum_distance_m*math.cos(pose.yaw),
                 pose.y+maximum_distance_m*math.sin(pose.yaw))
        if ((not self._course or self.base.point_allowed(*point))
                and self._arc_clear(snapshot, mask, pose, point,
                                    physical_radius_m=radius)):
            return point
        return None

    def _turn_with_drift_reserve_clear(self, snapshot, pose, target_yaw,
                                       direction):
        """Validate a fixed turn with gait-centre uncertainty, locally only."""
        if not self.continuous_config.oriented_footprint_enabled:
            return self._turn_clear(snapshot, None, pose, target_yaw, direction)
        return footprint_turn_clear(snapshot, pose, target_yaw,
            turn_direction=direction,
            length_m=self.continuous_config.footprint_length_m,
            width_m=self.continuous_config.footprint_width_m,
            margin_m=(self.config.traversability.safety_margin_m
                      + self.continuous_config.turn_center_drift_reserve_m))

    def _continue_turn_staging(self, pose, snapshot, mask):
        state = self._turn_staging
        if state is None:
            return None
        if state.get('policy') in (
                SINGLE_BRANCH_DIRECT_TURN_POLICY,
                BRANCH_EXIT_DIRECT_TURN_POLICY):
            # The terminal of the deliberately selected physical branch owns one
            # deterministic 180-degree turn.  Do not feed that turn back through
            # frontier recovery, map inflation, or gait-centre drift rejection:
            # those checks were the reason a confirmed return stayed stopped at
            # the dead end.  Localization/scan validity and the motion bridge's
            # own feedback watchdog remain outside this planner and still stop
            # execution when their data is invalid.
            error = abs(angle_error(state['target_yaw'], pose.yaw))
            if error <= math.radians(5.):
                completed = state
                self._turn_staging = None
                self._tracking_action = None
                self._junction_alignment_goal = None
                if completed.get('policy') == BRANCH_EXIT_DIRECT_TURN_POLICY:
                    self._branch_exit_turn_latched = False
                    if self._failsafe_return_latched:
                        return self._failsafe_home_decision(pose, snapshot, mask)
                    return self._start_branch_exit_return(
                        completed.get('branch_exit_record', {}),
                        pose, snapshot, mask)
                return None
            result = self._motion(pose, state['reason'], mode='turn_in_place',
                                  yaw=state['target_yaw'])
            return replace(result, turn_direction=state['direction'],
                           target_yaw_tolerance_rad=math.radians(5.))
        if state['phase'] == 'backtrack':
            if math.dist((pose.x, pose.y), state['goal_xy']) > .06:
                if not footprint_reverse_arc_clear(snapshot, mask, pose,
                        state['goal_xy'], **self._footprint_options()):
                    return self._wait('continuous_turn_staging_route_blocked')
                return self._motion(pose, TURN_STAGING_REASON,
                    waypoint=state['goal_xy'],
                    path=np.asarray(((pose.x, pose.y), state['goal_xy']), dtype=float),
                    mode='back_up')
            state['phase'] = 'turn'
            state['turn_origin_xy'] = (float(pose.x), float(pose.y))
        error = abs(angle_error(state['target_yaw'], pose.yaw))
        if error <= math.radians(5.):
            completed = state
            self._turn_staging = None
            record = completed.get('branch_exit_record')
            if record is not None:
                if self._failsafe_return_latched:
                    return self._failsafe_home_decision(pose, snapshot, mask)
                return self._start_branch_exit_return(
                    record, pose, snapshot, mask)
            return None
        displacement = math.dist((pose.x, pose.y), state['turn_origin_xy'])
        if displacement > self.continuous_config.turn_center_drift_reserve_m+1.e-6:
            self._turn_staging = None
            self._tracking_action = None
            return self._wait('continuous_turn_center_drift_exceeded')
        if not self._turn_with_drift_reserve_clear(
                snapshot, pose, state['target_yaw'], state['direction']):
            return self._wait('continuous_turn_staging_route_blocked')
        result = self._motion(pose, state['reason'], mode='turn_in_place',
                              yaw=state['target_yaw'])
        return replace(result, turn_direction=state['direction'],
                       target_yaw_tolerance_rad=math.radians(5.))

    def _begin_turn_staging(self, pose, decision, snapshot, mask, *,
                            target_yaw, direction, owner):
        """Admit one 180-degree transaction or backtrack to its clear stance."""
        if (not self.continuous_config.oriented_footprint_enabled
                or self.continuous_config.turn_center_drift_reserve_m <= 0.):
            return None
        if self._turn_with_drift_reserve_clear(
                snapshot, pose, target_yaw, direction):
            branch_exit_record = self._branch_exit_record_from_active_turn(
                pose, decision.reason)
            self._turn_staging = dict(phase='turn',
                goal_xy=(float(pose.x), float(pose.y)),
                turn_origin_xy=(float(pose.x), float(pose.y)),
                target_yaw=float(target_yaw), direction=int(direction),
                reason=decision.reason, owner=owner,
                branch_exit_record=branch_exit_record)
            return self._continue_turn_staging(pose, snapshot, mask)

        maximum = self.continuous_config.turn_staging_backtrack_m
        for raw in reversed(self._actual_trail):
            point = (float(raw[0]), float(raw[1]))
            distance = math.dist((pose.x, pose.y), point)
            if distance < .08 or distance > maximum+1.e-9:
                continue
            dx, dy = point[0]-pose.x, point[1]-pose.y
            if dx*math.cos(pose.yaw)+dy*math.sin(pose.yaw) >= 0.:
                continue
            if not footprint_reverse_arc_clear(snapshot, mask, pose, point,
                                                **self._footprint_options()):
                continue
            staged_pose = replace(pose, x=point[0], y=point[1])
            if not self._turn_with_drift_reserve_clear(
                    snapshot, staged_pose, target_yaw, direction):
                continue
            branch_exit_record = self._branch_exit_record_from_active_turn(
                pose, decision.reason)
            self._turn_staging = dict(phase='backtrack', goal_xy=point,
                turn_origin_xy=None, target_yaw=float(target_yaw),
                direction=int(direction), reason=decision.reason, owner=owner,
                branch_exit_record=branch_exit_record)
            return self._continue_turn_staging(pose, snapshot, mask)
        return self._wait('continuous_turn_staging_unavailable')

    def _guard_tracking_route(self, pose, decision, snapshot, mask, *,
                              force_alignment=False, alignment_reason='continuous_route_corner_align'):
        """One route owner; continuous tracking as soon as its arc is clear.

        A zero-translation turn checks the current footprint. Only a tracking
        command checks its future translation arc. Keep the turning waypoint
        stable without making a blocked future straight chord veto that turn.
        """
        if self._turn_staging is not None:
            staged = self._continue_turn_staging(pose, snapshot, mask)
            if staged is not None:
                return staged
        if decision.should_stop or decision.motion_mode != 'track' or decision.waypoint_xy is None:
            return decision
        owner = self._tracking_owner(decision)
        radius = (self.config.traversability.robot_radius_m
                  + self.config.traversability.safety_margin_m)
        action = self._tracking_action
        if action is not None and (action['owner'] != owner
                or (action['advance_origin'] is not None
                    and math.dist((pose.x, pose.y), action['advance_origin']) >= .15)
                or math.dist((pose.x, pose.y), action['origin']) >= self.continuous_config.external_displacement_m
                or math.dist((pose.x, pose.y), action['waypoint']) <= .08):
            action = self._tracking_action = None
        admitted_turn = (action is not None and action['phase'] == 'align'
            and action.get('turn_admitted', False))
        if admitted_turn:
            # A near-reversal that already passed the complete rectangle sweep
            # must remain one continuous action. Fresh scans can change the
            # unseen future sweep, but may still stop the action when the
            # rectangle at the current measured pose is no longer clear.
            blocked = self._check_admitted_turn_pose(snapshot, mask, pose, action)
            if blocked is not None:
                return blocked
        elif not current_pose_traversable(snapshot, mask, pose):
            self._tracking_diagnostics = dict(reason='current_pose_not_traversable')
            return self._reject_tracking(pose, 'continuous_tracking_start_not_traversable',
                                         decision.waypoint_xy)
        waypoint = action['waypoint'] if action is not None else decision.waypoint_xy
        route_yaw = math.atan2(waypoint[1]-pose.y, waypoint[0]-pose.x)
        locked_turn = (action is not None and action['phase'] == 'align'
                       and action.get('turn_target_yaw') is not None)
        yaw = action['turn_target_yaw'] if locked_turn else route_yaw
        bearing = abs(angle_error(yaw, pose.yaw))
        arc_clear = self._arc_clear(snapshot, mask, pose, waypoint,
                                               physical_radius_m=radius)
        # Normal 60/30-degree tracker hysteresis is retained on an open bend.
        # A blocked arc may require an earlier turn, with the same local goal.
        needs_turn = not arc_clear or bearing >= math.radians(60.)
        if action is None and (force_alignment or needs_turn):
            local_prefix = False
            ray_pose = replace(pose, yaw=yaw)
            # Near the tracking heading, retain the existing safe-prefix
            # option. A distant future translation must not preempt a turn.
            if bearing <= math.radians(30.) and not self._arc_clear(snapshot, mask, ray_pose, waypoint,
                                              physical_radius_m=radius):
                length = min(math.dist((pose.x, pose.y), waypoint), .20)
                prefix = (pose.x+length*math.cos(yaw), pose.y+length*math.sin(yaw))
                if not self._arc_clear(snapshot, mask, ray_pose, prefix, physical_radius_m=radius):
                    prefix = None
                if prefix is not None and (not self._course or self.base.point_allowed(*prefix)):
                    waypoint = prefix
                    local_prefix = True
                    arc_clear = self._arc_clear(snapshot, mask, pose, waypoint,
                                                           physical_radius_m=radius)
            near_reversal = bearing >= math.radians(135.)
            action = self._tracking_action = dict(owner=owner, waypoint=tuple(waypoint),
                origin=(pose.x, pose.y), origin_yaw=pose.yaw, advance_origin=None, phase='align',
                alignment_reason=alignment_reason, local_prefix=local_prefix,
                turn_target_yaw=yaw if near_reversal else None,
                turn_direction=(1 if angle_error(yaw, pose.yaw) >= 0. else -1)
                    if near_reversal else 0,
                turn_admitted=False)
            locked_turn = near_reversal
            if near_reversal:
                staged = self._begin_turn_staging(pose, decision, snapshot, mask,
                    target_yaw=yaw, direction=action['turn_direction'], owner=owner)
                if staged is not None:
                    self._tracking_action = None
                    return staged
        if action is not None:
            # A target that itself disappears is no longer a route owner.
            # This is not a test of the intervening future translation.
            target_pose = replace(pose, x=waypoint[0], y=waypoint[1])
            if not current_pose_traversable(snapshot, mask, target_pose):
                self._tracking_diagnostics = dict(reason='committed_waypoint_unavailable',
                    committed_waypoint_xy=list(waypoint))
                return self._reject_tracking(pose, 'continuous_committed_route_blocked', waypoint)
            if (not arc_clear or bearing >= math.radians(60.)
                    or (action['phase'] == 'align' and bearing > math.radians(30.))):
                # Validate every intermediate orientation of the requested turn.
                # A free present rectangle alone cannot authorize a corner sweep.
                turn_direction = (action['turn_direction'] if locked_turn else
                    (1 if angle_error(yaw, pose.yaw) >= 0. else -1))
                was_admitted = locked_turn and action.get('turn_admitted', False)
                # The admitted current-pose check already ran above against this
                # exact scan and pose. Do not evaluate or count it twice.
                turn_clear = (True if was_admitted else
                    self._turn_clear(snapshot, mask, pose, yaw, turn_direction))
                if not turn_clear:
                    # This is an ordinary corner, not a committed near-180
                    # reversal.  If the current global path still contains a
                    # short forward segment, execute that already-validated
                    # prefix and re-evaluate the bend from the next pose.  This
                    # prevents a 30--60 degree lookahead from discarding an
                    # otherwise reachable branch at the junction entrance.
                    prefix = (None if locked_turn or bearing > math.radians(60.) else
                              self._safe_forward_path_prefix(
                                  pose, decision, snapshot, mask))
                    if prefix is not None:
                        action.update(waypoint=tuple(prefix), phase='advance',
                            advance_origin=(pose.x, pose.y), local_prefix=True,
                            turn_target_yaw=None, turn_direction=0,
                            turn_admitted=False)
                        self._tracking_diagnostics = dict(
                            reason='blocked_turn_advanced_on_global_path_prefix',
                            phase='track', alignment_active=False,
                            nominal_arc_clear=True,
                            committed_waypoint_xy=list(prefix),
                            original_heading_error_deg=math.degrees(bearing))
                        self._route_revalidated = True
                        self._revalidation_stamp_s = self._last_sensor_stamp
                        return replace(decision, waypoint_xy=tuple(prefix),
                            path_xy=np.asarray(((pose.x, pose.y), prefix), dtype=float),
                            reason='continuous_route_local_prefix')
                    self._tracking_diagnostics = dict(reason='current_turn_footprint_blocked',
                        phase='align', turn_validation_policy='current-footprint-v1',
                        committed_waypoint_xy=list(waypoint))
                    return self._reject_tracking(pose, 'continuous_turn_footprint_blocked', waypoint)
                if locked_turn:
                    action['turn_admitted'] = True
                action['phase'] = 'align'
                self._tracking_diagnostics = dict(reason='current_arc_requires_alignment',
                    turn_validation_policy=(ADMITTED_TURN_BLOCK_POLICY
                        if was_admitted else 'current-footprint-v1'),
                    phase='align', alignment_active=True, nominal_arc_clear=bool(arc_clear),
                    committed_waypoint_xy=list(waypoint), heading_error_deg=math.degrees(bearing),
                    turn_origin_xy=list(action['origin']),
                    turn_displacement_m=math.dist((pose.x, pose.y), action['origin']),
                    turn_progress_deg=math.degrees(angle_error(pose.yaw, action['origin_yaw'])))
                self._route_revalidated = True
                self._revalidation_stamp_s = self._last_sensor_stamp
                # Zero-error with a blocked arc is a geometry wait, not an
                # endless zero-speed turn or an unchecked forward pulse.
                if bearing <= 1.e-6:
                    return self._reject_tracking(pose, 'continuous_tracking_arc_unavailable', waypoint)
                result = self._motion(pose, action['alignment_reason'], mode='turn_in_place', yaw=yaw)
                return replace(result, target_yaw_tolerance_rad=1.e-6,
                    turn_direction=turn_direction)
            if action['phase'] == 'align':
                action.update(phase='advance', advance_origin=(pose.x, pose.y),
                    turn_target_yaw=None, turn_direction=0, turn_admitted=False)
            decision = replace(decision, waypoint_xy=waypoint,
                path_xy=np.asarray(((pose.x, pose.y), waypoint), dtype=float))
            if action['local_prefix']:
                decision = replace(decision, reason='continuous_route_local_prefix')
        self._tracking_diagnostics = dict(reason='current_arc_clear', phase='track',
            alignment_active=False, nominal_arc_clear=True,
            committed_waypoint_xy=None if action is None else list(waypoint),
            heading_error_deg=math.degrees(bearing), arc_is_physical_sdk_prediction=False)
        return decision

    def _try_recovery_alternative(self, pose, snapshot, mask):
        """Waiting yields to executable mission routes, including side branches.

        A failed local waypoint remains quarantined, so a stopped robot cannot
        restart the same route every scan and continually reset its progress debt.
        Entry and explicit return still own their mission constraints.
        """
        self._recovery_alternative_attempts += 1
        if self._entry_active():
            self._recovery_alternative_result = 'entry_commitment_active'
            return None
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not mask[start]:
            self._recovery_alternative_result = 'current_pose_not_traversable'
            return None
        ownership = self._recovery_candidate_state()
        if (self._explicit_return or self._single_branch_return_latched
                or (self._auto_return and not self._pending())):
            candidate = self._home_decision(pose, snapshot, mask)
            if candidate is not None and candidate.should_stop:
                self._recovery_alternative_result = 'home_arrival_selected'
                self._cancel_recovery()
                return candidate
        elif self._course:
            candidate = self.base._course_decision(pose, self._time)
        else:
            candidate = self._choose_pending(
                pose, snapshot, mask, avoid_failed=True,
                forward_only=self._physical_branch_forward_only())
        if (candidate is not None and candidate.reason in (
                'continuous_branch_blocked_reobserving',
                'continuous_preactivation_selected_route_unavailable')):
            self._recovery_alternative_result = 'selected_branch_reobservation_owned'
            return candidate
        if (candidate is not None and self._phase == 'forward'
                and self._branch_commitment is not None
                and self._branch_commitment['blocked_since_s'] is not None):
            self._recovery_alternative_result = 'committed_branch_forward_probe'
            return candidate
        if candidate is None or not self._usable(candidate, pose, snapshot, mask):
            self._restore_recovery_candidate_state(ownership)
            self._recovery_alternative_result = 'no_executable_mission_route'
            return None
        if self._recovery_action_failed(pose, candidate):
            self._restore_recovery_candidate_state(ownership)
            self._recovery_alternative_result = 'mission_action_already_failed_without_translation'
            return None
        guarded = candidate
        if candidate.waypoint_xy is not None and self._route_cache is not None:
            bearing = abs(angle_error(math.atan2(candidate.waypoint_xy[1]-pose.y,
                candidate.waypoint_xy[0]-pose.x), pose.yaw))
            if bearing > math.radians(30.):
                self._junction_alignment_goal = self._route_cache['goal']
                guarded = self._align_junction_route(pose, candidate, snapshot, mask)
            else:
                guarded = self._guard_tracking_route(pose, candidate, snapshot, mask)
        else:
            guarded = self._guard_tracking_route(pose, candidate, snapshot, mask)
        if guarded.should_stop or not self._usable(guarded, pose, snapshot, mask):
            rejection = guarded.reason
            self._restore_recovery_candidate_state(ownership)
            self._recovery_alternative_result = 'mission_route_rejected_before_commit'
            self._recovery_rejection = rejection
            return None
        self._recovery_alternative_result = 'mission_route_selected'
        self._recovery_rejection = None
        if (not self._explicit_return and not self._single_branch_return_latched
                and self._pending()):
            self._auto_return = False
        self._cancel_recovery(preserve_tracking=True)
        return guarded

    def _forward_recovery_layers(self, pose, snapshot, mask, *, sideways=False):
        """Current observed free space, with temporary execution failures cut out.

        A failed waypoint is not written as an obstacle into the map. The small
        planning exclusion only prevents repeatedly driving into the same local
        obstruction while another observed route is being considered.
        """
        allowed = mask.copy()
        rows, columns = np.ogrid[:snapshot.shape[0], :snapshot.shape[1]]
        source_origin = getattr(snapshot, 'source_origin_xy', snapshot.origin_xy)
        dr, dc = getattr(snapshot, 'source_offset_rc', (0, 0))
        xs = source_origin[0]+(columns+dc+.5)*snapshot.resolution_m
        ys = source_origin[1]+(rows+dr+.5)*snapshot.resolution_m
        dx, dy = xs-pose.x, ys-pose.y
        reach = self.continuous_config.forward_recovery_distance_m
        extent = max(1., reach+.35)
        allowed &= (np.abs(dx) <= extent) & (np.abs(dy) <= extent)
        if self._entry_active():
            travel, targets = self._entry_gate.masks(snapshot, pose)
            allowed &= travel
        else:
            targets = np.ones(snapshot.shape, dtype=bool)
        # The initial forward hemisphere is retained for the entire recovery
        # route, so target selection cannot turn into a new sweeping reference.
        yaw = pose.yaw if self._phase_origin is None else self._phase_origin[2]
        forward = dx*math.cos(yaw)+dy*math.sin(yaw)
        lateral = -dx*math.sin(yaw)+dy*math.cos(yaw)
        allowed &= forward >= -snapshot.resolution_m
        self._recovery_failed_targets = [item for item in self._recovery_failed_targets
                                        if item['retry_after_s'] > self._time]
        exclusion = np.zeros(snapshot.shape, dtype=bool)
        for item in self._recovery_failed_targets:
            exclusion |= ((xs-item['xy'][0])**2+(ys-item['xy'][1])**2
                          <= self.continuous_config.recovery_failed_target_radius_m**2)
        # Do not manufacture a disconnected start when a failed nearby target
        # overlaps the actual footprint. Its immediate neighbourhood is usable
        # only to leave that neighbourhood along an otherwise validated route.
        start_neighbourhood = dx*dx+dy*dy <= max(.08, snapshot.resolution_m*1.5)**2
        allowed &= ~exclusion | start_neighbourhood
        minimum = max(.12, self.continuous_config.progress_distance_m*1.5)
        if sideways:
            # This fallback admits a real observed 90-degree junction. Its path
            # still uses the unchanged inflated mask, never unknown or rearward
            # translation. The original recovery heading is retained while turning.
            targets &= (forward >= -1.e-9) & (dx*dx+dy*dy >= minimum**2)
        else:
            targets &= (forward >= minimum) & (np.abs(lateral) <= forward*math.tan(
                math.radians(self.continuous_config.forward_recovery_half_angle_deg)))
        targets &= (dx*dx+dy*dy <= (reach+snapshot.resolution_m)**2) & ~exclusion
        if self._course:
            for cell in np.argwhere(allowed):
                if not self.base.point_allowed(*snapshot.cell_to_world(cell)):
                    allowed[tuple(cell)] = False
        return allowed, targets, forward, lateral

    def _select_forward_recovery(self, pose, snapshot, mask, *, sideways=False):
        if sideways and self._entry_active():
            self._recovery_rejection = 'entry_forward_route_unavailable'
            return None
        allowed, targets, forward, lateral = self._forward_recovery_layers(
            pose, snapshot, mask, sideways=sideways)
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or not allowed[start]:
            return self._select_forward_escape(pose, snapshot, mask)
        search = self._route_search(pose, snapshot, allowed)
        if search is None:
            return None
        distance, _ = search
        cells = np.argwhere(targets & np.isfinite(distance))
        if not len(cells):
            if not sideways:
                return self._select_forward_recovery(pose, snapshot, mask, sideways=True)
            self._recovery_rejection = 'no_connected_observed_forward_or_side_target'
            return None
        # Prefer useful inward displacement and a short, gently bending route.
        scores = [(math.hypot(forward[tuple(c)], lateral[tuple(c)]) if sideways else
                   forward[tuple(c)]-.5*abs(lateral[tuple(c)]))-.10*distance[tuple(c)]
                  for c in cells]
        reason = 'continuous_observed_side_recovery' if sideways else 'continuous_forward_recovery'
        for index in np.argsort(scores)[::-1]:
            point = snapshot.cell_to_world(cells[index])
            result = self._route(pose, point, snapshot, allowed, reason, search=search)
            if result is not None:
                bearing = abs(angle_error(math.atan2(result.waypoint_xy[1]-pose.y,
                    result.waypoint_xy[0]-pose.x), pose.yaw))
                limit = math.pi/2 if sideways else math.radians(self.continuous_config.forward_recovery_half_angle_deg)
                if bearing > limit+1.e-9:
                    continue
                self._recovery_target = tuple(point)
                self._recovery_escape = False
                self._recovery_side_route = sideways
                self._recovery_rejection = None
                self._phase = 'forward'
                self._phase_since = self._time
                self._reset_translation_progress(pose)
                self._recovery_alignment_allowance = (self.continuous_config.alignment_grace_s
                                                       if bearing > math.radians(30.) else 0.)
                result = self._align_junction_route(pose, result, snapshot, allowed,
                    side_recovery=sideways, recovery_route=True)
                return result
        if not sideways:
            return self._select_forward_recovery(pose, snapshot, mask, sideways=True)
        self._recovery_rejection = 'no_executable_observed_forward_or_side_waypoint'
        return None

    def _escape_point_allowed(self, point):
        commitment = self._branch_commitment
        if commitment is not None and commitment['blocked_since_s'] is not None:
            origin = self._phase_origin
            if origin is not None and ((point[0]-origin[0])*math.cos(origin[2])
                    + (point[1]-origin[1])*math.sin(origin[2])) < -1.e-9:
                return False
        return (self._entry_gate.travel_point_allowed(point)
                and (not self._course or self.base.point_allowed(*point)))

    def _forward_escape_valid(self, pose, target, snapshot):
        if self._entry_active():
            cell = snapshot.world_to_cell(target)
            if cell is None or not self._entry_gate.masks(snapshot, pose)[1][cell]:
                return None
        if self.continuous_config.oriented_footprint_enabled:
            yaw = math.atan2(target[1]-pose.y, target[0]-pose.x)
            observed = (snapshot.classification == FREE) & snapshot.observed
            # Reject infeasible candidates BEFORE selecting an escape target.
            if (not self._turn_clear(snapshot, observed, pose, yaw)
                    or not self._arc_clear(snapshot, observed, replace(pose, yaw=yaw), target)):
                return None
        return observed_clearance_escape(snapshot, (pose.x, pose.y), target,
            self.config.traversability.robot_radius_m+FORWARD_ESCAPE_RESERVE_M,
            self._escape_point_allowed)

    def _forward_escape_decision(self, pose, snapshot):
        target = self._recovery_target
        yaw = math.atan2(target[1]-pose.y, target[0]-pose.x)
        # The ordinary controller follows a pure-pursuit arc for off-axis
        # waypoints. A relaxed-inflation escape has only proved a straight
        # segment, so issue a waypoint exactly on the current measured heading
        # and verify that actual segment again. The forward_straight controller
        # also checks its newer pose, then forces zero yaw velocity or waits.
        length = min(.25, math.dist((pose.x, pose.y), target))
        straight = (pose.x+length*math.cos(pose.yaw), pose.y+length*math.sin(pose.yaw))
        if (abs(angle_error(yaw, pose.yaw)) <= math.radians(3.)
                and self._forward_escape_valid(pose, straight, snapshot) is not None):
            # Tiny verified heading correction can place us beside the original
            # centreline. Keep its endpoint stable, but validate the segment we
            # actually execute; forcing a tangent back to that exact old line
            # could decrease clearance and spuriously fail a safe escape.
            self._route_revalidated = True
            self._revalidation_stamp_s = self._last_sensor_stamp
            return self._motion(pose, 'continuous_forward_clearance_escape', straight,
                                mode='forward_straight')
        if self._forward_escape_valid(pose, target, snapshot) is None:
            return None
        self._route_revalidated = True
        self._revalidation_stamp_s = self._last_sensor_stamp
        # A safe endpoint is not a failed route merely because the current
        # heading's ray is unsafe. Keep the endpoint while completing alignment.
        # A tangent (exactly 90-degree) escape can lie on the boundary of the
        # safe heading interval. Prefer its tiny, independently validated inner
        # neighbourhood so real yaw tolerance need not achieve exact equality.
        heading = self._recovery_escape_heading
        if heading is None or abs(angle_error(heading, yaw)) > math.radians(2.):
            heading = yaw
            for offset in (0., 1., -1., 2., -2.):
                candidate = yaw+math.radians(offset)
                if all(self._forward_escape_valid(pose,
                    (pose.x+length*math.cos(candidate+math.radians(delta)),
                     pose.y+length*math.sin(candidate+math.radians(delta))), snapshot) is not None
                    for delta in (0., -.5, .5)):
                    heading = candidate
                    break
            self._recovery_escape_heading = heading
        decision = self._motion(pose, 'continuous_forward_clearance_align',
                                mode='turn_in_place', yaw=heading)
        return replace(decision, target_yaw_tolerance_rad=math.radians(.25))

    def _select_forward_escape(self, pose, snapshot, mask):
        start = snapshot.world_to_cell((pose.x, pose.y))
        if start is None or mask[start] or snapshot.classification[start] != FREE:
            self._recovery_rejection = 'escape_start_not_observed_free_or_not_inflated'
            return None
        if not inflate_occupied(snapshot, self.config.traversability)[start]:
            self._recovery_rejection = 'escape_start_not_in_occupied_inflation'
            return None
        entry_targets = self._entry_gate.masks(snapshot, pose)[1]
        choices = []
        for angle in (0., 15., -15., 30., -30., 45., -45., 60., -60., 75., -75., 90., -90.):
            if abs(angle) < 90. and abs(angle) > self.continuous_config.forward_recovery_half_angle_deg:
                continue
            yaw = pose.yaw+math.radians(angle)
            for length in (.25, .20, .15, .10):
                target = (pose.x+length*math.cos(yaw), pose.y+length*math.sin(yaw))
                cell = snapshot.world_to_cell(target)
                if cell is None or not entry_targets[cell]:
                    continue
                if any(math.dist(target, item['xy']) <= self.continuous_config.recovery_failed_target_radius_m
                       for item in self._recovery_failed_targets):
                    continue
                clearance = self._forward_escape_valid(pose, target, snapshot)
                if clearance is not None:
                    choices.append((clearance[1]+.10*length*math.cos(math.radians(angle)), target))
        if not choices:
            self._recovery_rejection = 'no_observed_disk_safe_improving_escape'
            return None
        _, self._recovery_target = max(choices, key=lambda item: item[0])
        self._phase, self._recovery_escape = 'forward', True
        self._recovery_escape_heading = None
        self._recovery_side_route = False
        self._recovery_rejection = None
        self._phase_since = self._time
        self._reset_translation_progress(pose)
        self._recovery_alignment_allowance = self.continuous_config.alignment_grace_s
        self._invalidate_route('forward_clearance_escape')
        return self._forward_escape_decision(pose, snapshot)

    def _start_recovery(self, pose, snapshot, mask, due_to_block, failed_decision=None):
        self._tracking_action = None
        self._junction_alignment_goal = None
        self._remember_failed_turn(pose, failed_decision)
        self._phase_origin = (pose.x, pose.y, pose.yaw)
        # Keep recovery owned by the branch that was already selected.  The
        # field-proven planner can see one-frame turn/sweep blocks at a cave
        # entrance; moving along the body's current heading here abandons the
        # admitted route and can exhaust unrelated recovery targets.
        if self._branch_commitment is not None and not self._explicit_return:
            self._phase_origin = (pose.x, pose.y, self._branch_commitment['heading_rad'])
        self._phase = 'waiting'
        self._phase_since = self._time
        self._recovery_due_to_block = due_to_block
        self._recovery_target = None
        self._recovery_escape = False
        self._recovery_side_route = False
        self._recovery_escape_heading = None
        self._recovery_search_after = self._time
        if (not due_to_block and failed_decision is not None
                and failed_decision.motion_mode == 'track'):
            self._quarantine_recovery_target(failed_decision.waypoint_xy)
        self._invalidate_route('forward_recovery_started')

    def _fail_forward_recovery(self, pose, reason):
        self._tracking_action = None
        self._quarantine_recovery_target(self._recovery_target)
        self._recovery_failure_count += 1
        self._recovery_cycles += 1
        self._recovery_target = None
        self._recovery_escape = False
        self._recovery_side_route = False
        self._recovery_escape_heading = None
        self._phase = 'waiting'
        self._recovery_wait_reason = reason
        self._recovery_search_after = self._time
        self._invalidate_route('forward_recovery_target_failed')
        # Executed recovery failures retain their existing bounded progress/
        # timeout evidence. Do not reset that debt with a new observation timer.
        if self._recovery_cycles >= self.continuous_config.recovery_cycles_before_defer:
            deferred_id = self._defer_selected()
            branch_id = (deferred_id if deferred_id is not None else
                         None if self._last_completed_branch is None else
                         self._last_completed_branch['id'])
            self._seed_single_branch_terminal_proof(pose, reason, branch_id)
            self._recovery_retry_after = self._time+self.continuous_config.recovery_retry_s
            self._recovery_cycles = 0
        self._reset_translation_progress(pose)

    def _release_rejected_forward_recovery(self, pose, result):
        """Drop an unexecutable preview without charging an executed failure."""
        target = self._recovery_target
        self._tracking_action = None
        self._junction_alignment_goal = None
        self._quarantine_recovery_target(target)
        self._recovery_rejection = result.reason
        self._recovery_target = None
        self._recovery_escape = False
        self._recovery_side_route = False
        self._recovery_escape_heading = None
        self._recovery_alignment_allowance = 0.
        self._phase = 'waiting'
        self._phase_since = self._time
        self._recovery_wait_reason = result.reason
        # A fresh scan may immediately try another mission route. The rejected
        # point remains quarantined, so this cannot re-admit the same action.
        self._recovery_search_after = self._time
        self._invalidate_route('forward_recovery_geometry_rejected')
        self._reset_translation_progress(pose)

    def _recent_completed_branch_exit(self, pose):
        """Return fresh physical-terminal evidence, never a junction failure.

        Frontier endpoints can disappear as the last wall is observed.  That
        completion is useful for a short time near the same measured pose; it
        must not later convert an unrelated junction alignment failure into a
        dead-end turn.
        """
        # An explicit pending transaction has already captured the original
        # task, approach and trail index.  It remains the owner while forward
        # recovery advances beyond that task; ordinary age/distance expiry
        # would hand the branch to a newly generated frontier midway through.
        item = self._branch_exit_pending
        if item is not None:
            return item
        item = self._last_completed_branch
        if (item is None or item.get('branch_exit_consumed', False)
                or item.get('reason') not in BRANCH_EXIT_COMPLETION_REASONS
                or not item.get('physical_exit_candidate', True)
                or item.get('pose_xy') is None):
            return None
        maximum_age = max(8.,
            self.continuous_config.single_branch_terminal_confirm_s+3.)
        maximum_distance = max(.75,
            self.continuous_config.forward_recovery_distance_m+.25)
        if (self._time-float(item['completed_s']) > maximum_age
                or math.dist((pose.x, pose.y), item['pose_xy']) > maximum_distance):
            return None
        return item

    def _branch_exit_context(self, pose):
        """Return identity/anchor context only after geometry asks for it.

        Observation tasks may be replaced many times while the dog follows one
        physical corridor.  None of those replacements proves a dead end.  Once
        the current scan and route search do prove a terminal, however, retain
        the most useful task anchor for diagnostics and trail handoff.  A
        synthetic home-anchored record keeps the physical proof usable even if
        the final frontier disappeared more than one local-replan window ago.
        """
        recent = self._recent_completed_branch_exit(pose)
        if recent is not None:
            return deepcopy(recent)
        commitment = self._branch_commitment
        if commitment is not None:
            return dict(id=commitment.get('id'),
                reason='persistent_closed_front_without_forward_route',
                completed_s=self._time,
                pose_xy=[float(pose.x), float(pose.y)],
                trail_index=max(0, len(self._actual_trail)-1),
                approach_xy=list(commitment.get('approach_xy', ())),
                approach_trail_index=commitment.get(
                    'approach_trail_index', max(0, len(self._actual_trail)-1)),
                heading_rad=commitment.get('heading_rad'),
                target_xy=list(commitment.get('target_xy', ())))
        last = self._last_completed_branch
        if (last is not None and not last.get('branch_exit_consumed', False)
                and last.get('reason') in BRANCH_EXIT_COMPLETION_REASONS):
            return deepcopy(last)
        anchor = 0
        if self._actual_trail and self._home is not None:
            anchor = min(range(len(self._actual_trail)),
                key=lambda index: (math.dist(self._actual_trail[index], self._home),
                                   index))
        approach = (list(self._actual_trail[anchor]) if self._actual_trail else
                    ([] if self._home is None else list(self._home)))
        return dict(id=('physical_terminal_%d' %
                        (len(self._completed_branch_exits)+1)),
            reason='persistent_closed_front_without_forward_route',
            completed_s=self._time,
            pose_xy=[float(pose.x), float(pose.y)],
            trail_index=max(0, len(self._actual_trail)-1),
            approach_xy=approach, approach_trail_index=anchor,
            heading_rad=float(pose.yaw), target_xy=[])

    def _branch_exit_terminal_eligible(self, pose):
        """Whether a completed branch may own a multi-branch exit turn."""
        return (not self._course
            and not self.continuous_config.single_branch_return_enabled
            and self.continuous_config.required_physical_branch_exits > 0
            and len(self._completed_branch_exits)
                < self.continuous_config.required_physical_branch_exits
            and not self._branch_exit_turn_latched
            and self._branch_exit_return is None
            and not self._explicit_return and not self._auto_return
            and not self._failsafe_return_latched
            and self._activation_session_started and self._startup_complete
            and not self._entry_active() and self._first_branch_committed
            and self._ever_departed and self._home is not None
            and math.dist((pose.x, pose.y), self._home)
                >= self.config.return_min_departure_m)

    def _physical_terminal_observation_ready(self):
        """Legacy low-information gate used by explicit single-branch mode."""
        required = self.continuous_config.physical_terminal_min_forward_beams
        observed = int(self._input_diagnostics.get('finite_forward_beams', 0))
        return observed >= required

    def _branch_exit_wall_observation_ready(self):
        """Require a covered, predominantly short-return front wall.

        Side walls can easily supply twenty finite returns while the corridor
        ahead is still open.  A physical terminal therefore needs both sides of
        the +/-30 degree sector sampled and at least 80 percent of the complete
        sector returning inside the configured dead-end distance.  Route
        exhaustion remains a separate requirement in
        :meth:`_branch_exit_terminal_ready`.
        """
        return bool(self._input_diagnostics.get(
            'physical_terminal_wall_observed', False))

    def _seed_branch_exit_terminal_proof(self, pose, reason):
        item = self._branch_exit_context(pose)
        if (reason not in SINGLE_BRANCH_TERMINAL_REASONS
                or not self._branch_exit_terminal_eligible(pose)
                or not self._branch_exit_wall_observation_ready()
                or self._last_sensor_stamp is None):
            self._branch_exit_terminal_proof = None
            return
        self._branch_exit_terminal_proof = dict(
            branch_id=item['id'], started_s=self._time,
            last_scan_stamp_s=self._last_sensor_stamp, distinct_scans=1,
            last_reason=reason, terminal_xy=list(item['pose_xy']),
            record=deepcopy(item),
            finite_forward_beams=int(
                self._input_diagnostics.get('finite_forward_beams', 0)),
            front_wall_hit_ratio=float(self._input_diagnostics.get(
                'physical_terminal_wall_hit_ratio', 0.)),
            required_forward_beams=(
                self.continuous_config.physical_terminal_min_forward_beams),
            distance_from_home_m=math.dist((pose.x, pose.y), self._home))

    def _branch_exit_terminal_ready(self, pose, recovery):
        """Confirm one physical branch end without ending the whole mission."""
        proof = self._branch_exit_terminal_proof
        terminal_frame = (self._branch_exit_terminal_eligible(pose)
            and self._phase == 'waiting' and recovery is not None
            and recovery.should_stop
            and recovery.reason in SINGLE_BRANCH_TERMINAL_REASONS
            and self._branch_exit_wall_observation_ready()
            and self._last_sensor_stamp is not None)
        if not terminal_frame:
            self._branch_exit_terminal_proof = None
            return False
        if proof is None:
            self._seed_branch_exit_terminal_proof(pose, recovery.reason)
            return False
        if proof['last_scan_stamp_s'] != self._last_sensor_stamp:
            proof['last_scan_stamp_s'] = self._last_sensor_stamp
            proof['distinct_scans'] += 1
        proof['last_reason'] = recovery.reason
        proof['finite_forward_beams'] = int(
            self._input_diagnostics.get('finite_forward_beams', 0))
        proof['front_wall_hit_ratio'] = float(self._input_diagnostics.get(
            'physical_terminal_wall_hit_ratio', 0.))
        proof['elapsed_s'] = max(0., self._time-proof['started_s'])
        proof['distance_from_home_m'] = math.dist((pose.x, pose.y), self._home)
        return (proof['distinct_scans']
                    >= self.continuous_config.single_branch_terminal_min_scans
                and proof['elapsed_s']
                    >= self.continuous_config.single_branch_terminal_confirm_s)

    def _branch_exit_record_from_active_turn(self, pose, reason):
        """Attach a real base dead-end turnaround to the same exit ledger."""
        if (self.continuous_config.required_physical_branch_exits <= 0
                or self.continuous_config.single_branch_return_enabled
                or not str(reason).startswith('turnaround')
                or getattr(self.base, '_return_trigger', None)
                    != 'persistent_closed_front_without_forward_route'):
            return None
        if (self._course or self._explicit_return
                or self._auto_return or not self._ever_departed
                or self._home is None
                or math.dist((pose.x, pose.y), self._home)
                    < self.config.return_min_departure_m):
            return None
        context = self._branch_exit_context(pose)
        context['reason'] = str(reason)
        return self._terminalize_branch_exit_record(context, pose)

    def _terminalize_branch_exit_record(self, record, pose):
        """Bind task evidence to the physical pose where the dead end proved."""
        result = dict(record)
        old = result.get('pose_xy')
        if old is not None and 'task_completion_xy' not in result:
            result['task_completion_xy'] = list(old)
        result['pose_xy'] = [float(pose.x), float(pose.y)]
        terminal = max(0, len(self._actual_trail)-1)
        result['trail_index'] = terminal
        if self._actual_trail:
            original = min(max(0, int(result.get(
                'approach_trail_index', terminal))), terminal)
            # The observation task can finish only centimetres before the
            # physical wall.  Such a task anchor is not a junction handoff.
            # Freeze enough of the already executed corridor to guarantee a
            # real post-turn translation before the branch is counted.
            minimum = (self.config.branch_junction_tolerance_m
                       + self.continuous_config.failsafe_trail_lookahead_m)
            candidate, arc = terminal, 0.
            while candidate > 0 and arc < minimum:
                arc += math.dist(self._actual_trail[candidate],
                                 self._actual_trail[candidate-1])
                candidate -= 1
            anchor = min(original, candidate)
            if anchor != original:
                result.setdefault('task_approach_trail_index', original)
                if result.get('approach_xy'):
                    result.setdefault('task_approach_xy',
                                      list(result['approach_xy']))
            result['approach_trail_index'] = anchor
            result['approach_xy'] = list(self._actual_trail[anchor])
            result['branch_exit_min_retrace_m'] = float(minimum)
            result['branch_exit_retrace_arc_m'] = float(sum(
                math.dist(self._actual_trail[index],
                          self._actual_trail[index-1])
                for index in range(anchor+1, terminal+1)))
        return result

    def _start_branch_exit_return(self, record, pose, snapshot, mask):
        """Freeze the pre-turn trail and drive forward toward the branch exit."""
        trail = [tuple(map(float, point)) for point in self._actual_trail]
        current = (float(pose.x), float(pose.y))
        if len(trail) < 2:
            return self._wait('continuous_branch_exit_trail_unavailable')
        terminal = min(max(0, int(record.get(
            'trail_index', len(trail)-1))), len(trail)-1)
        if terminal < 1:
            return self._wait('continuous_branch_exit_trail_unavailable')
        anchor = min(max(0, int(record.get('approach_trail_index', 0))),
                     terminal-1)

        # A non-centred gait can translate the body during its 180-degree turn.
        # Select an earlier pre-turn point when that drift leaves the saved
        # approach inside the handoff radius.  The turn trajectory itself is
        # deliberately excluded from the frozen exit route.
        minimum_arc = (self.config.branch_junction_tolerance_m
                       + self.continuous_config.failsafe_trail_lookahead_m)
        minimum_separation = (max(.25, self.config.branch_junction_tolerance_m)
                              + self.continuous_config.progress_distance_m)
        candidate, arc = terminal, 0.
        while candidate > 0:
            arc += math.dist(trail[candidate], trail[candidate-1])
            candidate -= 1
            if (arc >= minimum_arc
                    and math.dist(current, trail[candidate])
                        >= minimum_separation):
                break
        anchor = min(anchor, candidate)
        frozen = tuple(trail[anchor:terminal+1])
        if len(frozen) < 2:
            return self._wait('continuous_branch_exit_trail_unavailable')

        # Keep the physical terminal and the branch trail immutable, but retain
        # the measured centre trace produced by the non-centred 180-degree gait
        # as a separate one-time rejoin path.  Replaying this short trace in
        # reverse avoids snapping across a wall or demanding another large
        # in-place turn when the gait translated the body away from the
        # pre-turn trail.  It is never counted as branch-exit progress itself.
        recorded_post_turn_points = trail[terminal+1:]
        turn_trace = []
        for point in trail[terminal:]:
            if not turn_trace or math.dist(turn_trace[-1], point) >= .015:
                turn_trace.append(point)
        if not turn_trace or math.dist(turn_trace[-1], current) >= .015:
            turn_trace.append(current)
        ordinary_tolerance = max(
            .35, self.continuous_config.footprint_width_m+.10)
        turn_trace_active = (bool(recorded_post_turn_points)
            and len(turn_trace) >= 2
            and math.dist(current, frozen[-1]) > ordinary_tolerance)
        # Start at the physical terminal.  The decision loop's bounded 0.8 m
        # projection absorbs ordinary turn translation without jumping across
        # a self-intersection to an older, spatially nearby trail segment.
        cursor = len(frozen)-1
        active_record = dict(record)
        active_record['approach_trail_index'] = anchor
        active_record['approach_xy'] = list(trail[anchor])
        self._branch_exit_return = dict(
            policy='branch-exit-executed-trail-v1', path_xy=frozen,
            cursor=cursor, target_index=None, goal_xy=frozen[0],
            turn_trace_xy=tuple(turn_trace),
            turn_trace_active=turn_trace_active,
            turn_trace_cursor=(len(turn_trace)-1 if turn_trace else None),
            turn_trace_target_index=None,
            anchor_trail_index=anchor, terminal_trail_index=terminal,
            record=active_record, started_s=self._time,
            progress_active=False, progress_xy=current,
            progress_yaw=float(pose.yaw),
            progress_cursor=cursor, progress_s=self._time)
        self._branch_exit_turn_latched = False
        self._cancel_recovery()
        self._invalidate_route('branch_exit_trail_started')
        self._clear_base_local_action()
        return self._branch_exit_return_decision(pose, snapshot, mask)

    def _branch_exit_turn_trace_decision(self, pose, snapshot, mask):
        """Rejoin the pre-turn trail over the actually executed gait trace."""
        state = self._branch_exit_return
        if state is None or not state.get('turn_trace_active', False):
            return None
        trace = state.get('turn_trace_xy') or ()
        cursor = int(state.get('turn_trace_cursor', len(trace)-1))
        if len(trace) < 2 or cursor <= 0:
            state['turn_trace_active'] = False
            state['turn_trace_cursor'] = 0
            state['turn_trace_target_index'] = None
            return None

        lower = cursor
        along = 0.
        while lower > 0 and along < .40:
            along += math.dist(trace[lower], trace[lower-1])
            lower -= 1
        nearest = min(range(lower, cursor+1),
            key=lambda index: math.dist((pose.x, pose.y), trace[index]))
        track_tolerance = max(
            .35, self.continuous_config.footprint_width_m+.10)
        if math.dist((pose.x, pose.y), trace[nearest]) > track_tolerance:
            return self._wait('continuous_branch_exit_turn_trace_off_path')
        cursor = min(cursor, nearest)
        state['turn_trace_cursor'] = cursor
        if (cursor <= 0
                or math.dist((pose.x, pose.y), trace[0]) <= .08):
            state['turn_trace_active'] = False
            state['turn_trace_cursor'] = 0
            state['turn_trace_target_index'] = None
            state.update(progress_active=False,
                         progress_xy=(float(pose.x), float(pose.y)),
                         progress_yaw=float(pose.yaw),
                         progress_cursor=int(state['cursor']),
                         progress_s=self._time)
            return None

        point = (float(pose.x), float(pose.y))
        progressed = (math.dist(point, state['progress_xy'])
                      >= self.continuous_config.progress_distance_m
                      or cursor < state.get('turn_trace_progress_cursor', cursor+1)
                      or abs(angle_error(pose.yaw, state['progress_yaw']))
                          >= math.radians(5.))
        if not self.control_active:
            state.update(progress_active=False, progress_xy=point,
                         progress_yaw=float(pose.yaw),
                         turn_trace_progress_cursor=cursor,
                         progress_s=self._time)
        elif not state['progress_active'] or progressed:
            state.update(progress_active=True, progress_xy=point,
                         progress_yaw=float(pose.yaw),
                         turn_trace_progress_cursor=cursor,
                         progress_s=self._time)
        elif self._time-state['progress_s'] >= self.continuous_config.stuck_s:
            return self._wait('continuous_branch_exit_turn_trace_stalled')

        target_index = cursor-1
        travelled = (math.dist((pose.x, pose.y), trace[cursor])
                     + math.dist(trace[cursor], trace[target_index]))
        lookahead = min(.15, self.continuous_config.failsafe_trail_lookahead_m)
        minimum = max(.08,
            self.continuous_config.arrival_stop_slack_m+.02)
        while target_index > 0:
            next_distance = math.dist(trace[target_index], trace[target_index-1])
            if (travelled >= minimum
                    and travelled+next_distance > lookahead):
                break
            travelled += next_distance
            target_index -= 1
        state['turn_trace_target_index'] = target_index
        state['target_index'] = None
        route = [(float(pose.x), float(pose.y))]
        route.extend(trace[index]
                     for index in range(cursor, target_index-1, -1))
        return self._motion(
            pose, BRANCH_EXIT_TURN_TRACE_RETURN_REASON,
            trace[target_index], np.asarray(route, dtype=float), mode='track')

    def _complete_branch_exit_return(self, pose, snapshot, mask):
        state = self._branch_exit_return
        self._branch_exit_return = None
        self._branch_exit_pending = None
        self._branch_exit_turn_latched = False
        self._branch_exit_terminal_proof = None
        self._selected_id = None
        self._branch_commitment = None
        self._cancel_recovery()
        self._invalidate_route('branch_exit_handoff')
        self._clear_base_local_action()
        if self._record_completed_branch_exit(state['record'], pose):
            return self._failsafe_home_decision(pose, snapshot, mask)
        return self._wait(BRANCH_EXIT_HANDOFF_REASON)

    def _branch_exit_return_decision(self, pose, snapshot, mask):
        """Drive forward over the frozen branch trail after the locked turn."""
        state = self._branch_exit_return
        if state is None:
            return None
        if state.get('turn_trace_active', False):
            decision = self._branch_exit_turn_trace_decision(
                pose, snapshot, mask)
            if decision is not None:
                return decision
        goal = state['goal_xy']
        tolerance = max(.25, self.config.branch_junction_tolerance_m)
        path = state['path_xy']
        cursor = int(state['cursor'])
        lower = cursor
        along = 0.
        while lower > 0 and along < .80:
            along += math.dist(path[lower], path[lower-1])
            lower -= 1
        nearest = min(range(lower, cursor+1),
            key=lambda index: math.dist((pose.x, pose.y), path[index]))
        track_tolerance = max(.35, self.continuous_config.footprint_width_m+.10)
        if math.dist((pose.x, pose.y), path[nearest]) > track_tolerance:
            return self._wait('continuous_branch_exit_trail_off_path')
        cursor = min(cursor, nearest)
        state['cursor'] = cursor
        if (cursor <= 0
                and math.dist((pose.x, pose.y), goal) <= tolerance):
            return self._complete_branch_exit_return(pose, snapshot, mask)

        point = (float(pose.x), float(pose.y))
        progressed = (math.dist(point, state['progress_xy'])
                      >= self.continuous_config.progress_distance_m
                      or cursor < state['progress_cursor']
                      or abs(angle_error(pose.yaw, state['progress_yaw']))
                          >= math.radians(5.))
        if not self.control_active:
            state.update(progress_active=False, progress_xy=point,
                         progress_yaw=float(pose.yaw),
                         progress_cursor=cursor, progress_s=self._time)
        elif not state['progress_active'] or progressed:
            state.update(progress_active=True, progress_xy=point,
                         progress_yaw=float(pose.yaw),
                         progress_cursor=cursor, progress_s=self._time)
        elif self._time-state['progress_s'] >= self.continuous_config.stuck_s:
            return self._wait('continuous_branch_exit_trail_stalled')
        if cursor <= 0:
            target_index = 0
        else:
            target_index = cursor-1
            travelled = math.dist((pose.x, pose.y), path[cursor])
            while target_index > 0:
                next_distance = math.dist(path[target_index], path[target_index-1])
                if (travelled+next_distance
                        > self.continuous_config.failsafe_trail_lookahead_m):
                    break
                travelled += next_distance
                target_index -= 1
        state['target_index'] = target_index
        route = [(float(pose.x), float(pose.y))]
        route.extend(path[index] for index in range(cursor, target_index-1, -1))
        return self._motion(pose, BRANCH_EXIT_TRAIL_RETURN_REASON,
                            path[target_index], np.asarray(route, dtype=float),
                            mode='track')

    def _record_completed_branch_exit(self, record, pose):
        """Count spatially distinct physical terminals after their turn ends."""
        terminal = tuple(record.get('pose_xy') or (pose.x, pose.y))
        merge = max(.60, self.continuous_config.branch_merge_radius_m)
        if not any(math.dist(terminal, item['terminal_xy']) <= merge
                   for item in self._completed_branch_exits):
            completed = dict(branch_id=record.get('id'),
                terminal_xy=[float(terminal[0]), float(terminal[1])],
                completed_s=self._time,
                source_reason=record.get('reason'))
            self._completed_branch_exits.append(completed)
        if (self._last_completed_branch is not None
                and self._last_completed_branch.get('id') == record.get('id')):
            self._last_completed_branch['branch_exit_consumed'] = True
        for item in self._ledger:
            if item.get('id') == record.get('id') and item.get('status') != 'visited':
                item['status'] = 'resolved_observation'
                item['resolved_s'] = self._time
                item['resolution_reason'] = 'physical_branch_exit_completed'
        required = self.continuous_config.required_physical_branch_exits
        if required > 0 and len(self._completed_branch_exits) >= required:
            self._latch_failsafe_return(
                pose, 'required_physical_branches_completed')
            return True
        return False

    def _latch_branch_exit_turn(self, pose, reason):
        """Own one 180-degree exit, but keep remaining branches available."""
        proof = dict(self._branch_exit_terminal_proof or {})
        item = deepcopy(proof.pop('record', None) or
                        self._branch_exit_context(pose))
        record = self._terminalize_branch_exit_record(item or {}, pose)
        self._branch_exit_trigger = dict(proof,
            reason=reason, confirmed_s=self._time,
            pose_xy=[float(pose.x), float(pose.y)],
            branch_id=record.get('id'))
        self._branch_exit_terminal_proof = None
        self._branch_exit_turn_latched = True
        self._branch_exit_pending = None
        if item is not None:
            item['branch_exit_consumed'] = True
        selected = self._selected_id
        for task in self._ledger:
            if task['id'] == selected and task['status'] == 'pending':
                task['status'] = 'deferred'
                task['attempts'] += 1
                task['retry_after_s'] = self._time+self.continuous_config.branch_retry_s
                task['last_failure'] = 'physical_branch_terminal_exit'
        self._selected_id = None
        self._branch_commitment = None
        self._invalidate_route('physical_branch_terminal_confirmed')
        self._cancel_recovery()
        self._clear_base_local_action()
        exit_target = record.get('approach_xy') or self._home
        exit_bearing = math.atan2(exit_target[1]-pose.y, exit_target[0]-pose.x)
        direction = 1 if angle_error(exit_bearing, pose.yaw) >= 0. else -1
        target_yaw = pose.yaw+direction*math.pi
        target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))
        self._turn_staging = dict(phase='turn',
            goal_xy=(float(pose.x), float(pose.y)),
            turn_origin_xy=(float(pose.x), float(pose.y)),
            target_yaw=float(target_yaw), direction=int(direction),
            reason=BRANCH_EXIT_DIRECT_TURN_REASON,
            owner=('physical_branch_terminal', record.get('id')),
            policy=BRANCH_EXIT_DIRECT_TURN_POLICY,
            branch_exit_record=record)

    def _single_branch_terminal_eligible(self, pose):
        """Whether terminal evidence can belong to an actually entered branch."""
        return (not self._course
            and self.continuous_config.single_branch_return_enabled
            and not self._single_branch_return_latched
            and not self._explicit_return
            and self._activation_session_started
            and self._startup_complete
            and not self._entry_active()
            and self._first_branch_committed
            and self._ever_departed
            and self._home is not None
            and math.dist((pose.x, pose.y), self._home)
                >= self.config.return_min_departure_m)

    def _single_branch_candidate_id(self):
        """Best truthful identity for the one branch currently being proved."""
        if self._branch_commitment is not None:
            return self._branch_commitment.get('id')
        if self._selected_id is not None:
            return self._selected_id
        if self._last_completed_branch is not None:
            return self._last_completed_branch.get('id')
        return None

    def _seed_single_branch_terminal_proof(self, pose, reason, branch_id):
        """Start a bounded proof after recovery exhausts or has no target.

        Merely losing a frontier, waiting at the entrance, or seeing one blocked
        frame cannot complete this timer.  The branch must have been committed,
        the robot must have departed, and fresh frames can still reopen a
        physical forward recovery before confirmation finishes.
        """
        if (branch_id is None or reason not in SINGLE_BRANCH_TERMINAL_REASONS
                or not self._single_branch_terminal_eligible(pose)
                or not self._physical_terminal_observation_ready()
                or self._last_sensor_stamp is None):
            self._single_branch_terminal_proof = None
            return
        self._single_branch_terminal_proof = dict(
            branch_id=branch_id,
            started_s=self._time,
            last_scan_stamp_s=self._last_sensor_stamp,
            distinct_scans=1,
            last_reason=reason,
            finite_forward_beams=int(
                self._input_diagnostics.get('finite_forward_beams', 0)),
            required_forward_beams=(
                self.continuous_config.physical_terminal_min_forward_beams),
            distance_from_home_m=math.dist((pose.x, pose.y), self._home))

    def _single_branch_terminal_ready(self, pose, recovery):
        """Confirm a terminal across time and distinct sensor frames."""
        proof = self._single_branch_terminal_proof
        if self._single_branch_return_latched:
            return False
        terminal_frame = (self._single_branch_terminal_eligible(pose)
            and self._phase == 'waiting'
            and recovery is not None and recovery.should_stop
            and recovery.reason in SINGLE_BRANCH_TERMINAL_REASONS
            and self._physical_terminal_observation_ready()
            and self._last_sensor_stamp is not None)
        if not terminal_frame:
            # A route or recovery motion becoming executable disproves the
            # candidate.  A later exhausted recovery must earn fresh evidence.
            self._single_branch_terminal_proof = None
            return False
        if proof is None:
            self._seed_single_branch_terminal_proof(
                pose, recovery.reason, self._single_branch_candidate_id())
            return False
        proof = self._single_branch_terminal_proof
        if proof is None:
            return False
        if proof['last_scan_stamp_s'] != self._last_sensor_stamp:
            proof['last_scan_stamp_s'] = self._last_sensor_stamp
            proof['distinct_scans'] += 1
        proof['last_reason'] = recovery.reason
        proof['finite_forward_beams'] = int(
            self._input_diagnostics.get('finite_forward_beams', 0))
        proof['elapsed_s'] = max(0., self._time-proof['started_s'])
        proof['distance_from_home_m'] = math.dist((pose.x, pose.y), self._home)
        return (proof['distinct_scans']
                    >= self.continuous_config.single_branch_terminal_min_scans
                and proof['elapsed_s']
                    >= self.continuous_config.single_branch_terminal_confirm_s)

    def _latch_single_branch_return(self, pose, reason):
        """Give the recorded home route exclusive ownership of the mission."""
        proof = dict(self._single_branch_terminal_proof or {})
        self._single_branch_return_trigger = dict(proof,
            reason=reason, confirmed_s=self._time,
            pose_xy=[float(pose.x), float(pose.y)])
        self._single_branch_terminal_proof = None
        self._single_branch_return_latched = True
        self._auto_return = True
        self._mission_result = None
        self._selected_id = None
        self._branch_commitment = None
        self._turn_staging = None
        self._invalidate_route('single_branch_terminal_confirmed')
        self._cancel_recovery()
        self._clear_base_local_action()
        # The mission contract is intentionally simple: once the selected
        # branch terminal is confirmed, turn around exactly once and then plan
        # home.  The target is locked in the localization frame so subsequent
        # frontier changes cannot replace or reverse it halfway through.
        home_bearing = math.atan2(self._home[1]-pose.y, self._home[0]-pose.x)
        direction = 1 if angle_error(home_bearing, pose.yaw) >= 0. else -1
        target_yaw = pose.yaw+direction*math.pi
        target_yaw = math.atan2(math.sin(target_yaw), math.cos(target_yaw))
        self._turn_staging = dict(
            phase='turn',
            goal_xy=(float(pose.x), float(pose.y)),
            turn_origin_xy=(float(pose.x), float(pose.y)),
            target_yaw=float(target_yaw),
            direction=int(direction),
            reason=SINGLE_BRANCH_DIRECT_TURN_REASON,
            owner=('single_branch_terminal', reason),
            policy=SINGLE_BRANCH_DIRECT_TURN_POLICY)

    def _defer_selected(self):
        if self._preactivation_ledger_locked():
            return None
        selected = self._selected_id
        deferred_id = None
        if self._course and selected is None:
            index = getattr(self.base, '_course_index', 0)
            selected = 'course_right' if index in (0, 1, 2) else 'course_left'
        for item in self._ledger:
            if item['id'] == selected and item['status'] != 'visited':
                deferred_id = item['id']
                item['status'] = 'deferred'
                item['attempts'] += 1
                item['retry_after_s'] = self._time+self.continuous_config.branch_retry_s
                item['last_failure'] = 'recovery_exhausted_temporarily_unreachable'
                if not self._course and self._branch_commitment is not None:
                    self._save_blocked_branch_approach(item)
                    item['blocked_branch_obligation'] = True
                    item['blocked_confirmed_s'] = self._time
                    item['blocked_evidence'] = self._route_block_evidence
                    self._record_branch_switch(item, None, 'recovery_exhausted_deferred')
        self._selected_id = None
        self._branch_commitment = None
        if self._course and self._pending():
            item = self._pending()[0]
            self.base._course_index = 1 if item['id'] == 'course_right' else 3
            self._clear_base_local_action()
        elif (self._unresolved() and not self._pending()
                and not self._single_branch_return_latched):
            # Deferred physical duties are still exploration work.  Returning
            # home here loses the other branch merely because all current
            # attempts are inside their bounded retry interval.  Hold position;
            # _refresh_ledger promotes each duty back to pending at retry_after_s.
            self._auto_return = False
        return deferred_id

    def _recover(self, pose, snapshot, mask):
        if self._phase == 'forward':
            tolerance = max(.08, snapshot.resolution_m*1.5)
            if math.dist((pose.x, pose.y), self._recovery_target) <= tolerance:
                self._cancel_recovery()
                self._recovery_cycles = 0
                return None
            if self._recovery_escape:
                result = self._forward_escape_decision(pose, snapshot)
            else:
                allowed, _, _, _ = self._forward_recovery_layers(
                    pose, snapshot, mask, sideways=self._recovery_side_route)
                reason = ('continuous_observed_side_recovery' if self._recovery_side_route
                          else 'continuous_forward_recovery')
                result = self._reuse_route(pose, self._recovery_target, snapshot, allowed,
                                           reason)
                if result is None:
                    result = self._route(pose, self._recovery_target, snapshot, allowed,
                                         reason)
                if result is not None:
                    result = self._align_junction_route(pose, result, snapshot, mask,
                        side_recovery=self._recovery_side_route, recovery_route=True)
            if result is not None:
                if result.should_stop:
                    if result.reason == ADMITTED_TURN_RECHECK_REASON:
                        return result
                    self._release_rejected_forward_recovery(pose, result)
                    return result
                if self._alignment_since is not None:
                    self._recovery_alignment_allowance = self.continuous_config.alignment_grace_s
                timed_out = self._time-self._phase_since >= (
                    self.continuous_config.recovery_target_timeout_s+self._recovery_alignment_allowance)
                if not self.control_active or (not timed_out and not self._stalled(pose, result)):
                    return result
            if self.control_active:
                self._remember_failed_turn(pose, result)
                self._fail_forward_recovery(pose, 'continuous_recovery_targets_exhausted')
            else:
                self._phase = 'waiting'
                self._recovery_target = None
                self._recovery_escape = False
                self._recovery_side_route = False
                self._recovery_escape_heading = None
                self._recovery_search_after = self._time
        self._observe_blocked_recovery_start(pose, snapshot, mask)
        if self._time >= self._recovery_search_after:
            self._recovery_search_after = self._time+self.continuous_config.route_replan_s
            # Route continuation has priority until a real geometric proof has
            # actually started.  Mere eligibility (or completion of a local
            # observation task) must not suppress a newly visible forward
            # frontier; that was the early-turn regression in the 2026-11-12
            # field log.  Once proof exists, hold one owner for its short,
            # multi-scan confirmation window.
            single_branch_terminal_owner = (
                self._single_branch_terminal_proof is not None
                or (self._single_branch_terminal_eligible(pose)
                    and self._single_branch_candidate_id() is not None))
            branch_exit_proof_active = (
                self._branch_exit_terminal_proof is not None)
            if not single_branch_terminal_owner and not branch_exit_proof_active:
                alternative = self._try_recovery_alternative(pose, snapshot, mask)
                if alternative is not None:
                    return alternative
            if self._time < self._recovery_retry_after:
                return self._wait('continuous_recovery_targets_exhausted')
            result = self._select_forward_recovery(pose, snapshot, mask)
            if result is not None:
                if (result.should_stop
                        and result.reason != ADMITTED_TURN_RECHECK_REASON):
                    self._release_rejected_forward_recovery(pose, result)
                return result
            self._recovery_wait_reason = ('continuous_recovery_targets_exhausted'
                if self._recovery_failed_targets else 'continuous_no_observed_forward_route')
        if self._time < self._recovery_retry_after:
            return self._wait('continuous_recovery_targets_exhausted')
        return self._wait(self._recovery_wait_reason)

    def _home_decision(self, pose, snapshot, mask, base_decision=None):
        tolerance = (self.base.course_config.goal_tolerance_m if self._course
                     else self.config.return_home_tolerance_m)
        at_home = math.dist((pose.x, pose.y), self._home) <= tolerance
        if at_home:
            if self._single_branch_return_latched:
                # This mission deliberately leaves the other physical branch
                # unresolved. Preserve that ledger as truthful diagnostics;
                # reaching the recorded origin completes the requested quota.
                self._mission_result = 'single_branch_visited_home_reached'
                self.base.mission_phase = 'home_reached'
                return self._stop('continuous_single_branch_home_reached', complete=True)
            # Automatic completion must inspect the current map, even when the
            # regular frontier-refresh timer has not elapsed yet.
            if not self._explicit_return:
                self._last_refresh = -math.inf
                global_snapshot, global_mask, inflated = self._global_layers()
                self._refresh_ledger(pose, global_snapshot, global_mask, inflated=inflated)
            unresolved = self._unresolved()
            if self._explicit_return:
                if not self._startup_complete or not self._travelled_away:
                    self._mission_result = 'returned_without_exploration'
                else:
                    self._mission_result = ('returned_with_unresolved_branches' if unresolved
                                            else 'all_known_branches_visited')
                self.base.mission_phase = 'home_reached'
                return self._stop('continuous_requested_home_reached', complete=True)
            if not unresolved:
                if self._home_confirm_since is None:
                    self._home_confirm_since = self._time
                if self._time-self._home_confirm_since < self.continuous_config.completion_confirm_s:
                    return self._wait('continuous_confirming_all_branches_home')
                self._mission_result = 'all_known_branches_visited'
                self.base.mission_phase = 'home_reached'
                return self._stop('continuous_all_known_branches_visited_home_reached', complete=True)
            self._mission_result = 'returned_with_unresolved_branches'
            self._home_confirm_since = None
            if self._pending() and not self._single_branch_return_latched:
                self._auto_return = False
                if self._course:
                    self.base._course_index = 1 if self._pending()[0]['id'] == 'course_right' else 3
                    self.base.mission_phase = 'course_' + self.base.STAGES[self.base._course_index]
                    self._clear_base_local_action()
                return self._choose_pending(pose, snapshot, mask)
            return None  # Keep scanning; deferred branches get another attempt.
        self._home_confirm_since = None
        if self._course:
            # Keep the course planner's clearance-weighted/centred path. An
            # unweighted A* shortcut around the junction's inside corner can
            # be harder to follow than the existing curved return route.
            if self.base._course_index != 5:
                self.base._course_index = 5
                self.base.mission_phase = 'course_home_return'
                self._clear_base_local_action()
                base_decision = None
            candidate = (base_decision if base_decision is not None else
                         self.base._course_decision(pose, self._time))
            if self._usable(candidate, pose, snapshot, mask):
                return candidate
        cached = self._reuse_route(pose, self._home, snapshot, mask, 'continuous_returning_home')
        if cached is not None:
            return cached
        snapshot, mask, _ = self._global_layers()
        return self._route(pose, self._home, snapshot, mask, 'continuous_returning_home')

    def update(self, pose, scan, upper_open_fraction=None):
        scope = self.grid.snapshot_scope() if hasattr(self.grid, 'snapshot_scope') else nullcontext()
        with scope:
            try:
                return self._update(pose, scan, upper_open_fraction)
            finally:
                self._global_layers_this_update = None

    def _update(self, pose, scan, upper_open_fraction=None):
        self._update_started_wall = time.perf_counter()
        self._decision_started_wall = None
        self.last_update_timing_s = {}
        self._global_layers_this_update = None
        self._route_revalidated = False
        self._revalidation_stamp_s = None
        self._tracking_diagnostics = {}
        self._footprint_context = None
        self._footprint_verdicts = {}
        self._footprint_diagnostics = {}
        scan.validate()
        if not all(math.isfinite(value) for value in (pose.x, pose.y, pose.yaw)):
            raise ValueError('continuous pose must be finite')
        self._tick(scan.stamp_s)
        self._remember_pose(pose)
        if self.control_active:
            self._junction_observer.observe(scan, pose)
        # Base duration logic sees a strictly increasing internal clock. Sensor
        # epoch changes cannot prolong reverse or skip scan integration.
        logical_scan = replace(scan, stamp_s=self._time)
        base_started = time.perf_counter()
        if (not self._course and (self._entry_active() or not self._startup_complete
                                  or self._route_cache is not None or self._selected_id is not None
                                  or self._explicit_return or self._auto_return
                                  or self._reverse_retrace is not None
                                  or self._branch_exit_pending is not None
                                  or self._branch_exit_return is not None
                                  or (self._activation_session_started
                                      and self.continuous_config.required_physical_branch_exits > 0
                                      and len(self._completed_branch_exits)
                                          < self.continuous_config.required_physical_branch_exits))
                and hasattr(self.base, 'observe_only')):
            base_decision = self.base.observe_only(pose, logical_scan, upper_open_fraction)
            self._planning_metrics['mapping_only_updates'] += 1
        else:
            base_decision = self.base.update(pose, logical_scan, upper_open_fraction)
        layers_started = time.perf_counter()
        # Share this snapshot's inflation only inside this update call. Never
        # retain it across a scan, map resize, pose update or completion check.
        snapshot, mask, inflated = self._layers(include_inflation=True, local_pose=pose)
        self._footprint_context = (pose, snapshot, mask)
        self._planning_metrics['local_layer_builds'] += 1
        self._planning_metrics['local_cells'] = int(mask.size)
        if not hasattr(self.grid, 'snapshot_window'):
            self._global_layers_this_update = (snapshot, mask, inflated)
        self._observe_inputs(pose, scan, snapshot, mask, base_decision, inflated=inflated)
        self._maybe_latch_failsafe_return(pose)
        direct_terminal_turn = (self._turn_staging is not None
            and self._turn_staging.get('policy') in (
                SINGLE_BRANCH_DIRECT_TURN_POLICY,
                BRANCH_EXIT_DIRECT_TURN_POLICY))
        if self._failsafe_return_latched and not direct_terminal_turn:
            return self._finish(self._failsafe_home_decision(pose, snapshot, mask))
        if self._branch_exit_return is not None:
            return self._finish(
                self._branch_exit_return_decision(pose, snapshot, mask))
        # With startup disabled the fixed observation window can close here.
        # Gated startup closes it immediately after its first admissible
        # decision below, so exactly the configured number of valid scans—not
        # operator wait time—owns the initial ledger snapshot.
        if self._startup_complete:
            self._freeze_initial_preactivation_ledger(
                pose, snapshot, mask, inflated)
        if self._confirmed_admitted_turn_block_is_current():
            self._tracking_diagnostics.update(
                turn_validation_policy=ADMITTED_TURN_BLOCK_POLICY,
                duplicate_confirmed_scan_hold=True)
            return self._finish(
                self._wait('continuous_turn_footprint_blocked'))
        ledger_started = time.perf_counter()
        # Entry only needs current local connectivity. In the released code the
        # full global ledger and a competing base frontier plan ran BEFORE this
        # short action, causing deadline misses even during stationary preview.
        if (not self._course and not self._explicit_return
                and (not self._startup_complete or self._entry_active())
                and not self._forced_stop and getattr(self.base, 'mission_phase', '') != 'stopped'):
            self._decision_started_wall = ledger_started
            self.last_update_timing_s.update(
                prepare=base_started-self._update_started_wall,
                base=layers_started-base_started,
                layers_and_inputs=ledger_started-layers_started, branch_ledger=0.)
            if self._phase is not None:
                recovery = self._recover(pose, snapshot, mask)
                if recovery is not None:
                    return self._finish(recovery)
            startup = self._startup_decision(pose, snapshot, mask, base_decision)
            seed = self._freeze_initial_preactivation_ledger(
                pose, snapshot, mask, inflated)
            if startup is None and seed is not None:
                startup = seed
            if startup is not None:
                start_cell = snapshot.world_to_cell((pose.x, pose.y))
                if (startup.should_stop and self._startup_complete and self._phase is None
                        and start_cell is not None and snapshot.classification[start_cell] == FREE
                        and inflated[start_cell]):
                    self._start_recovery(pose, snapshot, mask, due_to_block=True)
                    return self._finish(self._recover(pose, snapshot, mask))
                if self._entry_active() and self.control_active:
                    if self._phase is None and not startup.should_stop and self._stalled(pose, startup):
                        self._start_recovery(pose, snapshot, mask, due_to_block=False,
                                             failed_decision=startup)
                    if self._phase is not None:
                        recovery = self._recover(pose, snapshot, mask)
                        if recovery is not None:
                            return self._finish(recovery)
                return self._finish(startup)
        if (not self._course and self._time-self._last_refresh
                >= self.continuous_config.frontier_refresh_s):
            global_snapshot, global_mask, global_inflated = self._global_layers()
            self._refresh_ledger(pose, global_snapshot, global_mask, inflated=global_inflated)
        else:
            self._refresh_ledger(pose, snapshot, mask, inflated=inflated)
        self._decision_started_wall = time.perf_counter()
        self.last_update_timing_s.update(
            prepare=base_started-self._update_started_wall,
            base=layers_started-base_started,
            layers_and_inputs=ledger_started-layers_started,
            branch_ledger=self._decision_started_wall-ledger_started)
        if self._forced_stop or getattr(self.base, 'mission_phase', '') == 'stopped':
            result = self._stop(self._forced_stop or base_decision.reason)
            return self._finish(result)

        startup = self._startup_decision(pose, snapshot, mask, base_decision)
        if startup is not None and not self._explicit_return:
            return self._finish(startup)

        # A fixed-turn transaction owns its short backtrack and the following
        # single 180-degree target across fresh planner frames.  Do not let a
        # transiently different frontier output replace it halfway through.
        if self._turn_staging is not None:
            staged = self._continue_turn_staging(pose, snapshot, mask)
            if staged is not None:
                return self._finish(staged)
        if self._failsafe_return_latched:
            return self._finish(self._failsafe_home_decision(pose, snapshot, mask))
        if (base_decision.motion_mode == 'turn_in_place'
                and base_decision.target_yaw_rad is not None
                and abs(angle_error(base_decision.target_yaw_rad, pose.yaw))
                    >= math.radians(135.)):
            direction = base_decision.turn_direction
            if direction not in (-1, 1):
                direction = (1 if angle_error(
                    base_decision.target_yaw_rad, pose.yaw) >= 0. else -1)
            staged = self._begin_turn_staging(pose, base_decision, snapshot, mask,
                target_yaw=base_decision.target_yaw_rad, direction=direction,
                owner=('base_fixed_turn', base_decision.reason))
            if staged is not None:
                return self._finish(staged)

        # An active retrace, or the legacy base dead-end transition, already
        # owns the command before this frame's generic recovery. A new wrapper
        # candidate is evaluated below only AFTER recovery has searched the
        # current scan, so a route that just reopened wins over stale evidence.
        if (self._reverse_retrace is not None
                or (getattr(self.base, '_return_trigger', None)
                    == 'persistent_closed_front_without_forward_route'
                    and getattr(self.base, 'mission_phase', None)
                    in ('turnaround', 'return_blocked'))):
            retrace = self._maybe_reverse_retrace(pose)
            if retrace is not None:
                return self._finish(retrace)

        # The chosen local recovery route owns its cache until it completes or
        # fails. Ordinary branch planning must not replace it every sensor frame.
        if self._branch_exit_pending is not None and self._phase is None:
            self._phase = 'waiting'
            self._phase_origin = (pose.x, pose.y, pose.yaw)
            self._recovery_due_to_block = True
            self._recovery_search_after = self._time
        if self._phase is not None:
            recovery = self._recover(pose, snapshot, mask)
            if self._branch_exit_terminal_ready(pose, recovery):
                self._latch_branch_exit_turn(pose, recovery.reason)
                return self._finish(
                    self._continue_turn_staging(pose, snapshot, mask))
            if self._single_branch_terminal_ready(pose, recovery):
                self._latch_single_branch_return(pose, recovery.reason)
                return self._finish(
                    self._continue_turn_staging(pose, snapshot, mask))
            if self._branch_exit_pending is not None and recovery is None:
                # Reaching one short forward-recovery target is progress inside
                # the same physical branch, not a handoff to the global ledger.
                # Start the next fresh search on the following scan.
                self._phase = 'waiting'
                self._phase_origin = (pose.x, pose.y, pose.yaw)
                self._recovery_due_to_block = True
                self._recovery_search_after = self._time
                return self._finish(
                    self._wait('continuous_branch_exit_advancing'))
            retrace = (None if self._single_branch_return_latched
                       else self._maybe_reverse_retrace(pose))
            if retrace is not None:
                return self._finish(retrace)
            if recovery is not None:
                return self._finish(recovery)

        if self._unresolved():
            self._coverage_empty_since = None
            self._home_confirm_since = None
        elif self._coverage_empty_since is None:
            self._coverage_empty_since = self._time
        # New observations while returning may reveal another branch. Explicit
        # operator return remains latched; automatic return yields to new work.
        if (self._auto_return and not self._explicit_return
                and not self._single_branch_return_latched and self._pending()):
            self._auto_return = False
            self._mission_result = None
            self._clear_base_local_action()

        # A sub-metre cave is still a mission: the legacy 1 m departure rule
        # governs dead-end detection, not whether a visited task can go home.
        explored = self._ever_departed or (
            self._travelled_away
            and any(item['status'] == 'visited' and math.dist(item['target_xy'], self._home)
                    > self.continuous_config.branch_visit_radius_m for item in self._ledger))

        pending = self._pending()
        if self._course:
            # A stalled arm can be deferred, not marked visited. If the base
            # completes the other arm, resume the remaining task from the
            # actual current pose rather than forgetting it at stage five.
            if (not self._explicit_return and not self._auto_return
                    and getattr(self.base, '_course_index', 0) == 5 and pending):
                self.base._course_index = 1 if pending[0]['id'] == 'course_right' else 3
                self.base.mission_phase = 'course_' + self.base.STAGES[self.base._course_index]
                self._clear_base_local_action()
                base_decision = self.base._course_decision(pose, self._time)
            if self.base._course_index in (1, 3):
                self._selected_id = 'course_right' if self.base._course_index == 1 else 'course_left'
            if (not self._unresolved() and explored
                    and getattr(self.base, '_course_index', 0) == 5):
                self._auto_return = True
        elif not self._explicit_return and not self._single_branch_return_latched:
            # One mission owner chooses work. The wrapped single-frontier
            # planner still updates the map, but cannot steal a selected
            # branch on the next frame or repeatedly turn at an old dead end.
            candidate = self._choose_pending(
                pose, snapshot, mask,
                forward_only=self._physical_branch_forward_only())
            if candidate is not None:
                base_decision = candidate
                if candidate.reason in (
                        'continuous_branch_blocked_reobserving',
                        'continuous_preactivation_selected_route_unavailable',
                        'continuous_initial_forward_route_pending'):
                    # Waiting is an owned branch action, not a failure for the
                    # generic recovery path to replace with a rearward route.
                    return self._finish(candidate)
            elif (explored and not self._unresolved()
                    and not (self.continuous_config.required_physical_branch_exits > 0
                             and len(self._completed_branch_exits)
                                < self.continuous_config.required_physical_branch_exits)):
                self._auto_return = True

        if self._explicit_return or self._auto_return:
            candidate = self._home_decision(pose, snapshot, mask, base_decision)
            if candidate is not None:
                base_decision = candidate
                if candidate.should_stop:
                    return self._finish(candidate)
            else:
                base_decision = self._stop('continuous_home_route_temporarily_unavailable')

        base_decision = self._align_junction_route(pose, base_decision, snapshot, mask)
        # A transient block of an already-admitted rear turn is a deliberate
        # zero-command hold.  Do not let the generic unusable-decision branch
        # erase its owner and locked target in the same scan.  The confirming
        # third blocked scan also remains a stop: generic recovery starts, if
        # needed, on the next fresh scan rather than replacing this verdict
        # with another motion decision from the same blocked map frame.
        admitted_block_confirmed = (
            base_decision.reason == 'continuous_turn_footprint_blocked'
            and self._tracking_diagnostics.get('turn_validation_policy')
                == ADMITTED_TURN_BLOCK_POLICY)
        if (base_decision.reason == ADMITTED_TURN_RECHECK_REASON
                or admitted_block_confirmed):
            return self._finish(base_decision)
        usable = self._usable(base_decision, pose, snapshot, mask)
        if not self.control_active:
            self._progress_since = self._time
            self._progress_origin = (pose.x, pose.y)
            if usable:
                return self._finish(base_decision)
            if self._phase is None:
                self._start_recovery(pose, snapshot, mask, due_to_block=True)
            preview = self._recover(pose, snapshot, mask)
            if preview is not None and not preview.should_stop:
                return self._finish(preview)
            self._tracking_diagnostics['rejected_action_reason'] = base_decision.reason
            return self._finish(self._wait('continuous_takeover_waiting_for_route'))

        if self._phase is not None:
            result = self._recover(pose, snapshot, mask)
            if result is not None:
                return self._finish(result)

        if usable and not self._stalled(pose, base_decision):
            return self._finish(base_decision)

        # Stage transitions have no motion for one legacy frame. Compute the
        # next action against the SAME map rather than integrating a scan twice.
        if self._course and base_decision.reason.startswith('course_stage_reached_'):
            next_decision = self.base._course_decision(pose, self._time)
            next_decision = self._guard_tracking_route(pose, next_decision, snapshot, mask)
            if self._usable(next_decision, pose, snapshot, mask):
                return self._finish(next_decision)
        if self._phase is None:
            self._start_recovery(pose, snapshot, mask, due_to_block=not usable,
                                 failed_decision=base_decision)
        result = self._recover(pose, snapshot, mask)
        if result is None:
            result = self._wait('continuous_no_observed_forward_route')
        return self._finish(result)

    def _finish(self, decision):
        if self.continuous_config.oriented_footprint_enabled and not decision.should_stop:
            context = self._footprint_context
            clear = False
            if context is not None:
                pose, snapshot, mask = context
                failsafe_track = (decision.reason == FAILSAFE_TRAIL_RETURN_REASON
                                  and self._failsafe_home_path is not None)
                branch_exit_track = (
                    decision.reason == BRANCH_EXIT_TRAIL_RETURN_REASON
                    and self._branch_exit_return is not None)
                branch_exit_turn_trace_track = (
                    decision.reason == BRANCH_EXIT_TURN_TRACE_RETURN_REASON
                    and self._branch_exit_return is not None
                    and self._branch_exit_return.get(
                        'turn_trace_active', False))
                executed_trail_track = (failsafe_track or branch_exit_track
                                        or branch_exit_turn_trace_track)
                reached = (decision.motion_mode == 'track' and decision.waypoint_xy is not None
                    and math.dist((pose.x, pose.y), decision.waypoint_xy)
                        <= self.continuous_config.arrival_stop_slack_m)
                if (decision.motion_mode == 'track' and not reached
                        and not executed_trail_track):
                    # Entry/course paths also reach this common exit. Separate
                    # alignment from translation before validating the action.
                    decision = self._guard_tracking_route(pose, decision, snapshot, mask)
                    if decision.should_stop:
                        self._footprint_diagnostics = dict(clear=False,
                            mode='track', source_reason=decision.reason,
                            source_stamp_s=self._last_sensor_stamp)
                        return self._finish(decision)
                if reached:
                    clear = footprint_pose_clear(snapshot, pose, **self._footprint_options())
                elif decision.motion_mode == 'turn_in_place':
                    action = self._tracking_action
                    direct_terminal_turn = (
                        decision.reason in (
                            SINGLE_BRANCH_DIRECT_TURN_REASON,
                            BRANCH_EXIT_DIRECT_TURN_REASON)
                        and self._turn_staging is not None
                        and self._turn_staging.get('policy') in (
                            SINGLE_BRANCH_DIRECT_TURN_POLICY,
                            BRANCH_EXIT_DIRECT_TURN_POLICY))
                    admitted_turn = (action is not None and action['phase'] == 'align'
                        and action.get('turn_admitted', False)
                        and action.get('turn_target_yaw') is not None
                        and decision.target_yaw_rad is not None
                        and abs(angle_error(decision.target_yaw_rad,
                                            action['turn_target_yaw'])) <= 1.e-6
                        and decision.turn_direction == action['turn_direction'])
                    if direct_terminal_turn:
                        clear = True
                    elif admitted_turn:
                        blocked = self._check_admitted_turn_pose(
                            snapshot, mask, pose, action)
                        if blocked is not None:
                            self._footprint_diagnostics = dict(clear=False,
                                mode=decision.motion_mode,
                                source_reason=blocked.reason,
                                source_stamp_s=self._last_sensor_stamp)
                            return self._finish(blocked)
                        clear = True
                    else:
                        clear = self._turn_clear(
                            snapshot, mask, pose, decision.target_yaw_rad,
                            decision.turn_direction)
                elif (decision.motion_mode == 'back_up'
                      and decision.reason in (REVERSE_RETRACE_REASON, TURN_STAGING_REASON)
                      and ((decision.reason == REVERSE_RETRACE_REASON
                            and self._reverse_retrace is not None)
                           or (decision.reason == TURN_STAGING_REASON
                               and self._turn_staging is not None))
                      and decision.waypoint_xy is not None):
                    clear = footprint_reverse_arc_clear(snapshot, mask, pose,
                        decision.waypoint_xy, **self._footprint_options())
                elif decision.motion_mode in ('track', 'forward_straight') and decision.waypoint_xy is not None:
                    # Clearance escapes explicitly validate their observed centre
                    # segment without the proposal inflation; keep that contract.
                    if failsafe_track:
                        mask = self._failsafe_trail_mask(
                            snapshot, pose,
                            int(self._failsafe_home_path['target_index']),
                            decision.waypoint_xy)
                    elif branch_exit_track:
                        mask = self._branch_exit_trail_mask(
                            snapshot, pose,
                            int(self._branch_exit_return['target_index']),
                            decision.waypoint_xy)
                    elif branch_exit_turn_trace_track:
                        mask = self._branch_exit_turn_trace_mask(
                            snapshot, pose,
                            int(self._branch_exit_return[
                                'turn_trace_target_index']),
                            decision.waypoint_xy)
                    elif decision.reason == 'continuous_forward_clearance_escape':
                        mask = (snapshot.classification == FREE) & snapshot.observed
                    clear = self._arc_clear(snapshot, mask, pose, decision.waypoint_xy)
                    if clear and decision.motion_mode == 'track':
                        yaw = math.atan2(decision.waypoint_xy[1]-pose.y,
                                         decision.waypoint_xy[0]-pose.x)
                        # Intent's 60/30-degree hysteresis may still turn a
                        # track request in place. Verify that alternative too.
                        if abs(angle_error(yaw, pose.yaw)) >= math.radians(30.):
                            clear = self._turn_clear(snapshot, mask, pose, yaw)
                self._footprint_diagnostics = dict(clear=bool(clear),
                    mode=decision.motion_mode, source_reason=decision.reason,
                    source_stamp_s=self._last_sensor_stamp)
                if not clear:
                    decision = self._reject_tracking(pose,
                        'continuous_rectangle_sweep_blocked', decision.waypoint_xy)
            else:
                decision = self._wait('continuous_rectangle_context_unavailable')
        self._decision = decision
        self.strategy = decision.reason
        if self._course:
            token = getattr(self.base, '_return_plan_stamp', None)
            if token is not None and token != self._base_plan_token:
                self._base_plan_token = token
                self._base_plan_source_stamp = self._last_sensor_stamp
            if decision.motion_mode == 'track' and self._base_plan_source_stamp is not None:
                self._global_plan_stamp_s = self._base_plan_source_stamp
        if (decision.motion_mode == 'track' and self._route_cache is not None
                and decision.reason == self._route_cache['reason']):
            self._global_plan_stamp_s = self._route_cache['source_stamp']
        elif decision.reason in ('continuous_forward_clearance_escape',
                                  'continuous_route_local_prefix'):
            # This short segment has just passed exact physical-footprint and
            # current observed-cell checks. It is a fresh local action, not
            # execution of an old global route (including in course mode).
            self._global_plan_stamp_s = self._last_sensor_stamp
        elif decision.motion_mode in ('back_up', 'turn_in_place'):
            # These are current local actions, not execution of the cached
            # global path. Their command/geometry is checked on this scan.
            self._global_plan_stamp_s = self._last_sensor_stamp
        if (self._global_plan_stamp_s is None and not decision.should_stop):
            self._global_plan_stamp_s = self._last_sensor_stamp
        # Even a newly searched global route is executable only after the
        # current update's local occupancy/LOS checks have accepted its action.
        if (decision is not None and not decision.should_stop
                and (decision.motion_mode in ('track', 'forward_straight')
                     or (decision.motion_mode == 'back_up'
                         and decision.reason in (REVERSE_RETRACE_REASON,
                                                  TURN_STAGING_REASON)))):
            self._route_revalidated = True
            self._revalidation_stamp_s = self._last_sensor_stamp
        if self._update_started_wall is not None:
            now = time.perf_counter()
            self.last_update_timing_s['decision_and_recovery'] = (
                now-self._decision_started_wall if self._decision_started_wall is not None else 0.)
            self.last_update_timing_s['total'] = now-self._update_started_wall
        return decision
