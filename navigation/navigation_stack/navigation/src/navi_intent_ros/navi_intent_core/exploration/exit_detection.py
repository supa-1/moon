# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Persistent, goal-free geometric exit evidence for cave exploration."""

from __future__ import annotations

import math

import numpy as np

from navi_intent_core.geometry import wrap_angle
from navi_intent_core.types import Pose2D

from .types import ExitDetectorConfig, ExitEvidence, ExitStatus, LaserScan2D


class ExitEvidenceStateMachine:
    """Require sustained open-space evidence before declaring mission success.

    This detector identifies a geometric transition into open space; it does
    not recognize an arbitrary semantic object.  No global exit coordinate or
    simulator geometry is accepted by the API.
    """

    def __init__(self, config: ExitDetectorConfig = ExitDetectorConfig()) -> None:
        self.config = config
        self._start_xy: tuple[float, float] | None = None
        self._start_yaw: float | None = None
        self._status = ExitStatus.SEARCHING
        self._candidate_updates = 0
        self._confirmation_updates = 0
        self._enclosed_updates = 0
        self._seen_enclosed = False
        self._initial_heading_progress_m = 0.0

    @property
    def status(self) -> ExitStatus:
        return self._status

    @property
    def enclosed_transition_observed(self) -> bool:
        """Whether sustained upper-LiDAR evidence has confirmed cave entry."""

        return self._seen_enclosed

    @property
    def initial_heading_progress_m(self) -> float:
        """Current signed displacement along the first valid pose's yaw."""

        return self._initial_heading_progress_m

    def reset(self, start_pose: Pose2D | None = None) -> None:
        if start_pose is None:
            self._start_xy = None
            self._start_yaw = None
        else:
            start_x, start_y, start_yaw = self._finite_pose(start_pose)
            self._start_xy = (start_x, start_y)
            self._start_yaw = start_yaw
        self._initial_heading_progress_m = 0.0
        self._status = ExitStatus.SEARCHING
        self._candidate_updates = 0
        self._confirmation_updates = 0
        self._enclosed_updates = 0
        self._seen_enclosed = False

    def update(
        self,
        pose: Pose2D,
        scan: LaserScan2D,
        upper_open_fraction: float | None = None,
    ) -> ExitEvidence:
        scan.validate()
        pose_x, pose_y, pose_yaw = self._finite_pose(pose)
        pose_xy = (pose_x, pose_y)
        if self._start_xy is None:
            self._start_xy = pose_xy
            self._start_yaw = pose_yaw
        assert self._start_yaw is not None
        upper = self._validate_upper_fraction(upper_open_fraction)
        ranges = np.asarray(scan.ranges_m, dtype=np.float64)
        angles = np.asarray(scan.angles_rad, dtype=np.float64)
        valid = (
            (np.isfinite(ranges) & (ranges > 0.0))
            | np.isposinf(ranges)
        )
        open_beam = valid & (
            np.isposinf(ranges)
            | (ranges >= self.config.open_range_ratio * scan.max_range_m)
        )
        horizontal = self._fraction(open_beam, valid)
        forward_sector = (
            np.abs(wrap_angle(angles)) <= self.config.forward_half_angle_rad
        )
        forward = self._fraction(open_beam & forward_sector, valid & forward_sector)
        distance = math.hypot(
            pose_xy[0] - self._start_xy[0],
            pose_xy[1] - self._start_xy[1],
        )
        initial_heading_progress = (
            (pose_xy[0] - self._start_xy[0]) * math.cos(self._start_yaw)
            + (pose_xy[1] - self._start_xy[1]) * math.sin(self._start_yaw)
        )
        self._initial_heading_progress_m = float(initial_heading_progress)
        progress_threshold = self.config.min_initial_heading_progress_m
        progress_satisfied = bool(
            progress_threshold is None
            or initial_heading_progress >= progress_threshold
        )
        upper_satisfied = (
            upper is not None and upper >= self.config.min_upper_open_fraction
        )
        if not self._seen_enclosed:
            if (
                upper is not None
                and upper <= self.config.max_enclosed_upper_fraction
            ):
                self._enclosed_updates += 1
                if (
                    self._enclosed_updates
                    >= self.config.enclosed_consecutive_updates
                ):
                    self._seen_enclosed = True
            else:
                self._enclosed_updates = 0
        transition_gate = bool(
            not self.config.require_enclosed_transition or self._seen_enclosed
        )
        planar_satisfied = bool(
            horizontal >= self.config.min_horizontal_open_fraction
            and forward >= self.config.min_forward_open_fraction
            and (
                upper_satisfied
                if self.config.require_upper_evidence or upper is not None
                else True
            )
        )
        upper_alternative_satisfied = bool(
            self.config.upper_open_can_confirm_exit and upper_satisfied
        )
        evidence_satisfied = bool(
            distance >= self.config.min_start_distance_m
            and progress_satisfied
            and transition_gate
            and (planar_satisfied or upper_alternative_satisfied)
        )
        confidence = self._confidence(horizontal, forward, distance, upper)

        if self._status is not ExitStatus.CONFIRMED:
            if not evidence_satisfied:
                self._status = ExitStatus.SEARCHING
                self._candidate_updates = 0
                self._confirmation_updates = 0
            elif self._status is ExitStatus.SEARCHING:
                self._candidate_updates += 1
                if self._candidate_updates >= self.config.candidate_consecutive_updates:
                    self._status = ExitStatus.CANDIDATE
                    self._confirmation_updates = 0
            else:
                self._confirmation_updates += 1
                if self._confirmation_updates >= self.config.confirmation_consecutive_updates:
                    self._status = ExitStatus.CONFIRMED

        consecutive = self._candidate_updates + self._confirmation_updates
        return ExitEvidence(
            status=self._status,
            confidence=confidence,
            horizontal_open_fraction=horizontal,
            forward_open_fraction=forward,
            upper_open_fraction=upper,
            distance_from_start_m=float(distance),
            initial_heading_progress_m=float(initial_heading_progress),
            initial_heading_progress_satisfied=progress_satisfied,
            consecutive_updates=consecutive,
        )

    def _confidence(
        self,
        horizontal: float,
        forward: float,
        distance: float,
        upper: float | None,
    ) -> float:
        distance_score = (
            1.0
            if self.config.min_start_distance_m == 0.0
            else min(1.0, distance / self.config.min_start_distance_m)
        )
        components = [(0.30, horizontal), (0.35, forward), (0.20, distance_score)]
        if upper is not None:
            components.append((0.15, upper))
        elif self.config.require_upper_evidence:
            components.append((0.15, 0.0))
        total_weight = sum(weight for weight, _ in components)
        return float(
            np.clip(
                sum(weight * value for weight, value in components) / total_weight,
                0.0,
                1.0,
            )
        )

    @staticmethod
    def _fraction(numerator: np.ndarray, denominator: np.ndarray) -> float:
        count = int(np.count_nonzero(denominator))
        return 0.0 if count == 0 else float(np.count_nonzero(numerator) / count)

    @staticmethod
    def _finite_pose(pose: Pose2D) -> tuple[float, float, float]:
        values = (float(pose.x), float(pose.y), float(pose.yaw))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("exit-detector pose must be finite")
        return values

    @staticmethod
    def _validate_upper_fraction(value: float | None) -> float | None:
        if value is None:
            return None
        result = float(value)
        if not math.isfinite(result) or not 0.0 <= result <= 1.0:
            raise ValueError("upper_open_fraction must lie in [0, 1]")
        return result


__all__ = ["ExitEvidenceStateMachine"]
