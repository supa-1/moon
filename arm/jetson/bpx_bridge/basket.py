"""Fixed basket route in the existing arm model; pure standard-library geometry.

Joint values are absolute offsets from the original observation reference, NOT
motor increments. The caller must complete the original RETURN before using this
route. Motion, heartbeat, gripper scheduling and cancellation belong to the host
and MCU, not this module. Joint interpolation must use one common fraction for
all four axes; independent per-axis clipping is a different path.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Iterable


RELEASE_BASE_MM = (0.0, 250.0, -125.0)
# Maximise the smaller of shoulder/elbow/wrist angular margins on the existing
# elbow branch. Here shoulder lower-margin and wrist upper-margin are equal.
RELEASE_PITCH_DEG = 164.0199378223757
TRANSFER_BASE_MM = (0.0, 280.0, 150.0)
TRANSFER_PITCH_DEG = 158.5743192553441
REFERENCE_JOINTS_DEG = (0.0, 0.0, 0.0, 0.0)
# These are the separate WAYPOINT limits; legacy camera MOVE keeps base +/-60.
JOINT_MIN_DEG = (-180.0, -10.0, -140.0, -30.0)
JOINT_MAX_DEG = (180.0, 115.0, 20.0, 100.0)
MAX_STEP_DEG = 0.5
_TOL = 1e-8


@dataclass(frozen=True)
class BasketWaypoint:
    name: str
    joints_deg: tuple[float, float, float, float]
    reference: bool = False


def _numbers(values: Iterable[float], length: int) -> tuple[float, ...]:
    values = tuple(values)
    if len(values) != length or any(
        isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
        for v in values
    ):
        raise ValueError(f"Expected {length} finite numbers")
    return tuple(float(v) for v in values)


def forward_kinematics(joints_deg: Iterable[float]) -> tuple[float, float, float]:
    """Model endpoint, shoulder-axis origin, X right / Y up / Z forward (mm)."""
    yaw, shoulder, elbow, wrist = map(math.radians, _numbers(joints_deg, 4))
    t1 = shoulder - math.radians(22.82)
    t2 = t1 + elbow + math.radians(152.82)
    t3 = t2 + wrist
    radius = 400 * math.sin(t1) + 300 * math.sin(t2) + 225 * math.sin(t3)
    height = 400 * math.cos(t1) + 300 * math.cos(t2) + 225 * math.cos(t3)
    return radius * math.sin(yaw), height, radius * math.cos(yaw)


def inverse_kinematics(
    point_mm: Iterable[float], pitch_deg: float, *, yaw_deg: float | None = None
) -> tuple[float, float, float, float]:
    """Existing elbow branch with configurable terminal pitch measured from +Y.

    Returns a mathematical solution; joint limits are checked by validate_route.
    No camera transform or receive compensation applies to these base points.
    """
    x, y, z = _numbers(point_mm, 3)
    pitch_deg = _numbers((pitch_deg,), 1)[0]
    radius = math.hypot(x, z)
    if radius <= 1e-6:
        raise ValueError("Base yaw is undefined at zero endpoint radius")
    geometric_yaw = math.degrees(math.atan2(x, z))
    yaw = geometric_yaw if yaw_deg is None else _numbers((yaw_deg,), 1)[0]
    if abs((yaw - geometric_yaw + 180) % 360 - 180) > 1e-7:
        raise ValueError("Yaw does not match the base-coordinate target")
    pitch = math.radians(pitch_deg)
    wr, wy = radius - 225 * math.sin(pitch), y - 225 * math.cos(pitch)
    distance = math.hypot(wr, wy)
    if not 100.5 < distance < 699.5:
        raise ValueError("Wrist center is outside the existing nonsingular IK envelope")
    alpha = math.acos(max(-1.0, min(1.0, (70000 + distance**2) / (800 * distance))))
    beta = math.acos(max(-1.0, min(1.0, (250000 - distance**2) / 240000)))
    t1 = math.degrees(math.atan2(wr, wy) - alpha)
    relative_elbow = 180 - math.degrees(beta)
    t2 = t1 + relative_elbow
    return yaw, t1 + 22.82, relative_elbow - 152.82, pitch_deg - t2


def joint_margins_deg(joints_deg: Iterable[float]) -> tuple[float, ...]:
    return tuple(min(q - low, high - q) for q, low, high in
                 zip(_numbers(joints_deg, 4), JOINT_MIN_DEG, JOINT_MAX_DEG))


def interpolate_joints(start: Iterable[float], end: Iterable[float],
                       step_deg: float = MAX_STEP_DEG) -> list[tuple[float, ...]]:
    """Sample a joint-space straight segment, including both endpoints."""
    start, end = _numbers(start, 4), _numbers(end, 4)
    step_deg = _numbers((step_deg,), 1)[0]
    if not 0 < step_deg <= MAX_STEP_DEG:
        raise ValueError("Sampling step must be positive and at most 0.5 degrees")
    count = max(1, math.ceil(max(abs(b - a) for a, b in zip(start, end)) / step_deg))
    if count > 100000:
        raise ValueError("Too many joint samples")
    return [tuple(a + (b - a) * i / count for a, b in zip(start, end))
            for i in range(count + 1)]


def _route() -> tuple[list[BasketWaypoint], list[BasketWaypoint]]:
    front = inverse_kinematics(TRANSFER_BASE_MM, TRANSFER_PITCH_DEG, yaw_deg=0.0)
    rear = (180.0, *front[1:])
    release = inverse_kinematics(RELEASE_BASE_MM, RELEASE_PITCH_DEG, yaw_deg=180.0)
    outbound = [BasketWaypoint("front_transfer", front),
                BasketWaypoint("rear_transfer", rear),
                BasketWaypoint("release", release)]
    inbound = [BasketWaypoint("retreat_from_release", rear),
               BasketWaypoint("turn_back_front", front),
               BasketWaypoint("observation_reference", REFERENCE_JOINTS_DEG, reference=True)]
    return outbound, inbound


def _link_radius_bound(joints: tuple[float, ...]) -> float:
    _, shoulder, elbow, wrist = joints
    t1 = math.radians(shoulder - 22.82)
    t2 = t1 + math.radians(elbow + 152.82)
    t3 = t2 + math.radians(wrist)
    r1 = 400 * math.sin(t1)
    r2 = r1 + 300 * math.sin(t2)
    r3 = r2 + 225 * math.sin(t3)
    return max(abs(r1), abs(r2), abs(r3))


def validate_route(
    outbound: list[BasketWaypoint] | None = None,
    inbound: list[BasketWaypoint] | None = None, *, step_deg: float = MAX_STEP_DEG,
) -> dict:
    """Check geometry of this fixed route; a passing result is not hardware QA."""
    if outbound is None and inbound is None:
        outbound, inbound = _route()
    if not outbound or not inbound:
        raise ValueError("Both outbound and inbound routes are required")
    issues: list[str] = []
    if len(outbound) != 3 or len(inbound) != 3:
        issues.append("Fixed basket route must have three outbound and three inbound waypoints")
    expected_return = [w.joints_deg for w in reversed(outbound[:-1])] + [REFERENCE_JOINTS_DEG]
    if [w.joints_deg for w in inbound] != expected_return:
        issues.append("Inbound route is not the exact reverse to the reference")
    if any(w.reference for w in outbound + inbound[:-1]) or not inbound[-1].reference:
        issues.append("Only the final reference waypoint may declare reference=True")
    release_error = math.dist(forward_kinematics(outbound[-1].joints_deg), RELEASE_BASE_MM)
    if release_error > 1e-6:
        issues.append("Release endpoint does not match the measured target")
    if inbound[-1].joints_deg != REFERENCE_JOINTS_DEG:
        issues.append("Return does not end at reference joint zero")

    reports = []
    start = REFERENCE_JOINTS_DEG
    min_arm_margin = math.inf
    max_step = 0.0
    all_samples = 0
    approach = []
    for index, waypoint in enumerate(outbound + inbound):
        samples = interpolate_joints(start, waypoint.joints_deg, step_deg)
        points = [forward_kinematics(q) for q in samples]
        for q in samples:
            margins = joint_margins_deg(q)
            min_arm_margin = min(min_arm_margin, *margins[1:])
            if min(margins) < -_TOL:
                issues.append(f"Joint limit exceeded in {waypoint.name}")
                break
            # Planar elbow singularity guard is independent of terminal pitch.
            distance = math.sqrt(max(0.0, 250000 + 240000 * math.cos(math.radians(q[2] + 152.82))))
            if not 100.5 < distance < 699.5:
                issues.append(f"Folded/extended wrist-center singularity in {waypoint.name}")
                break
        max_step = max(max_step, *(max(abs(b - a) for a, b in zip(q0, q1))
                                  for q0, q1 in zip(samples, samples[1:])))
        if index == len(outbound) - 1:
            approach = points
        reports.append({"name": waypoint.name, "samples": len(samples),
                        "start_base_mm": points[0], "end_base_mm": points[-1],
                        "y_range_mm": [min(p[1] for p in points), max(p[1] for p in points)],
                        "radius_range_mm": [min(math.hypot(p[0], p[2]) for p in points),
                                            max(math.hypot(p[0], p[2]) for p in points)]})
        all_samples += len(samples)
        start = waypoint.joints_deg
    radii = [math.hypot(p[0], p[2]) for p in approach]
    heights = [p[1] for p in approach]
    if (not approach or heights[0] <= RELEASE_BASE_MM[1] or radii[0] <= 125
            or any(b > a + _TOL for a, b in zip(heights, heights[1:]))
            or any(b > a + _TOL for a, b in zip(radii, radii[1:]))
            or min(heights) < RELEASE_BASE_MM[1] - _TOL or min(radii) < 125 - _TOL):
        issues.append("Final joint-interpolated approach must descend from above and outside")
    if len(outbound) >= 2:
        front, rear = outbound[0].joints_deg, outbound[1].joints_deg
        if front[0] != 0 or rear[0] != 180 or front[1:] != rear[1:]:
            issues.append("Turn must keep the transfer pose and move continuously from 0 to +180")
    return {
        "geometry_valid": not issues, "issues": sorted(set(issues)),
        "release_base_mm": RELEASE_BASE_MM, "release_pitch_deg": RELEASE_PITCH_DEG,
        "release_joint_reference_deg": outbound[-1].joints_deg,
        "release_error_mm": release_error, "minimum_shoulder_elbow_wrist_margin_deg": min_arm_margin,
        "base_turn_deg": 180.0, "sample_count": all_samples,
        "maximum_sample_joint_step_deg": max_step,
        "reference_base_mm": forward_kinematics(REFERENCE_JOINTS_DEG),
        "transfer_tip_radius_mm": 150.0,
        "transfer_model_link_radius_mm": _link_radius_bound(outbound[0].joints_deg),
        "segments": reports, "hardware_tested": False, "collision_checked": False,
        "notes": ["Start only after the original RETURN has completed at READY.",
                  "No camera offsets apply to the measured base-frame release point.",
                  "Requires common-fraction joint interpolation, not old per-axis motion ordering.",
                  "Tip radius is not the radius of the whole arm; link thickness, camera and payload are not modelled.",
                  "The basket opening is unmeasured. No rim clearance or collision claim is made.",
                  "Default motor completion is timed, not measured; angular margins are model values."]}


def build_basket_route() -> tuple[list[BasketWaypoint], list[BasketWaypoint]]:
    outbound, inbound = _route()
    report = validate_route(outbound, inbound)
    if not report["geometry_valid"]:
        raise ValueError("Invalid basket geometry: " + "; ".join(report["issues"]))
    return outbound, inbound


def main() -> int:
    """Print a pure offline report; no transport objects are created."""
    report = validate_route()
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["geometry_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
