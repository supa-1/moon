# Vendored 2026-10-04: retain only the exploration dependency from navi.types.
"""World-frame planar localization supplied to the exploration core."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float
