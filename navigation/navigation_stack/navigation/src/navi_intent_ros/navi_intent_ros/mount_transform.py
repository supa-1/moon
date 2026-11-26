"""Measured MID-360 mount and its inverse ROS static transform.

The measurements describe the FAST-LIO ``body`` (the MID-360 internal IMU)
in ``base_link``.  The launch files publish the opposite direction,
``body -> base_link``, so both the translation and rotation must be inverted.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class PitchMount:
    """Mount limited to zero roll/yaw and a positive downward pitch."""

    sensor_forward_m: float
    sensor_left_m: float
    sensor_up_m: float
    sensor_down_tilt_deg: float

    def body_to_base_xyz_rpy(self):
        """Return ``(x, y, z, roll, pitch, yaw)`` for body -> base_link.

        With ROS x-forward/y-left/z-up axes, a positive rotation around +Y
        points the sensor X axis down.  Inverting that pose rotates the
        measured translation into the sensor frame; simply negating the
        three measured offsets would be wrong for a tilted installation.
        """
        angle = math.radians(self.sensor_down_tilt_deg)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        x = -cosine * self.sensor_forward_m + sine * self.sensor_up_m
        y = -self.sensor_left_m
        z = -sine * self.sensor_forward_m - cosine * self.sensor_up_m
        return x, y, z, 0.0, -angle, 0.0


# Measured 2026-11-08 at the MID-360 internal IMU origin relative to the
# robot body centre: 26 cm forward, 0 cm left, 26 cm up, X axis 30 deg down.
DEFAULT_MID360_MOUNT = PitchMount(
    sensor_forward_m=0.26,
    sensor_left_m=0.0,
    sensor_up_m=0.26,
    sensor_down_tilt_deg=30.0,
)
DEFAULT_BODY_TO_BASE_XYZ_RPY = DEFAULT_MID360_MOUNT.body_to_base_xyz_rpy()


def launch_default(index):
    """Stable decimal text for a static_transform_publisher launch argument."""
    value = DEFAULT_BODY_TO_BASE_XYZ_RPY[index]
    if value == 0.0:
        value = 0.0  # Normalize negative zero from the inverse Y translation.
    return format(value, '.12g')
