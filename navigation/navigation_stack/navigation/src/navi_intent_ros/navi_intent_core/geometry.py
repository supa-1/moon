# Vendored 2026-10-04: retain only the exploration dependency from navi.geometry.
"""Angle wrapping used by frontier scoring and geometric exit evidence."""
import numpy as np


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    wrapped = (np.asarray(angle) + np.pi) % (2.0 * np.pi) - np.pi
    return float(wrapped) if wrapped.ndim == 0 else wrapped
