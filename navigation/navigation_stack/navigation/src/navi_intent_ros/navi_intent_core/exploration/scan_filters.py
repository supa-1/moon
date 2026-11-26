# Vendored 2026-10-04: isolated navi_intent_core namespace; algorithms retained.
"""Range conversion shared by live adapters and dependency-light validation."""

from __future__ import annotations

import math

import numpy as np


def sanitize_scan_ranges(
    ranges: np.ndarray,
    effective_min: float,
    effective_max: float,
    *,
    unobserved_bins_are_unknown: bool = False,
) -> np.ndarray:
    """Preserve measured free rays without inventing evidence in empty bins.

    Point-cloud projection commonly emits positive infinity for an angular bin
    containing no measured point. Such bins are unknown when the option is on.
    A finite return beyond the chosen range limit still proves free space to
    that limit and is retained as a capped miss, after the empty-bin conversion.
    The default preserves valid max-range misses from a true planar scanner.
    """

    converted = np.asarray(ranges, dtype=np.float64).copy()
    if converted.ndim != 1 or converted.size == 0:
        raise ValueError("LaserScan.ranges is empty or not one-dimensional")
    if not (
        math.isfinite(effective_min)
        and math.isfinite(effective_max)
        and 0.0 < effective_min < effective_max
    ):
        raise ValueError("scan range limits must be finite, positive and increasing")

    if unobserved_bins_are_unknown:
        converted[np.isposinf(converted)] = np.nan
    finite = np.isfinite(converted)
    converted[finite & (converted < effective_min)] = np.nan
    converted[finite & (converted > effective_max)] = np.inf
    converted[np.isneginf(converted)] = np.nan

    valid = (np.isfinite(converted) & (converted > 0.0)) | np.isposinf(converted)
    if not np.any(valid):
        raise ValueError("LaserScan has no valid observed ranges; empty bins are unknown")
    return converted
