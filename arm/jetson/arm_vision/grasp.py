"""Metric surface localization, not motion or gripper planning."""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import numpy as np
from .config import VisionConfig

@dataclass(frozen=True)
class SurfaceEstimate:
    position_m: tuple
    normal: tuple | None
    width_m: float
    confidence: float
    valid_pixels: int

def box_mask(shape, bbox, inset_fraction=0.05):
    h, w = shape
    x1, y1, x2, y2 = map(float, bbox)
    dx, dy = (x2-x1)*inset_fraction, (y2-y1)*inset_fraction
    x1, x2 = max(0, int(np.ceil(x1+dx))), min(w, int(np.floor(x2-dx)))
    y1, y2 = max(0, int(np.ceil(y1+dy))), min(h, int(np.floor(y2-dy)))
    mask = np.zeros(shape, dtype=bool)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = True
    return mask

def erode(mask):
    padded = np.pad(mask, 1, constant_values=False)
    h, w = mask.shape
    result = mask.copy()
    for dy in range(3):
        for dx in range(3):
            result &= padded[dy:dy+h, dx:dx+w]
    return result

def connected_near_center(mask, center_xy, min_pixels):
    """Nearest supported component; small isolated depth speckles are ignored."""
    ys, xs = np.where(mask)
    if xs.size < min_pixels:
        return np.zeros_like(mask)
    order = np.argsort((xs-center_xy[0])**2+(ys-center_xy[1])**2)
    available = mask.copy()
    h, w = mask.shape
    for index in order:
        y, x = int(ys[index]), int(xs[index])
        if not available[y, x]:
            continue
        available[y, x] = False
        queue = deque([(y, x)])
        pixels = []
        while queue:
            py, px = queue.popleft()
            pixels.append((py, px))
            for ny, nx in ((py-1, px), (py+1, px), (py, px-1), (py, px+1)):
                if 0 <= ny < h and 0 <= nx < w and available[ny, nx]:
                    available[ny, nx] = False
                    queue.append((ny, nx))
        if len(pixels) >= min_pixels:
            output = np.zeros_like(mask)
            yy, xx = np.asarray(pixels).T
            output[yy, xx] = True
            return output
    return np.zeros_like(mask)

def clustered_depth_mask(depth_mm, bbox, config=None, supplied_mask=None):
    """BBox fallback: central depth mode + depth band + connected component.

    This is a localization heuristic, not semantic segmentation. Touching objects
    at the same depth, transparent surfaces and central background need real-scene
    validation; SAM2 is an optional improvement, not a requirement for coordinates.
    """
    cfg = config or VisionConfig()
    if depth_mm.ndim != 2:
        raise ValueError("Expected 2D depth")
    region = box_mask(depth_mm.shape, bbox)
    if supplied_mask is not None:
        if supplied_mask.shape != depth_mm.shape:
            raise ValueError("Segmentation and depth dimensions differ")
        region &= supplied_mask.astype(bool)
    depth_m = depth_mm.astype(float)/1000.0
    valid = region & np.isfinite(depth_m) & (depth_m >= cfg.min_depth_m) & (depth_m <= cfg.max_depth_m)
    if valid.sum() < cfg.min_valid_pixels:
        return np.zeros_like(region)
    core = box_mask(depth_mm.shape, bbox, inset_fraction=0.25) & valid
    values = depth_m[core] if core.sum() >= cfg.min_valid_pixels else depth_m[valid]
    bins = np.arange(cfg.min_depth_m, cfg.max_depth_m+2*cfg.cluster_bin_m, cfg.cluster_bin_m)
    hist, edges = np.histogram(values, bins)
    # Smooth adjacent bins so a plane split by a bin edge is not penalized.
    density = np.convolve(hist, [1, 1, 1], mode="same")
    mode_index = int(np.argmax(density))
    neighborhood = values[(values >= edges[max(0, mode_index-1)]) &
                          (values < edges[min(len(edges)-1, mode_index+2)])]
    if neighborhood.size == 0:
        return np.zeros_like(region)
    seed_z = float(np.median(neighborhood))
    candidate = valid & (np.abs(depth_m-seed_z) <= cfg.cluster_tolerance_m)
    center_xy = ((bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)
    return connected_near_center(candidate, center_xy, cfg.min_valid_pixels)

def estimate_surface(mask, depth_mm, intrinsics, detector_confidence=1.0,
                     segmentation_score=1.0, config=None):
    cfg = config or VisionConfig()
    if mask.shape != depth_mm.shape:
        raise ValueError("Mask/depth shape mismatch")
    fx, fy, cx, cy = map(float, intrinsics)
    if not np.all(np.isfinite([fx, fy, cx, cy])) or min(fx, fy) <= 0:
        raise ValueError("Invalid camera intrinsics")
    if not np.all(np.isfinite([detector_confidence, segmentation_score])):
        return None
    inner = erode(mask.astype(bool))
    if inner.sum() < cfg.min_valid_pixels:
        inner = mask.astype(bool)
    yy, xx = np.where(inner)
    z = depth_mm[inner].astype(float)/1000.0
    valid = np.isfinite(z) & (z >= cfg.min_depth_m) & (z <= cfg.max_depth_m)
    xx, yy, z = xx[valid], yy[valid], z[valid]
    if z.size < cfg.min_valid_pixels:
        return None
    # Remove isolated depth outliers without changing the observation timestamp.
    median_z = np.median(z)
    mad = np.median(np.abs(z-median_z))
    keep = np.abs(z-median_z) <= max(0.008, 4.5*mad)
    xx, yy, z = xx[keep], yy[keep], z[keep]
    if z.size < cfg.min_valid_pixels:
        return None
    points = np.column_stack(((xx-cx)*z/fx, (yy-cy)*z/fy, z))
    # Choose a real supported pixel near the mask center, never the midpoint of a hole.
    center_x, center_y = np.median(xx), np.median(yy)
    index = int(np.argmin((xx-center_x)**2+(yy-center_y)**2))
    position = points[index]
    normal = None
    # Fit a LOCAL plane in 3D metric space. This naturally handles perspective,
    # depth units and focal length; reject nonplanar/line-like neighborhoods.
    local = points[(xx-xx[index])**2+(yy-yy[index])**2 <= 15**2]
    if len(local) >= max(20, cfg.min_valid_pixels//2):
        centered = local-local.mean(axis=0)
        covariance = centered.T @ centered / len(local)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[1] > 1e-8 and eigenvalues[0]/eigenvalues[1] < 0.08:
            n = eigenvectors[:, 0]
            if np.dot(n, position) > 0:
                n = -n  # Toward camera: front-facing plane has normal (0,0,-1).
            normal = tuple(map(float, n))
    span = float(max(np.ptp(points[:, 0]), np.ptp(points[:, 1])))
    robust_spread = float(np.median(np.abs(z-np.median(z))))
    coverage = min(1.0, z.size/max(cfg.min_valid_pixels*3, 1))
    quality = (0.5+0.5*coverage)*max(0.25, 1.0-robust_spread/0.08)
    confidence = float(np.clip(detector_confidence, 0, 1)*np.clip(segmentation_score, 0, 1)*quality)
    return SurfaceEstimate(tuple(map(float, position)), normal, span, confidence, len(z))
