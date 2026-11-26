# Vendored 2026-10-04: expose only exploration dependencies, without rendering.
"""Frontier exploration based on local scans and a NumPy occupancy grid."""
from navi_intent_core.types import Pose2D
from .controller import FrontierExplorer
from .occupancy import OccupancyGridMap
from .types import (
    FREE, OCCUPIED, UNCERTAIN, UNKNOWN, ExplorerConfig, ExplorationDecision,
    ExplorationState, FrontierCluster, FrontierConfig, GridMapSnapshot,
    LaserScan2D, OccupancyMapConfig, PlannerConfig, TraversabilityConfig,
)

__all__ = [
    'Pose2D', 'FrontierExplorer', 'OccupancyGridMap', 'FREE', 'OCCUPIED',
    'UNCERTAIN', 'UNKNOWN', 'ExplorerConfig', 'ExplorationDecision',
    'ExplorationState', 'FrontierCluster', 'FrontierConfig', 'GridMapSnapshot',
    'LaserScan2D', 'OccupancyMapConfig', 'PlannerConfig', 'TraversabilityConfig',
]
