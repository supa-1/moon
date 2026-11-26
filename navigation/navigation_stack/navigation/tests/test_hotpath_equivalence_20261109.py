"""Differential checks for semantics-preserving mapping/frontier hot paths."""

import math
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/navi_intent_ros"))

from navi_intent_core.exploration import Pose2D
from navi_intent_core.exploration import frontier as frontier_module
from navi_intent_core.exploration.frontier import (
    extract_frontier_clusters,
    frontier_mask,
)
from navi_intent_core.exploration.occupancy import OccupancyGridMap
from navi_intent_core.exploration.traversability import reachable_mask
from navi_intent_core.exploration.types import (
    FREE,
    OCCUPIED,
    UNKNOWN,
    FrontierConfig,
    GridMapSnapshot,
    LaserScan2D,
    OccupancyMapConfig,
)


class _FullClipReferenceGrid(OccupancyGridMap):
    """The pre-optimization full-grid clamp, with all other code shared."""

    def _clip_touched(self, *index_groups):
        np.clip(self._log_odds, self.config.min_log_odds,
                self.config.max_log_odds, out=self._log_odds)


def _cluster_signature(clusters):
    return [(
        cluster.identifier,
        cluster.cells.tolist(),
        cluster.representative_cell,
        cluster.centroid_xy,
        cluster.information_gain_cells,
        cluster.span_m,
    ) for cluster in clusters]


class OccupancyTouchedClipEquivalenceTests(unittest.TestCase):
    def assert_maps_equal(self, actual, reference):
        np.testing.assert_array_equal(actual.log_odds, reference.log_odds)
        np.testing.assert_array_equal(actual.snapshot().observed,
                                      reference.snapshot().observed)
        np.testing.assert_array_equal(actual.snapshot().classification,
                                      reference.snapshot().classification)
        self.assertEqual(actual.origin_xy, reference.origin_xy)
        self.assertEqual((actual.height, actual.width),
                         (reference.height, reference.width))

    def test_random_scans_match_full_grid_clipping_exactly(self):
        config = OccupancyMapConfig(
            resolution_m=.1, size_x_m=16., size_y_m=16., auto_expand=False,
        )
        actual, reference = OccupancyGridMap(config), _FullClipReferenceGrid(config)
        rng = np.random.default_rng(20261109)
        angles = np.linspace(-math.pi, math.pi, 181, endpoint=False)
        for sequence in range(60):
            pose = Pose2D(float(rng.uniform(-1.5, 1.5)),
                          float(rng.uniform(-1.5, 1.5)),
                          float(rng.uniform(-math.pi, math.pi)))
            ranges = rng.uniform(.02, 7., angles.size)
            ranges[rng.random(angles.size) < .08] = np.inf
            ranges[rng.random(angles.size) < .03] = np.nan
            scan = LaserScan2D(ranges, angles, 6., 100. + sequence * .1)
            actual.update_scan(pose, scan)
            reference.update_scan(pose, scan)
            self.assert_maps_equal(actual, reference)

    def test_boundary_hits_duplicates_and_saturation_match_full_clip(self):
        config = OccupancyMapConfig(
            resolution_m=.25, size_x_m=2., size_y_m=2., auto_expand=False,
        )
        actual, reference = OccupancyGridMap(config), _FullClipReferenceGrid(config)
        poses_and_scans = [
            (Pose2D(-.875, -.875, 0.),
             LaserScan2D(np.asarray([1.75, 1.75, 1.75, np.inf]),
                         np.asarray([0., 0., 0., math.pi / 2]), 1.75, 1.)),
            (Pose2D(.875, .875, math.pi),
             LaserScan2D(np.asarray([1.75] * 12), np.zeros(12), 2., 2.)),
        ]
        for _ in range(20):
            for pose, scan in poses_and_scans:
                actual.update_scan(pose, scan)
                reference.update_scan(pose, scan)
                self.assert_maps_equal(actual, reference)
        self.assertLessEqual(float(actual.log_odds.max()), config.max_log_odds)
        self.assertGreaterEqual(float(actual.log_odds.min()), config.min_log_odds)


class FrontierMaskReuseEquivalenceTests(unittest.TestCase):
    def test_precomputed_mask_is_identical_and_skips_recomputation(self):
        rng = np.random.default_rng(20261109)
        for shape in ((7, 9), (31, 28), (80, 65)):
            cells = rng.choice(
                np.asarray([UNKNOWN, FREE, OCCUPIED], dtype=np.int8),
                size=shape,
                p=(.35, .55, .10),
            )
            cells[shape[0] // 2, shape[1] // 2] = FREE
            snapshot = GridMapSnapshot(
                probability=np.where(cells == FREE, .1,
                                     np.where(cells == OCCUPIED, .9, .5)),
                observed=cells != UNKNOWN,
                classification=cells,
                resolution_m=.1,
                origin_xy=(-2., -3.),
            )
            traversable = cells == FREE
            start = (shape[0] // 2, shape[1] // 2)
            reachable = reachable_mask(traversable, start)
            computed = frontier_mask(snapshot, reachable)
            config = FrontierConfig(min_cluster_cells=1, information_radius_m=.6)
            baseline = extract_frontier_clusters(
                snapshot, reachable, traversable, config)
            with mock.patch.object(
                frontier_module, "frontier_mask",
                side_effect=AssertionError("frontier mask was recomputed"),
            ):
                reused = extract_frontier_clusters(
                    snapshot, reachable, traversable, config,
                    precomputed_frontier_mask=computed)
            self.assertEqual(_cluster_signature(reused), _cluster_signature(baseline))

    def test_precomputed_mask_shape_is_validated(self):
        cells = np.full((4, 5), FREE, dtype=np.int8)
        snapshot = GridMapSnapshot(
            probability=np.full(cells.shape, .1),
            observed=np.ones(cells.shape, dtype=bool),
            classification=cells,
            resolution_m=.1,
            origin_xy=(0., 0.),
        )
        with self.assertRaisesRegex(ValueError, "precomputed frontier mask shape"):
            extract_frontier_clusters(
                snapshot, np.ones(cells.shape, dtype=bool),
                np.ones(cells.shape, dtype=bool), FrontierConfig(),
                precomputed_frontier_mask=np.ones((3, 5), dtype=bool))


if __name__ == "__main__":
    unittest.main()
