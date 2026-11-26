"""Detached arrays, independently stamped layers, and bounded presentation."""
from dataclasses import FrozenInstanceError
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_core.exploration.occupancy import OccupancyGridMap
from navi_intent_core.exploration.types import OccupancyMapConfig
from navi_intent_ros.presentation import (LatestPresentationWorker, PresentationFrame,
    StampedLayer, capture_map, capture_path, occupancy_values, merge_presentations)


class PresentationTests(unittest.TestCase):
    def test_map_detaches_only_readonly_raw_layers_and_matches_original_grid_values(self):
        grid = OccupancyGridMap(OccupancyMapConfig(size_x_m=2., size_y_m=2., resolution_m=.1))
        grid._log_odds[:] = np.linspace(-5., 5., grid._log_odds.size).reshape(grid._log_odds.shape)
        grid._observed[::2] = True
        snapshot = grid.snapshot()
        captured = capture_map(grid, 123)
        expected = np.full(snapshot.probability.shape, -1, dtype=np.int8)
        expected[snapshot.observed] = np.rint(
            snapshot.probability[snapshot.observed].astype(np.float64)*100.).astype(np.int8)
        values = occupancy_values(captured)
        self.assertEqual(values.typecode, 'b')
        self.assertEqual(values.tobytes(), expected.tobytes())
        grid.reset()
        self.assertEqual(occupancy_values(captured).tobytes(), expected.tobytes())
        self.assertFalse(captured.log_odds.flags.writeable)
        self.assertFalse(captured.observed.flags.writeable)
        with self.assertRaises(FrozenInstanceError):
            captured.origin_xy = (9., 9.)

    def test_path_is_readonly_and_does_not_alias_live_route(self):
        route = np.array([[0., 0.], [1., 2.]])
        captured = capture_path(route)
        route[:] = 50.
        np.testing.assert_array_equal(captured, [[0., 0.], [1., 2.]])
        self.assertFalse(captured.flags.writeable)

    def test_one_pending_envelope_keeps_due_map_when_newer_waypoint_arrives(self):
        map_layer, path_layer = StampedLayer(100, 'map'), StampedLayer(101, 'path')
        previous = PresentationFrame(1, map_layer, path_layer, StampedLayer(102, 'waypoint-old'))
        latest = PresentationFrame(1, waypoint=StampedLayer(103, 'waypoint-new'))
        merged = merge_presentations(previous, latest)
        self.assertIs(merged.map, map_layer)
        self.assertIs(merged.path, path_layer)
        self.assertEqual(merged.waypoint.stamp_ns, 103)
        self.assertIs(merge_presentations(previous, PresentationFrame(2)).map, None)

    def test_overload_coalesces_bounded_layers_without_canceling_running_frame(self):
        completed = []
        worker = None
        def present(work):
            if work.payload.map is not None and work.payload.map.value == 'running-map':
                worker.submit(PresentationFrame(1, map=StampedLayer(2, 'pending-map')))
                for count in range(1000):
                    worker.submit(PresentationFrame(1, waypoint=StampedLayer(count+3, count)))
                self.assertTrue(worker.current(work.generation))
            completed.append(work.payload)
        worker = LatestPresentationWorker(present, start=False)
        worker.submit(PresentationFrame(1, map=StampedLayer(1, 'running-map')))
        worker.run_one()
        self.assertEqual(worker.status()['pending_frames'], 1)
        worker.run_one()
        self.assertFalse(worker.run_one())
        self.assertEqual(len(completed), 2)
        self.assertEqual(completed[-1].map.value, 'pending-map')
        self.assertEqual(completed[-1].waypoint.value, 999)

    def test_epoch_invalidation_discards_pending_layers_and_shutdown_rejects_new(self):
        frames = []
        worker = LatestPresentationWorker(lambda work: frames.append(work.payload), start=False)
        worker.submit(PresentationFrame(1, map=StampedLayer(1, 'old')))
        worker.invalidate()
        worker.submit(PresentationFrame(2, waypoint=StampedLayer(2, 'new')))
        worker.run_one()
        self.assertEqual(len(frames), 1)
        self.assertIsNone(frames[0].map)
        worker.close()
        self.assertFalse(worker.submit(PresentationFrame(3)))


if __name__ == '__main__':
    unittest.main()
