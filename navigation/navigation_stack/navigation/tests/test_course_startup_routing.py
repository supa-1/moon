"""Observed entrance detours must survive sparse drawing-centreline holes."""
import unittest

import numpy as np

from test_adaptive_recovery import course, observed_course
from test_turn_return import Pose2D, scan, UNKNOWN, OCCUPIED
from navi_intent_core.exploration.planning import traversable_line_of_sight


class CourseEntranceRoutingTests(unittest.TestCase):
    def test_sparse_unknown_centerline_uses_observed_free_detour(self):
        snapshot = observed_course(known_to=.75)
        for x in (.10, .15, .20, .25):
            cell = snapshot.world_to_cell((x, 0.))
            snapshot.classification[cell] = UNKNOWN
            snapshot.observed[cell] = False
            snapshot.probability[cell] = .5
        original = snapshot.classification.copy()
        explorer = course(snapshot, fallback_motion=False)
        decision = explorer.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertEqual(decision.reason, 'course_tracking_to_junction')
        self.assertFalse(decision.should_stop)
        self.assertGreater(explorer._course_progress_goal[0], .6)
        planned, mask = explorer._course_layers()
        cells = [planned.world_to_cell(point) for point in decision.path_xy]
        self.assertTrue(all(cell is not None and mask[cell] for cell in cells))
        self.assertTrue(all(traversable_line_of_sight(mask, a, b)
                            for a, b in zip(cells, cells[1:])))
        np.testing.assert_array_equal(snapshot.classification, original)

    def test_unknown_full_width_gap_is_not_crossed_to_visible_island(self):
        snapshot = observed_course(known_to=.75)
        for x in np.arange(.25, .451, .025):
            for y in np.arange(-.5, .501, .025):
                cell = snapshot.world_to_cell((x, y))
                snapshot.classification[cell] = UNKNOWN
                snapshot.observed[cell] = False
                snapshot.probability[cell] = .5
        explorer = course(snapshot, fallback_motion=False)
        explorer.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertIsNotNone(explorer._course_progress_goal)
        self.assertLess(explorer._course_progress_goal[0], .25)

    def test_occupied_wall_is_not_crossed_to_visible_island(self):
        snapshot = observed_course(known_to=1.1)
        for y in np.arange(-.5, .501, .025):
            cell = snapshot.world_to_cell((.55, y))
            snapshot.classification[cell] = OCCUPIED
            snapshot.observed[cell] = True
            snapshot.probability[cell] = .98
        explorer = course(snapshot, fallback_motion=False)
        explorer.update(Pose2D(0., 0., 0.), scan(100.))
        self.assertIsNotNone(explorer._course_progress_goal)
        self.assertLess(explorer._course_progress_goal[0], .3)


if __name__ == '__main__':
    unittest.main()
