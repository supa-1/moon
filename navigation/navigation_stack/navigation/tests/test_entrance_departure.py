"""One-search entrance classification: conservative ties, fresh map, no SDK."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))
from navi_intent_core.exploration.entrance_departure import (
    shortest_path_departure_flags, NO_HOME_DEPARTURE, NONREAR_DEPARTURE,
    REAR_DEPARTURE, UNCERTAIN_DEPARTURE)
from navi_intent_core.exploration.planning import astar_path, dijkstra_grid
from navi_intent_core.exploration.types import FREE, OCCUPIED, GridMapSnapshot


def scene(mask, resolution=.1, origin=None):
    origin = origin or (-mask.shape[1]*resolution/2., -mask.shape[0]*resolution/2.)
    return GridMapSnapshot(np.where(mask, .1, .9), np.ones(mask.shape, bool),
        np.where(mask, FREE, OCCUPIED).astype(np.int8), resolution, origin)


def path_flag(snapshot, path, home, yaw):
    if not len(path):
        return 0
    points = np.asarray([snapshot.cell_to_world(cell) for cell in path])
    inside = np.flatnonzero(np.linalg.norm(points-np.asarray(home), axis=1) <= .5)
    if not len(inside) or inside[-1]+1 == len(points):
        return NO_HOME_DEPARTURE
    x, y = points[inside[-1]+1]-np.asarray(home)
    error = math.atan2(math.sin(math.atan2(y, x)-yaw), math.cos(math.atan2(y, x)-yaw))
    return REAR_DEPARTURE if abs(error) >= math.radians(120.) else NONREAR_DEPARTURE


class EntranceDepartureTests(unittest.TestCase):
    def test_rear_apron_excludes_but_cave_curving_behind_home_remains(self):
        mask = np.zeros((41, 51), bool)
        mask[20, :36] = True
        mask[20:31, 35] = True
        mask[30, 15:36] = True
        snapshot, start, home = scene(mask), (20, 25), (0., 0.)
        distance, parents = dijkstra_grid(mask, start, .1)
        saved_distance, saved_parents = distance.copy(), parents.copy()
        flags = shortest_path_departure_flags(snapshot, mask, distance, start, home, 0.)
        self.assertEqual(flags[20, 0], REAR_DEPARTURE)
        self.assertEqual(flags[30, 15], NONREAR_DEPARTURE)
        self.assertEqual(flags[start], NO_HOME_DEPARTURE)
        # Parallel passages separated by a wall must not share departure evidence.
        self.assertEqual(flags[25, 15], 0)
        np.testing.assert_array_equal(distance, saved_distance)
        np.testing.assert_array_equal(parents, saved_parents)

    def test_equal_shortest_ties_keep_the_branch_when_any_route_is_not_rear(self):
        mask = np.ones((31, 41), bool)
        snapshot, start = scene(mask), (15, 35)
        distance, _ = dijkstra_grid(mask, start, .1)
        flags = shortest_path_departure_flags(snapshot, mask, distance, start, (0., 0.), 0.)
        self.assertEqual(flags[15, 0], REAR_DEPARTURE)
        self.assertTrue(flags[7, 0] & REAR_DEPARTURE)
        self.assertTrue(flags[7, 0] & (NO_HOME_DEPARTURE | NONREAR_DEPARTURE))
        self.assertNotEqual(flags[7, 0], REAR_DEPARTURE)

    def test_random_goals_never_newly_exclude_an_old_nonrear_shortest_route(self):
        rng = np.random.default_rng(20261105)
        for density in (.55, .8, 1.):
            for yaw in (0., .7, math.pi):
                mask = rng.random((11, 15)) < density
                start = (5, 12)
                mask[start] = True
                snapshot = scene(mask, .15)
                distance, _ = dijkstra_grid(mask, start, .15)
                flags = shortest_path_departure_flags(snapshot, mask, distance, start, (0., 0.), yaw)
                for goal in np.ndindex(mask.shape):
                    if flags[goal] == REAR_DEPARTURE:
                        old = astar_path(mask, start, goal, .15)
                        self.assertEqual(path_flag(snapshot, old, (0., 0.), yaw),
                                         REAR_DEPARTURE, (density, yaw, goal))
                self.assertFalse(np.any(flags[np.isfinite(distance) & mask] & UNCERTAIN_DEPARTURE))

    def test_changed_map_and_new_home_get_new_evidence_without_reset_hooks(self):
        mask = np.zeros((41, 51), bool)
        mask[20, :36] = True
        mask[20:31, 35] = True
        mask[30, 15:36] = True
        snapshot, start, goal = scene(mask), (20, 25), (30, 15)
        distance, _ = dijkstra_grid(mask, start, .1)
        old = shortest_path_departure_flags(snapshot, mask, distance, start, (0., 0.), 0.)
        moved_home = shortest_path_departure_flags(snapshot, mask, distance, start, (1., 1.), 0.)
        self.assertEqual(old[goal], NONREAR_DEPARTURE)
        self.assertEqual(moved_home[goal], REAR_DEPARTURE)
        mask[25, 35] = False
        changed = scene(mask)
        distance, _ = dijkstra_grid(mask, start, .1)
        new = shortest_path_departure_flags(changed, mask, distance, start, (0., 0.), 0.)
        self.assertEqual(new[goal], 0)
        self.assertEqual(old[goal], NONREAR_DEPARTURE)

    def test_diagonal_corner_and_incomplete_distance_evidence_cannot_exclude(self):
        mask = np.eye(9, dtype=bool)
        snapshot = scene(mask, .2)
        distance, _ = dijkstra_grid(mask, (4, 4), .2)
        flags = shortest_path_departure_flags(snapshot, mask, distance, (4, 4), (0., 0.), 0.)
        self.assertEqual(np.count_nonzero(flags), 1)
        mask = np.ones((11, 15), bool)
        snapshot = scene(mask, .15)
        distance = np.full(mask.shape, np.inf)
        distance[5, 7], distance[5, 0] = 0., 1.05
        flags = shortest_path_departure_flags(snapshot, mask, distance, (5, 7), (0., 0.), 0.)
        self.assertEqual(flags[5, 0], UNCERTAIN_DEPARTURE)
        with self.assertRaises(ValueError):
            shortest_path_departure_flags(snapshot, mask, distance[:-1], (5, 7), (0., 0.), 0.)


if __name__ == '__main__':
    unittest.main()
