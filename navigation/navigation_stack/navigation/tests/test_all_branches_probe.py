"""The external coverage oracle must not certify an unvisited fork or loop."""
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from all_branches_probe import PhysicalCave, Scanner, Pose2D


class IndependentCoverageTests(unittest.TestCase):
    def test_straight_trunk_does_not_cover_short_side_arm(self):
        cave = PhysicalCave('short_side')
        trace = np.linspace((0., 0.), (3., 0.), 101)
        report = cave.coverage(trace)
        self.assertFalse(report['all_terminals_visited'])
        self.assertFalse(report['edges']['j--side']['complete'])
        self.assertAlmostEqual(report['terminal_min_distance_m']['side'], .65)

    def test_short_cave_standing_near_home_is_not_terminal_visit(self):
        cave = PhysicalCave('short_cave')
        report = cave.coverage(np.linspace((0., 0.), (.2, 0.), 21))
        self.assertFalse(report['all_terminals_visited'])
        self.assertTrue(cave.coverage(np.linspace((0., 0.), (.4, 0.), 21))['all_terminals_visited'])

    def test_two_ends_visited_does_not_complete_three_branch_fixture(self):
        cave = PhysicalCave('trident')
        trace = [(0., 0.), (2., 0.), (2., 2.), (2., 0.), (2., -2.), (2., 0.), (0., 0.)]
        rows = [np.linspace(a, b, 21) for a, b in zip(trace, trace[1:])]
        report = cave.coverage(np.vstack(rows))
        self.assertFalse(report['all_edges_covered'])
        self.assertFalse(report['all_terminals_visited'])
        self.assertFalse(report['edges']['j--front']['complete'])

    def test_terminal_arrival_alone_does_not_prove_loop_traversal(self):
        cave = PhysicalCave('loop_with_spur')
        rows = [np.linspace(cave.nodes[a], cave.nodes[b], 21)
                for a, b in [('home', 'a'), ('a', 'b'), ('b', 'c'), ('c', 'spur')]]
        report = cave.coverage(np.vstack(rows))
        self.assertTrue(report['all_terminals_visited'])
        self.assertFalse(report['all_edges_covered'])
        self.assertFalse(report['edges']['d--a']['complete'])

    def test_sampling_all_fixture_edges_covers_each_nested_arm(self):
        cave = PhysicalCave('nested')
        trace = np.vstack(list(cave.edge_samples.values()))
        report = cave.coverage(trace)
        self.assertTrue(report['all_edges_covered'])
        self.assertTrue(report['all_terminals_visited'])

    def test_scan_startup_modes_are_distinct_and_do_not_supply_physical_map(self):
        scanner = Scanner(PhysicalCave('trident'))
        missing = scanner.scan(Pose2D(0., 0., 0.), 100., 'missing')
        sparse = scanner.scan(Pose2D(0., 0., 0.), 100., 'sparse')
        occluded = scanner.scan(Pose2D(0., 0., 0.), 100., 'self_occluded')
        self.assertTrue(np.all(np.isnan(missing.ranges_m)))
        self.assertLessEqual(np.sum(np.isfinite(sparse.ranges_m)), 3)
        self.assertTrue(np.any(occluded.ranges_m == .15))
        self.assertFalse(hasattr(missing, 'classification'))


if __name__ == '__main__':
    unittest.main()
