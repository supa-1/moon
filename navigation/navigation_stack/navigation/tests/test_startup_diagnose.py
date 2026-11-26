"""Offline checks for the read-only startup diagnostic report helpers."""
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest


path = Path(__file__).resolve().parents[1]/'tools/startup_diagnose.py'
spec = importlib.util.spec_from_file_location('startup_diagnose', path)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def header():
    return NS(frame_id='base_link', stamp=NS(sec=100, nanosec=0))


class StartupDiagnosticTests(unittest.TestCase):
    def test_missing_forward_returns_are_reported_as_unknown_not_free(self):
        scan = NS(header=header(), angle_min=-math.pi, angle_increment=math.pi/4.,
            range_min=.05, range_max=8.,
            ranges=[1., 1., 1., math.inf, math.inf, math.inf, 1., 1.])
        result = probe.scan_summary(scan, 100.1)
        self.assertEqual(result['sectors']['front']['finite_observed'], 0)
        self.assertEqual(result['counts']['positive_inf_empty_bin'], 3)
        self.assertIsNone(result['sectors']['front']['minimum_m'])
        self.assertAlmostEqual(result['header_age_s'], .1)

    def test_occupied_unknown_and_uncertain_map_values_are_separate(self):
        origin = NS(position=NS(x=-.15, y=-.15), orientation=NS(x=0., y=0., z=0., w=1.))
        grid = NS(header=header(), info=NS(width=3, height=3, resolution=.1, origin=origin),
            data=[0, 40, -1, 20, 80, -1, 35, 64, 100])
        result = probe.map_summary(grid, (0., 0., 0.))
        self.assertEqual(result['center_cell_value'], 80)
        self.assertEqual(result['nearby_counts'], dict(unknown=2, free_0_to_35=3,
            uncertain_36_to_64=2, occupied_65_to_100=2))

    def test_rotated_map_origin_uses_correct_current_cell(self):
        origin = NS(position=NS(x=0., y=0.), orientation=NS(x=0., y=0.,
            z=math.sin(math.pi/4), w=math.cos(math.pi/4)))
        grid = NS(header=header(), info=NS(width=2, height=2, resolution=1., origin=origin),
            data=[10, 20, 30, 40])
        self.assertEqual(probe.map_summary(grid, (-.5, 1.5, 0.))['center_cell_value'], 20)

    def test_humble_parameter_values_keep_bool_and_integer_types(self):
        self.assertIs(probe.parameter_value(NS(type=1, bool_value=False)), False)
        self.assertEqual(probe.parameter_value(NS(type=2, integer_value=3)), 3)
        self.assertIsNone(probe.parameter_value(NS(type=0)))


if __name__ == '__main__':
    unittest.main()
