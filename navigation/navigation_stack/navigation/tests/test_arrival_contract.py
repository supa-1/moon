"""One profile value controls output stopping and optional arrival-region slack."""
from pathlib import Path
import importlib.util
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/navi_intent_ros'))
from navi_intent_ros.arrival_contract import arrival_node_overrides, arrival_overrides_for_profile
from navi_intent_ros.intent_core import IntentConfig


class ArrivalContractTests(unittest.TestCase):
    def read(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'profile.yaml'
            path.write_text(text, encoding='utf-8')
            return arrival_node_overrides(path)

    def test_actual_profile_tolerance_is_shared_for_default_and_nondefault_values(self):
        for value in (.05, .10, .15):
            with self.subTest(value=value):
                planner, output, info = arrival_overrides_for_profile(
                    {'navi_intent_output': {'ros__parameters': {'goal_tolerance_m': value}}})
                self.assertTrue(info['enabled'])
                self.assertEqual(planner['continuous_arrival_stop_slack_m'], value)
                self.assertEqual(output['goal_tolerance_m'], value)

    def test_absent_value_uses_actual_output_default(self):
        for profile in ({'navi_intent_output': {'ros__parameters': {}}},
                        {'navi_intent_planner': {'ros__parameters': {}}}):
            with self.subTest(profile=profile):
                planner, output, info = arrival_overrides_for_profile(profile)
                self.assertTrue(info['enabled'])
                self.assertEqual(output['goal_tolerance_m'], IntentConfig().goal_tolerance_m)
                self.assertEqual(planner['continuous_arrival_stop_slack_m'], output['goal_tolerance_m'])

    def test_unsupported_ros_matching_preserves_output_and_disables_optimization(self):
        for profile in ({'/**': {'ros__parameters': {'goal_tolerance_m': .15}}},
                        {'/navi_intent_output': {'ros__parameters': {'goal_tolerance_m': .15}}},
                        {'robot': {'navi_intent_output': {'ros__parameters': {}}}},
                        {'goal_tolerance_m': .15}, []):
            with self.subTest(profile=profile):
                planner, output, info = arrival_overrides_for_profile(profile)
                self.assertFalse(info['enabled'])
                self.assertEqual(planner['continuous_arrival_stop_slack_m'], 0.)
                self.assertEqual(output, {})

    def test_invalid_or_missing_file_cannot_publish_a_guessed_output_tolerance(self):
        for value in (True, 0, -.1, float('nan'), float('inf'), '.15', 10**1000):
            with self.subTest(value=value):
                planner, output, info = arrival_overrides_for_profile(
                    {'navi_intent_output': {'ros__parameters': {'goal_tolerance_m': value}}})
                self.assertFalse(info['enabled'])
                self.assertEqual(planner['continuous_arrival_stop_slack_m'], 0.)
                self.assertEqual(output, {})
        planner, output, info = arrival_node_overrides(ROOT/'does-not-exist-arrival-profile.yaml')
        self.assertFalse(info['enabled'])
        self.assertEqual(output, {})
        self.assertEqual(planner['continuous_arrival_stop_slack_m'], 0.)

    @unittest.skipUnless(importlib.util.find_spec('yaml'), 'PyYAML unavailable in this offline runtime')
    def test_shipped_continuous_profiles_match_output_stop_tolerance(self):
        for name in ('continuous_explore.yaml', 'continuous_course.yaml'):
            with self.subTest(name=name):
                planner, output, info = arrival_node_overrides(
                    ROOT/'src/navi_intent_ros/config'/name)
                self.assertTrue(info['enabled'])
                self.assertEqual(output['goal_tolerance_m'], .05)
                self.assertEqual(planner['continuous_arrival_stop_slack_m'], .05)

    @unittest.skipUnless(importlib.util.find_spec('yaml'), 'PyYAML unavailable in this offline runtime')
    def test_ambiguous_duplicate_yaml_keys_disable_optimization(self):
        planner, output, info = self.read(
            'navi_intent_output:\n  ros__parameters:\n'
            '    goal_tolerance_m: .05\n    goal_tolerance_m: .15\n')
        self.assertFalse(info['enabled'])
        self.assertEqual(output, {})
        self.assertEqual(planner['continuous_arrival_stop_slack_m'], 0.)

    def test_missing_yaml_parser_preserves_output_and_old_route_behavior(self):
        with patch.dict(sys.modules, {'yaml': None}):
            planner, output, info = self.read('navi_intent_output:\n  ros__parameters: {}\n')
        self.assertEqual(info['reason'], 'yaml_parser_unavailable')
        self.assertEqual(output, {})
        self.assertEqual(planner['continuous_arrival_stop_slack_m'], 0.)


if __name__ == '__main__':
    unittest.main()
