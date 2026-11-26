"""Exercise the real adapter parameter methods without importing ROS."""
import ast
from dataclasses import fields
from pathlib import Path
import re
from types import SimpleNamespace as NS
import unittest
import time

from test_continuous_mission import Base
from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer


class ContinuousParameterTests(unittest.TestCase):
    def reset_method(self):
        path = (Path(__file__).resolve().parents[1] / 'src/navi_intent_ros/'
                'navi_intent_ros/continuous_exploration_node.py')
        owner = next(node for node in ast.parse(path.read_text()).body
                     if isinstance(node, ast.ClassDef))
        method = next(node for node in owner.body
                      if isinstance(node, ast.FunctionDef) and node.name == '_reset_core')
        parent = NS(_reset_core=lambda node: setattr(node, '_explorer', Base()))
        scope = dict(fields=fields, ContinuousConfig=ContinuousConfig,
                     ContinuousExplorer=ContinuousExplorer, time=time,
                     CourseExplorationNode=parent, ExplorationNode=parent)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), scope)
        return scope['_reset_core']

    def node(self, **overrides):
        defaults = ContinuousConfig()
        parameters = {'continuous_' + field.name: getattr(defaults, field.name)
                      for field in fields(ContinuousConfig)}
        parameters['continuous_task_mode'] = 'explore'
        parameters.update(overrides)
        return NS(get_parameter=lambda key: NS(value=parameters[key]),
                  _control_active=True), parameters

    def test_every_field_is_loaded_with_its_native_type(self):
        node, parameters = self.node(continuous_known_unvisited_routes_enabled=False,
                                     continuous_recovery_cycles_before_defer=3,
                                     continuous_branch_retry_s=12)
        self.reset_method()(node)
        for field in fields(ContinuousConfig):
            value = getattr(node._explorer.continuous_config, field.name)
            default = getattr(ContinuousConfig(), field.name)
            self.assertEqual(value, parameters['continuous_' + field.name])
            self.assertIs(type(value), type(default))

    def test_bounded_ledger_defaults_match_both_production_profiles(self):
        defaults = ContinuousConfig()
        self.assertEqual(defaults.ledger_max_new_tasks_per_refresh, 2)
        self.assertEqual(defaults.ledger_candidate_workset_size, 8)

        navigation_root = Path(__file__).resolve().parents[1]
        profiles = (
            navigation_root / 'src/navi_intent_ros/config/continuous_explore.yaml',
            navigation_root.parent / 'profiles/continuous_explore.yaml',
        )
        expected = {
            'continuous_ledger_max_new_tasks_per_refresh': 2,
            'continuous_ledger_candidate_workset_size': 8,
        }
        for profile in profiles:
            text = profile.read_text(encoding='utf-8')
            for name, value in expected.items():
                matches = re.findall(
                    rf'^\s*{re.escape(name)}:\s*(\d+)\s*$', text,
                    flags=re.MULTILINE)
                self.assertEqual(matches, [str(value)],
                                 f'{profile}: {name}')

    def test_physical_terminal_coverage_gate_is_explicit_in_profiles(self):
        self.assertEqual(
            ContinuousConfig().physical_terminal_min_forward_beams, 20)
        navigation_root = Path(__file__).resolve().parents[1]
        for profile in (
                navigation_root / 'src/navi_intent_ros/config/continuous_explore.yaml',
                navigation_root.parent / 'profiles/continuous_explore.yaml'):
            text = profile.read_text(encoding='utf-8')
            self.assertEqual(re.findall(
                r'^\s*continuous_physical_terminal_min_forward_beams:\s*(\d+)\s*$',
                text, flags=re.MULTILINE), ['20'], str(profile))

    def test_bool_cannot_masquerade_as_retry_count(self):
        node, _ = self.node(continuous_recovery_cycles_before_defer=True)
        with self.assertRaisesRegex(ValueError, 'must be int'):
            self.reset_method()(node)

    def test_integer_cannot_masquerade_as_boolean_switch(self):
        node, _ = self.node(continuous_known_unvisited_routes_enabled=1)
        with self.assertRaisesRegex(ValueError, 'must be bool'):
            self.reset_method()(node)

    def test_40_by_30_footprint_is_identical_in_all_four_profiles(self):
        navigation_root = Path(__file__).resolve().parents[1]
        profiles = (
            navigation_root / 'src/navi_intent_ros/config/continuous_explore.yaml',
            navigation_root / 'src/navi_intent_ros/config/continuous_course.yaml',
            navigation_root.parent / 'profiles/continuous_explore.yaml',
            navigation_root.parent / 'profiles/continuous_course.yaml',
        )
        for profile in profiles:
            text = profile.read_text(encoding='utf-8')
            self.assertEqual(re.findall(
                r'^\s*continuous_footprint_length_m:\s*([0-9.]+)\s*$',
                text, flags=re.MULTILINE), ['0.40'], str(profile))
            self.assertEqual(re.findall(
                r'^\s*continuous_footprint_width_m:\s*([0-9.]+)\s*$',
                text, flags=re.MULTILINE), ['0.30'], str(profile))

    def test_unknown_exploration_uses_fixed_180_not_reverse_retrace(self):
        self.assertFalse(ContinuousConfig().reverse_retrace_enabled)
        navigation_root = Path(__file__).resolve().parents[1]
        explore_profiles = (
            navigation_root / 'src/navi_intent_ros/config/continuous_explore.yaml',
            navigation_root.parent / 'profiles/continuous_explore.yaml',
        )
        course_profiles = (
            navigation_root / 'src/navi_intent_ros/config/continuous_course.yaml',
            navigation_root.parent / 'profiles/continuous_course.yaml',
        )
        for profile in explore_profiles:
            text = profile.read_text(encoding='utf-8')
            self.assertEqual(re.findall(
                r'^\s*continuous_reverse_retrace_enabled:\s*(true|false)\s*$',
                text, flags=re.MULTILINE), ['false'], str(profile))
        for profile in course_profiles:
            text = profile.read_text(encoding='utf-8')
            self.assertNotRegex(text,
                r'^\s*continuous_reverse_retrace_enabled:\s*true\s*$', str(profile))


if __name__ == '__main__':
    unittest.main()
