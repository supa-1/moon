"""Exercise launch assembly without ROS, including effective per-node overrides."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src/navi_intent_ros'))

class Item:
    def __init__(self, *args, **kwargs): self.args, self.kwargs = args, kwargs
    def perform(self, context): return context[self.args[0]]


class LaunchBudgetTests(unittest.TestCase):
    def test_planner_output_have_one_effective_budget(self):
        package = Path(__file__).resolve().parents[1]/'src/navi_intent_ros'
        modules = {name: types.ModuleType(name) for name in (
            'ament_index_python', 'ament_index_python.packages', 'launch', 'launch.actions',
            'launch.conditions', 'launch.substitutions', 'launch_ros', 'launch_ros.actions',
            'launch_ros.parameter_descriptions')}
        modules['ament_index_python.packages'].get_package_share_directory = lambda _: str(package)
        for mod, names in {'launch':['LaunchDescription'], 'launch.actions':['DeclareLaunchArgument','OpaqueFunction'],
            'launch.conditions':['IfCondition'], 'launch.substitutions':['LaunchConfiguration'],
            'launch_ros.actions':['Node'], 'launch_ros.parameter_descriptions':['ParameterValue']}.items():
            for name in names: setattr(modules[mod], name, Item)
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location('launch_budget_under_test', package/'launch/continuous_navigation.launch.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            description = module.generate_launch_description()
            self.assertEqual(description.args[0][0].args[0], 'runtime_budget_file')
            nodes = module._runtime_nodes({'runtime_budget_file':str(package/'config/runtime_budget.json')})
            contract_action = next(n for n in nodes
                if n.kwargs.get('function') is module._planning_and_output_nodes)
            # Exercise launch binding separately from the YAML parser; parser
            # availability must not determine whether timing wiring is tested.
            with patch.object(module, 'arrival_node_overrides', return_value=(
                    {'continuous_arrival_stop_slack_m': .15}, {'goal_tolerance_m': .15},
                    {'reason': 'profile_goal_tolerance'})):
                nodes.extend(module._planning_and_output_nodes(
                    {'params_file': str(package/'config/continuous_explore.yaml')},
                    **contract_action.kwargs['kwargs']))
            by_name = {n.kwargs['name']:n for n in nodes if 'name' in n.kwargs}
            planner = by_name['navi_intent_planner'].kwargs['parameters'][1]
            intent = by_name['navi_intent_output'].kwargs['parameters'][1]
            self.assertEqual(planner['worker_max_result_age_s'], intent['max_plan_age_s'])
            self.assertEqual(planner['lio_quality_max_age_s'], intent['lio_quality_max_age_s'])
            self.assertTrue(planner['lio_quality_required'])
            self.assertTrue(intent['lio_quality_required'])
            self.assertNotIn('worker_max_result_age_s', intent)
            self.assertEqual(by_name['navi_intent_planner'].kwargs['parameters'][2],
                             {'continuous_arrival_stop_slack_m': .15})
            self.assertEqual(by_name['navi_intent_output'].kwargs['parameters'][2],
                             {'goal_tolerance_m': .15})

if __name__ == '__main__': unittest.main()
