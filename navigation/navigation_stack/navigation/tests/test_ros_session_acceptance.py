"""Offline harness contracts only; never imply the ROS acceptance was run."""
import ast
import importlib.util
import json
from pathlib import Path
import unittest

SOURCE = Path(__file__).resolve().parents[1] / 'tools/ros_session_acceptance.py'
spec = importlib.util.spec_from_file_location('ros_session_acceptance', SOURCE)
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


class AcceptanceHarnessTests(unittest.TestCase):
    def test_import_is_ros_free_and_domain_configuration_precedes_ros_import(self):
        tree = ast.parse(SOURCE.read_text())
        top_imports = [name.name for item in tree.body if isinstance(item, ast.Import) for name in item.names]
        self.assertNotIn('rclpy', top_imports)
        constructor = next(method for node in tree.body if isinstance(node, ast.ClassDef)
                           and node.name == 'RosAcceptance' for method in node.body
                           if isinstance(method, ast.FunctionDef) and method.name == '__init__')
        lines = ast.unparse(constructor)
        self.assertLess(lines.index('os.environ.update'), lines.index('import rclpy'))

    def test_isolation_removes_remote_discovery_overrides_without_mutating_parent(self):
        original = dict(ROS_DOMAIN_ID='0', ROS_LOCALHOST_ONLY='0', ROS_DISCOVERY_SERVER='remote:11811',
                        CYCLONEDDS_URI='custom.xml', PATH='/bin')
        isolated = harness.isolated_environment(86, original)
        self.assertEqual(isolated, dict(ROS_DOMAIN_ID='86', ROS_LOCALHOST_ONLY='1', PATH='/bin'))
        self.assertEqual(original['ROS_DOMAIN_ID'], '0')
        for value in (0, -1, 233, True):
            with self.assertRaises(ValueError):
                harness.isolated_environment(value, {})

    def test_only_real_planner_and_advisory_output_are_launched(self):
        commands = harness.child_commands()
        self.assertEqual([command[:4] for command in commands], [
            ['ros2', 'run', 'navi_intent_ros', 'exploration_node'],
            ['ros2', 'run', 'navi_intent_ros', 'intent_node']])
        for command in commands:
            self.assertIn('lio_quality_required:=true', command)
            self.assertNotIn('shell', command)

    def test_quality_publisher_offers_reliable_for_both_actual_subscription_requests(self):
        tree = ast.parse(SOURCE.read_text())
        assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)]
        quality_qos = next(node.value for node in assignments
                           if any(isinstance(target, ast.Name) and target.id == 'quality_qos'
                                  for target in node.targets))
        self.assertIn('ReliabilityPolicy.RELIABLE', ast.unparse(quality_qos))
        quality_pub = next(node.value for node in assignments
                           if any(isinstance(target, ast.Attribute) and target.attr == 'quality_pub'
                                  for target in node.targets))
        self.assertEqual(ast.unparse(quality_pub.args[2]), 'quality_qos')

    def test_synthetic_quality_preserves_source_and_publication_clock_roles(self):
        value = harness.quality_payload('session-a', 99., 10, 100.)
        self.assertEqual((value['localization_session_id'], value['session_started_s'], value['sequence']),
                         ('session-a', 99., 10))
        self.assertAlmostEqual(value['stamp_s']-value['source_stamp_s'], .03)
        bad = harness.quality_payload('session-a', 99., 11, 100.1, valid=False)
        self.assertFalse(bad['corrected'])
        json.dumps(bad, allow_nan=False)

    def test_invalid_zero_assertion_requires_no_leftover_direction_or_velocity(self):
        value = dict(valid=False, speed_mps=0., vx_mps=0., vy_mps=0., wz_rps=0.,
                     relative_direction_rad=None, relative_direction_deg=None, target_distance_m=None,
                     target_body_x_m=None, target_body_y_m=None, goal_xy=None)
        self.assertTrue(harness.invalid_zero(value))
        for key, unsafe in (('vx_mps', .1), ('wz_rps', .1), ('relative_direction_deg', 0.),
                            ('goal_xy', [1., 0.]), ('valid', True)):
            self.assertFalse(harness.invalid_zero(dict(value, **{key: unsafe})))


if __name__ == '__main__':
    unittest.main()
