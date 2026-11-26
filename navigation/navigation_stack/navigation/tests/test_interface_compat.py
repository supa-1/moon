"""Original wire contract, exercised through actual publisher/reader callbacks.

The fixture was extracted from the user's 2026-10-04 archive, not generated
from the new implementation. ROS transport and TF use the existing doubles.
"""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from test_output_callbacks import CallbackTests as _Callbacks, planner_session_fields

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = json.loads((ROOT / 'tests/fixtures/original_interface_20261004.json').read_text(encoding='utf-8'))
# Avoid unittest discovering the imported base test class twice.
callback_setup = _Callbacks.setUp
del _Callbacks


def canonical_contract_ast(dump):
    """Compare stored ASTs across Python 3.10/3.12 without changing the contract.

    Python 3.12 adds an empty type_params field to definition nodes. Parse the
    dump as data-shaped syntax, never eval it, and omit only that empty field.
    Constants, real call keywords and nonempty generic parameters remain exact.
    The original independently captured fixture is not regenerated.
    """
    tree = ast.parse(dump, mode='eval')
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ('FunctionDef', 'AsyncFunctionDef', 'ClassDef')):
            node.keywords = [keyword for keyword in node.keywords
                if not (keyword.arg == 'type_params'
                        and isinstance(keyword.value, ast.List)
                        and not keyword.value.elts)]
    return ast.dump(tree, include_attributes=False)


class AstContractNormalizationTests(unittest.TestCase):
    def test_missing_and_empty_definition_type_params_are_equivalent(self):
        # These strings deliberately model both interpreter schemas, whichever
        # Python is running the test. Nested definitions must normalize too.
        for kind in ('FunctionDef', 'AsyncFunctionDef', 'ClassDef'):
            with self.subTest(kind=kind):
                old = kind + "(name='sample', body=[Pass()], decorator_list=[])"
                new = old[:-1] + ', type_params=[])'
                self.assertEqual(canonical_contract_ast(old), canonical_contract_ast(new))
                self.assertEqual(canonical_contract_ast('Module(body=[' + old + '])'),
                                 canonical_contract_ast('Module(body=[' + new + '])'))

    def test_nonempty_generic_parameters_still_differ(self):
        old = "FunctionDef(name='sample', type_params=[])"
        generic = "FunctionDef(name='sample', type_params=[TypeVar(name='T')])"
        self.assertNotEqual(canonical_contract_ast(old), canonical_contract_ast(generic))

    def test_literal_text_is_not_stripped(self):
        left = ast.dump(ast.parse("def f():\n    return ', type_params=[]'\n"))
        right = ast.dump(ast.parse("def f():\n    return ''\n"))
        self.assertNotEqual(canonical_contract_ast(left), canonical_contract_ast(right))

    def test_actual_call_keyword_is_not_stripped(self):
        left = ast.dump(ast.parse('FunctionDef(type_params=[])'))
        right = ast.dump(ast.parse('FunctionDef()'))
        self.assertNotEqual(canonical_contract_ast(left), canonical_contract_ast(right))

    def test_topic_qos_service_and_callback_changes_still_differ(self):
        source = CONTRACT['unchanged_output_methods']['__init__']
        edits = (
            ("Constant(value='/navi/planner/status')", "Constant(value='/different/topic')"),
            ("attr='BEST_EFFORT'", "attr='RELIABLE'"),
            ("keyword(arg='depth', value=Constant(value=1))",
             "keyword(arg='depth', value=Constant(value=2))"),
            ("Constant(value='~/set_paused')", "Constant(value='~/different_service')"),
            ("attr='on_status'", "attr='different_callback'"),
        )
        for old, new in edits:
            with self.subTest(change=old):
                self.assertIn(old, source)
                changed = source.replace(old, new, 1)
                self.assertNotEqual(canonical_contract_ast(source), canonical_contract_ast(changed))


class InterfaceCompatibilityTests(unittest.TestCase):
    setUp = callback_setup

    def publish_case(self, case):
        self.setUp()
        plan = dict(state='track', should_stop=False, reason='frontier_waypoint',
                    scan_stamp_s=100., global_frame='odom', base_frame='base_link',
                    waypoint_xy=[1., 1.], mission_phase='exploring', **planner_session_fields())
        if case in ('turn', 'aligned'):
            plan.update(mission_phase='turnaround', motion_mode='turn_in_place',
                        target_yaw_rad=math.pi if case == 'turn' else 0.,
                        target_yaw_tolerance_rad=math.radians(3), turn_direction=1)
        if case in ('backtracking_to_junction', 'exploring_branch', 'returning'):
            plan['mission_phase'] = case
        if case == 'stale':
            plan['scan_stamp_s'] = 90.
        if case == 'blocked':
            plan.update(state='bootstrap', should_stop=True, mission_phase='return_blocked')
        if case != 'no_plan':
            self.node.on_status(NS(data=json.dumps(plan)))
        if case == 'paused':
            self.node.on_pause(NS(data=True), NS(success=False, message=''))
        else:
            self.node.publish_intent()
        return json.loads(self.messages[-1].data)

    def test_original_envelope_types_and_twist_for_all_mission_outputs(self):
        nullable = ('source_stamp_s', 'pose_stamp_s', 'plan_age_s', 'pose_age_s',
                    'decision_receipt_age_s', 'relative_direction_rad',
                    'relative_direction_deg', 'target_distance_m',
                    'target_body_x_m', 'target_body_y_m')
        cases = ('track', 'turn', 'aligned', 'backtracking_to_junction',
                 'exploring_branch', 'returning', 'stale', 'blocked', 'paused', 'no_plan')
        for case in cases:
            with self.subTest(case=case):
                out = self.publish_case(case)
                self.assertEqual(list(out), CONTRACT['public_fields'])
                self.assertEqual(out['schema'], 'navi-intent-v1')
                self.assertEqual(out['frame_id'], 'base_link')
                self.assertEqual(out['global_frame'], 'odom')
                self.assertIs(out['actuation_enabled'], False)
                self.assertIs(type(out['sequence']), int)
                for field in ('valid', 'paused'):
                    self.assertIs(type(out[field]), bool)
                for field in ('reason', 'planner_state', 'planner_reason'):
                    self.assertIsInstance(out[field], str)
                for field in nullable + ('stamp_s', 'speed_mps', 'vx_mps', 'vy_mps', 'wz_rps'):
                    if field in nullable and out[field] is None:
                        continue
                    self.assertIn(type(out[field]), (int, float))
                    self.assertTrue(math.isfinite(out[field]))
                if out['goal_xy'] is not None:
                    self.assertIsInstance(out['goal_xy'], list)
                    self.assertEqual(len(out['goal_xy']), 2)
                    self.assertTrue(all(type(v) in (int, float) and math.isfinite(v) for v in out['goal_xy']))
                velocity = self.twists[-1]
                self.assertAlmostEqual(out['stamp_s'], velocity.header.stamp.sec + velocity.header.stamp.nanosec * 1e-9)
                self.assertEqual(out['frame_id'], velocity.header.frame_id)
                self.assertEqual((out['vx_mps'], out['vy_mps'], out['wz_rps']),
                                 (velocity.twist.linear.x, velocity.twist.linear.y, velocity.twist.angular.z))
                self.assertAlmostEqual(out['speed_mps'], math.hypot(out['vx_mps'], out['vy_mps']))
                if case in ('stale', 'blocked', 'paused', 'no_plan'):
                    self.assertFalse(out['valid'])
                    self.assertEqual((out['speed_mps'], out['vx_mps'], out['vy_mps'], out['wz_rps']), (0., 0., 0., 0.))
                else:
                    self.assertTrue(out['valid'])

    def test_turn_keeps_bearing_meaning_and_encodes_rotation_with_original_velocities(self):
        out = self.publish_case('turn')
        self.assertEqual(out['goal_xy'], [1., 1.])
        self.assertAlmostEqual(out['relative_direction_deg'], 45.)
        self.assertAlmostEqual(out['relative_direction_rad'], math.pi / 4)
        self.assertEqual((out['vx_mps'], out['vy_mps']), (0., 0.))
        self.assertGreater(out['wz_rps'], 0.)
        self.assertLessEqual(out['wz_rps'], .1)
        aligned = self.publish_case('aligned')
        self.assertTrue(aligned['valid'])
        self.assertEqual((aligned['vx_mps'], aligned['vy_mps'], aligned['wz_rps']), (0., 0., 0.))

    def test_unchanged_original_python_reader_accepts_published_messages(self):
        tree = ast.parse((ROOT / 'examples/read_intent.py').read_text(encoding='utf-8'))
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'finite_number')
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'IntentReader')
        callback = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == 'on_intent')
        scope = dict(json=json, math=math)
        exec(compile(ast.Module(body=[helper, callback], type_ignores=[]), '<original reader>', 'exec'), scope)
        info, warnings = [], []
        reader = NS(get_logger=lambda: NS(info=info.append, warning=warnings.append))
        for case in ('track', 'turn', 'aligned', 'returning', 'backtracking_to_junction', 'exploring_branch', 'paused', 'stale'):
            out = self.publish_case(case)
            scope['on_intent'](reader, self.messages[-1])
            self.assertEqual(warnings, [])
            self.assertIn('valid=' + str(out['valid']).lower(), info[-1])
        self.assertEqual(len(info), 8)

    def test_original_contract_files_retained_except_reviewed_startup_additions(self):
        for name, digest in CONTRACT['unchanged_files'].items():
            with self.subTest(file=name):
                data = (ROOT / name).read_bytes()
                if name == 'start_fastlio.sh':
                    lock = (b'exec 9>"${XDG_RUNTIME_DIR:-/tmp}/navi_fastlio_${UID}.lock"\n'
                            b'flock -n 9 || { echo \'A managed FAST-LIO mapper is already starting or running.\' >&2; exit 2; }\n')
                    self.assertEqual(data.count(lock), 1)
                    data = data.replace(lock, b'')
                    # The release guard validates the selected absolute YAML
                    # before launch and prints its content identity. Normalize
                    # only this reviewed addition; retain the frozen launch
                    # selection and ros2 invocation contract around it.
                    absolute_path = b'NAVI_FASTLIO_SELECTED="$(readlink -f "$NAVI_FASTLIO_SELECTED")"\n'
                    self.assertEqual(data.count(absolute_path), 1)
                    validator = (
                        b'NAVI_FASTLIO_VALIDATOR="$NAVI_FASTLIO_ROOT/tools/validate_fastlio_config.py"\n'
                        b'if [[ ! -f "$NAVI_FASTLIO_VALIDATOR" ]]; then\n'
                        b'  echo "Missing FAST-LIO configuration validator: $NAVI_FASTLIO_VALIDATOR" >&2\n'
                        b'  exit 2\n'
                        b'fi\n'
                        b'/usr/bin/python3 "$NAVI_FASTLIO_VALIDATOR" "$NAVI_FASTLIO_SELECTED"\n')
                    identity_assignment = (
                        b'NAVI_FASTLIO_CONFIG_SHA256="$(sha256sum "$NAVI_FASTLIO_SELECTED" | awk \'{print $1}\')"\n')
                    identity_output = (
                        b'echo "FAST-LIO configuration SHA256: $NAVI_FASTLIO_CONFIG_SHA256"\n')
                    self.assertEqual(data.count(validator), 1)
                    self.assertEqual(data.count(identity_assignment), 1)
                    self.assertEqual(data.count(identity_output), 1)
                    data = data.replace(validator, b'')
                    data = data.replace(identity_assignment, b'')
                    data = data.replace(identity_output, b'')
                if name == 'start_lidar.sh':
                    # The 10/30 clean-environment and duplicate-driver checks
                    # replace this launcher; its actual target stays identical.
                    self.assertIn(b'source "$NAVI_LIDAR_ROOT/env.sh" underlays', data)
                    self.assertIn(b'exec ros2 launch livox_ros_driver2 msg_MID360_launch.py', data)
                    self.assertIn(b'pgrep -af', data)
                    self.assertNotIn(b'pkill', data)
                    continue
                if name == 'src/navi_intent_ros/setup.py':
                    # Opt-in course executables are additive; all original
                    # package metadata and entry points remain byte-identical.
                    for extra in (
                        b"        'course_exploration_node = navi_intent_ros.course_exploration_node:main',\n",
                        b"        'guarded_intent_node = navi_intent_ros.guarded_intent_node:main',\n",
                        b"        'continuous_exploration_node = navi_intent_ros.continuous_exploration_node:main',\n",
                        b"        'debug_recorder_node = navi_intent_ros.debug_recorder_node:main',\n",
                    ):
                        self.assertIn(extra, data)
                        data = data.replace(extra, b'')
                    added = b"glob('config/*.yaml') + glob('config/*.json')"
                    self.assertIn(added, data)
                    data = data.replace(added, b"glob('config/*.yaml')")
                if name == 'src/navi_intent_ros/package.xml':
                    # Arrival-region launch reads the existing YAML profile.
                    # Only its explicit parser dependency is added; all old
                    # metadata and dependencies retain their frozen contract.
                    added = b'  <exec_depend>python3-yaml</exec_depend>\n'
                    self.assertEqual(data.count(added), 1)
                    data = data.replace(added, b'')
                if name == 'src/navi_intent_ros/launch/navigation.launch.py':
                    # The measured 2026-11-08 tilted MID-360 mount replaces
                    # only the old hard-coded horizontal mount.  Normalize
                    # that reviewed change before checking the frozen file.
                    added = b'from navi_intent_ros.mount_transform import launch_default\n'
                    self.assertEqual(data.count(added), 1)
                    data = data.replace(added, b'')
                    declarations = (
                        b"        DeclareLaunchArgument('mount_x', default_value=launch_default(0)),\n"
                        b"        DeclareLaunchArgument('mount_y', default_value=launch_default(1)),\n"
                        b"        DeclareLaunchArgument('mount_z', default_value=launch_default(2)),\n"
                        b"        DeclareLaunchArgument('mount_roll', default_value=launch_default(3)),\n"
                        b"        DeclareLaunchArgument('mount_pitch', default_value=launch_default(4)),\n"
                        b"        DeclareLaunchArgument('mount_yaw', default_value=launch_default(5)),\n")
                    self.assertEqual(data.count(declarations), 1)
                    data = data.replace(declarations, b'')
                    new_mount = (
                        b'            # Inverse of the measured base_link -> MID-360 IMU pose.\n'
                        b"            arguments=['--x', LaunchConfiguration('mount_x'),\n"
                        b"                       '--y', LaunchConfiguration('mount_y'),\n"
                        b"                       '--z', LaunchConfiguration('mount_z'),\n"
                        b"                       '--roll', LaunchConfiguration('mount_roll'),\n"
                        b"                       '--pitch', LaunchConfiguration('mount_pitch'),\n"
                        b"                       '--yaw', LaunchConfiguration('mount_yaw'),\n")
                    old_mount = (
                        b'            # Inverse of body pose (+0.18, 0, +0.11), horizontal in base_link.\n'
                        b"            arguments=['--x', '-0.18', '--y', '0', '--z', '-0.11',\n"
                        b"                       '--roll', '0', '--pitch', '0', '--yaw', '0',\n")
                    self.assertEqual(data.count(new_mount), 1)
                    data = data.replace(new_mount, old_mount)
                self.assertEqual(hashlib.sha256(data).hexdigest(), digest)

    def test_topic_service_qos_and_pause_registration_match_original(self):
        tree = ast.parse((ROOT / 'src/navi_intent_ros/navi_intent_ros/intent_node.py').read_text(encoding='utf-8'))
        owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'IntentNode')
        # The independent scan/quality gates are additive subscriptions/config;
        # retain the original contract comparison for every original topic,
        # service, timer, QoS and callback registration after removing only it.
        init = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
        init.body = [statement for statement in init.body
                     if not (isinstance(statement, ast.Assign)
                             and any(isinstance(target, ast.Attribute)
                                     and target.attr in ('scan_gate', 'scan_subscription',
                                                         'lio_quality_gate', 'lio_quality_subscription',
                                                         'health_publisher', '_acknowledged_session',
                                                         'runtime_subscription', '_runtime_status',
                                                         '_runtime_received_at')
                                     for target in statement.targets))]
        for statement in init.body:
            if (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Name)
                    and statement.value.func.id == 'EpochTransformBuffer'):
                # The wrapper retains the same tf2 cache/lookup registration,
                # adding explicit epoch clearing and old-dynamic rejection.
                statement.value = statement.value.args[0]
            if (isinstance(statement, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == 'defaults'
                            for target in statement.targets)):
                statement.value.keywords = [keyword for keyword in statement.value.keywords
                                            if not keyword.arg.startswith(('scan_guard_', 'lio_quality_'))
                                            and keyword.arg not in ('health_topic', 'planner_runtime_topic')]
        for node in ast.walk(next(n for n in owner.body if isinstance(n, ast.FunctionDef)
                                  and n.name == 'on_status')):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'reject':
                self.assertEqual(ast.unparse(node.args[1]), 'time.monotonic()')
                node.args = node.args[:1]  # Additive invalid-message receipt diagnostic.
        methods = {n.name: ast.dump(n, include_attributes=False) for n in owner.body if isinstance(n, ast.FunctionDef)}
        for name, original_ast in CONTRACT['unchanged_output_methods'].items():
            self.assertEqual(canonical_contract_ast(methods[name]),
                             canonical_contract_ast(original_ast), name)

    def test_original_startup_uses_latest_profile_with_general_profile_preserved(self):
        config = ROOT / 'src/navi_intent_ros/config'
        def settings(path):
            return [line.split('#', 1)[0].rstrip() for line in path.read_text(encoding='utf-8').splitlines()
                    if line.split('#', 1)[0].strip()]
        self.assertEqual(settings(config / 'navigation.yaml'), settings(config / 'cave_explore.yaml'))
        general = (config / 'navigation_general.yaml').read_text(encoding='utf-8')
        self.assertIn('entry_distance_m: 0.0', general)
        self.assertNotIn('return_home_enabled: true', general)


if __name__ == '__main__':
    unittest.main()
