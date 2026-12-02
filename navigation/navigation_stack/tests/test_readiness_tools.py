import importlib.util
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'navigation/tools'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

Readiness = load('wait_localization').Readiness
Observation = load('health_watch').Observation
navigation_args = load('stack_runner').navigation_args


def bash_for_tests():
    if os.name == 'nt':
        git = shutil.which('git')
        return pathlib.Path(git).parents[1]/'bin/bash.exe' if git else None
    return shutil.which('bash')


class RosEnvironmentTests(unittest.TestCase):
    def run_bash(self, args, middleware=None, *, rviz=False):
        bash = bash_for_tests()
        if not bash or not pathlib.Path(bash).is_file():
            self.skipTest('A local Bash interpreter is required')
        env = dict(os.environ)
        for name in ('RMW_IMPLEMENTATION', 'CONDA_PREFIX', 'VIRTUAL_ENV'):
            env.pop(name, None)
        if middleware is not None:
            env['RMW_IMPLEMENTATION'] = middleware
        with tempfile.TemporaryDirectory(prefix='moon ros ') as temporary:
            root = pathlib.Path(temporary)
            nav = root/'navigation_stack/navigation'
            nav.mkdir(parents=True)
            setup = root/'setup.bash'
            setup.write_text('export PATH="$PWD/bin:$PATH"\n', encoding='utf-8', newline='\n')
            shell_env = (ROOT/'navigation/env.sh').read_text(encoding='utf-8')
            shell_env = shell_env.replace('/opt/ros/humble/setup.bash', f'"{setup.as_posix()}"')
            shell_env = shell_env.replace('command -v python3', 'command -v bash')
            shell_env = shell_env.replace('/usr/bin/python3', '/usr/bin/bash')
            (nav/'env.sh').write_text(shell_env, encoding='utf-8', newline='\n')
            if rviz:
                shutil.copyfile(ROOT/'run_rviz.sh', nav.parent/'run_rviz.sh')
                (root/'bin').mkdir()
                rviz_stub = root/'bin/rviz2'
                rviz_stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$RMW_IMPLEMENTATION" "$@"\n',
                                     encoding='utf-8', newline='\n')
                rviz_stub.chmod(0o755)
                cfg = root/'fastlio_workspace_src/FAST_LIO_ROS2/rviz/fastlio.rviz'
                cfg.parent.mkdir(parents=True)
                cfg.touch()
            result = subprocess.run([str(bash), *args], cwd=root, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr or result.stdout)
            return result.stdout.splitlines()

    def test_ros_environment_defaults_to_cyclone_dds(self):
        output = self.run_bash(['-c', 'source navigation_stack/navigation/env.sh underlays && printenv RMW_IMPLEMENTATION'])
        self.assertEqual(output, ['rmw_cyclonedds_cpp'])

    def test_ros_environment_preserves_an_explicit_override(self):
        output = self.run_bash(['-c', 'source navigation_stack/navigation/env.sh underlays && printenv RMW_IMPLEMENTATION'],
                               middleware='rmw_fastrtps_cpp')
        self.assertEqual(output, ['rmw_fastrtps_cpp'])

    def test_rviz_uses_the_project_environment_and_bundled_configuration(self):
        middleware, flag, path = self.run_bash(['navigation_stack/run_rviz.sh'], rviz=True)
        self.assertEqual(middleware, 'rmw_cyclonedds_cpp')
        self.assertEqual(flag, '-d')
        self.assertTrue(path.endswith('/fastlio_workspace_src/FAST_LIO_ROS2/rviz/fastlio.rviz'))


class SensorWorkspaceTests(unittest.TestCase):
    def setUp(self):
        bash = bash_for_tests()
        if not bash or not pathlib.Path(bash).is_file():
            self.skipTest('A local Bash interpreter is required')
        self.bash = str(bash)
        temporary = tempfile.TemporaryDirectory(prefix='moon sensor ')
        self.addCleanup(temporary.cleanup)
        self.project = pathlib.Path(temporary.name)/'different checkout'
        self.home = pathlib.Path(temporary.name)/'different user'
        folder = self.project/'navigation/navigation_stack/navigation'
        folder.mkdir(parents=True)
        self.helper = folder/'sensor_workspaces.sh'
        shutil.copyfile(ROOT/'navigation'/self.helper.name, self.helper)

    def create(self, relative, project=True):
        target = (self.project if project else self.home)/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()

    def resolve(self, workspace):
        result = subprocess.run(
            [self.bash, '-c', 'source "$1" && navi_sensor_setup_path "$2" && printf "%s\\n" "$LD_LIBRARY_PATH"',
             'moon-test', self.helper.as_posix(), workspace],
            cwd=self.home, env={**os.environ, 'HOME': self.home.as_posix(), 'LD_LIBRARY_PATH': '/existing'},
            check=True, capture_output=True, text=True,
        )
        return result.stdout.splitlines()

    def test_local_install_takes_priority_and_loads_bundled_sdk(self):
        self.create('ws_livox/install/local_setup.bash', project=False)
        self.create('.generated/ws_livox/install/local_setup.bash')
        self.create('.generated/livox_sdk2/install/lib/liblivox_lidar_sdk_shared.so')
        setup, library_path = self.resolve('ws_livox')
        self.assertTrue(setup.endswith('/different checkout/.generated/ws_livox/install/local_setup.bash'))
        self.assertTrue(library_path.endswith('/different checkout/.generated/livox_sdk2/install/lib:/existing'))

    def test_existing_home_install_remains_usable(self):
        self.create('ws_livox/install/local_setup.bash', project=False)
        self.create('ws_fastlio/install/local_setup.bash', project=False)
        self.create('.generated/livox_sdk2/install/lib/liblivox_lidar_sdk_shared.so')
        setup, library_path = self.resolve('ws_fastlio')
        self.assertTrue(setup.endswith('/different user/ws_fastlio/install/local_setup.bash'))
        self.assertEqual(library_path, '/existing')

    def test_missing_install_resolves_to_project_build_location(self):
        self.home.mkdir()
        setup, library_path = self.resolve('ws_fastlio')
        self.assertTrue(setup.endswith('/different checkout/.generated/ws_fastlio/install/local_setup.bash'))
        self.assertEqual(library_path, '/existing')

    def test_partial_local_install_does_not_mix_with_home_workspace(self):
        self.create('ws_fastlio/install/local_setup.bash', project=False)
        self.create('.generated/ws_livox/install/local_setup.bash')
        setup, _ = self.resolve('ws_fastlio')
        self.assertTrue(setup.endswith('/different checkout/.generated/ws_fastlio/install/local_setup.bash'))

def frame(n, **kw):
    value = dict(schema='fastlio-quality-v1', localization_session_id='epoch-a', session_started_s=90.,
        stamp_s=100.+n*.1, source_stamp_s=100.+n*.1-.03, sequence=n,
        valid=True, corrected=True, global_frame='camera_init', body_frame='body')
    value.update(kw)
    return value

class ReadinessTests(unittest.TestCase):
    def test_three_distinct_corrected_frames_required(self):
        gate = Readiness()
        for n, expected in enumerate((False, False, True)):
            self.assertEqual(gate.ingest(frame(n), 100.+n*.1, n*.1), expected)

    def test_restart_needs_three_new_frames(self):
        gate = Readiness()
        for n in range(3): gate.ingest(frame(n), 100.+n*.1, n*.1)
        self.assertFalse(gate.ingest(frame(3, localization_session_id='epoch-b'), 100.3, .3))
        self.assertEqual(gate.count, 1)

    def test_bad_reports_do_not_warm_up(self):
        for kw in ({'valid':False}, {'corrected':False}, {'restart_required':True},
                   {'localization_session_id':None}, {'source_stamp_s':98.}, {'stamp_s':101.},
                   {'session_started_s':100.1}, {'global_frame':'other'}):
            gate = Readiness()
            self.assertFalse(gate.ingest(frame(0, **kw), 100., 1.))
            self.assertEqual(gate.count, 0)

    def test_duplicates_and_silence_reset_streak(self):
        gate = Readiness()
        gate.ingest(frame(0), 100., 1.)
        self.assertFalse(gate.ingest(frame(0), 100., 1.01))
        self.assertEqual(gate.count, 0)
        gate.ingest(frame(1), 100.1, 2.)
        self.assertEqual(gate.count, 1)

    def test_multiple_publishers_rejected(self):
        gate = Readiness()
        self.assertFalse(gate.ingest(frame(0), 100., 1., 2))
        self.assertEqual(gate.reason, 'need_exactly_one_localization_publisher')

    def test_session_start_cannot_change_without_new_id(self):
        gate = Readiness()
        gate.ingest(frame(0), 100., 1.)
        self.assertFalse(gate.ingest(frame(1, session_started_s=91.), 100.1, 1.1))
        self.assertEqual(gate.reason, 'localization_session_metadata_changed')
        self.assertEqual(gate.count, 0)

    def test_source_and_reception_have_independent_budgets(self):
        gate = Readiness(max_age=2., reception_timeout=.2)
        gate.ingest(frame(0), 100., 1.)
        gate.ingest(frame(1), 100.1, 1.3)
        self.assertEqual(gate.count, 1)
        gate = Readiness(max_age=.2, reception_timeout=2.)
        gate.ingest(frame(0), 100., 1.)
        gate.ingest(frame(1), 100.1, 1.3)
        self.assertEqual(gate.count, 2)

    def test_launcher_locks_precede_environment_and_process_start(self):
        for relative, marker in (('start_stack.sh', 'NAVI_STACK_ROOT='),
                                 ('navigation/start_lidar.sh', 'NAVI_LIDAR_ROOT='),
                                 ('navigation/start_fastlio.sh', 'NAVI_FASTLIO_ROOT=')):
            text = (ROOT/relative).read_text(encoding='utf8')
            self.assertLess(text.index('flock -n 9'), text.index(marker))
            self.assertIn('exec 9>', text)

    def test_report_keeps_blockers_and_percentiles(self):
        obs = Observation()
        for i in range(10):
            obs.add('intent', dict(reason='plan_data_stale', plan_age_s=i*.1), i*.1)
        obs.add('health', dict(reason='localization_restart', blocking_reasons=['epoch_mismatch']), 1.)
        report = obs.report(2.)
        self.assertEqual(report['streams']['intent']['reasons']['plan_data_stale'], 10)
        self.assertAlmostEqual(report['streams']['intent']['metrics']['plan_age_s']['max'], .9)
        self.assertEqual(report['streams']['health']['last']['blocking_reasons'], ['epoch_mismatch'])
        self.assertIn('/fast_lio/localization_status', report['missing_topics'])

    def test_stack_only_accepts_ros_arguments_and_known_modes(self):
        self.assertEqual(navigation_args(['mode:=course', 'debug:=false']), ['mode:=course', 'debug:=false'])
        for args in (['mode:=other'], ['--execute'], ['mode:=explore\nother']):
            with self.assertRaises(ValueError): navigation_args(args)

if __name__ == '__main__': unittest.main()
