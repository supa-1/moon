import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('audit', Path(__file__).resolve().parents[1] / 'tools/upstream_runtime_audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def test_cpu_stat_with_spaces_and_parentheses(self):
        fields = ['S'] + ['0'] * 21
        fields[11], fields[12], fields[17], fields[19] = '120', '20', '8', '1234'
        row = audit.parse_proc_stat('412 (mapper (test)) ' + ' '.join(fields))
        self.assertEqual(row, dict(pid=412, name='mapper (test)', state='S',
                                   cpu_ticks=140, threads=8, start_ticks=1234))

    def test_cpu_delta_excludes_reused_pid_and_reports_core_percent(self):
        before = {1: dict(pid=1, name='mapper', cpu_ticks=100, start_ticks=10)}
        after = {1: dict(pid=1, name='mapper', cpu_ticks=400, start_ticks=10)}
        self.assertEqual(audit.cpu_delta(before, after, 2., 100)[0]['cpu_percent_of_one_core'], 150.)
        after[1]['start_ticks'] = 11
        self.assertEqual(audit.cpu_delta(before, after, 2., 100), [])

    def test_actual_parameter_file_is_read_without_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / 'params.yaml').write_text('time_sync_en: false\n', encoding='utf-8')
            files, _ = audit.collect_files(base, base, [{'pid': 1, 'cwd': tmp,
                'argv': ['laser_mapping', '--params-file', 'params.yaml']}])
            record = next(row for row in files if row['path'] == str((base / 'params.yaml').resolve()))
            self.assertIn('time_sync_en', record['text'])

    def test_livox_source_snippet_beyond_text_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / 'ws_livox/src/livox_ros_driver2/src/comm'
            source.mkdir(parents=True)
            (source / 'pub_handler.cpp').write_text('// filler\n' * 4000 + 'GetEthPacketTimestamp();\n', encoding='utf-8')
            rows = audit.collect_livox_sources(Path(tmp))
            self.assertIn('4001: GetEthPacketTimestamp', rows[0]['selected_snippets'])
            self.assertTrue(rows[0]['hash_complete'])

    def test_process_selection(self):
        self.assertTrue(audit.selected_process(['/usr/bin/python3', '/opt/ros/bin/ros2', 'launch', 'fast_lio', 'mapping.launch.py']))
        self.assertTrue(audit.selected_process(['/tmp/install/lib/corridor_controller']))
        self.assertFalse(audit.selected_process(['/usr/bin/python3', '/tmp/secret.py']))
        self.assertFalse(audit.selected_process(['/usr/bin/grep', 'laser_mapping.*']))

    def test_environment_does_not_reveal_unlisted_secret(self):
        raw = b'ROS_DOMAIN_ID=7\0API_KEY=secret-value\0PASSWORD=do-not-show\0CONDA_PREFIX=/conda\0'
        result = audit.filter_environment(raw)
        self.assertEqual(result, {'ROS_DOMAIN_ID': '7', 'CONDA_PREFIX': '/conda'})
        self.assertNotIn('secret-value', json.dumps(result))

    def test_inline_xml_hash_only(self):
        result = audit.filter_environment(b'CYCLONEDDS_URI=<dds>private</dds>\0')
        self.assertTrue(result['CYCLONEDDS_URI']['inline_xml'])
        self.assertNotIn('private', json.dumps(result))

    def test_relative_profile_uses_process_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            self.assertEqual(audit.profile_path('config/dds.xml', base), (base / 'config/dds.xml').resolve())
            self.assertIsNone(audit.profile_path('https://example.com/dds.xml', base))
            self.assertIsNone(audit.profile_path({'inline_xml': True}, base))
            self.assertEqual(audit.profile_path('$HOME/dds.xml', base), (base / '$HOME/dds.xml').resolve())
            self.assertEqual(audit.profile_path('~/dds.xml', base), (base / '~/dds.xml').resolve())

    def test_profile_collection_and_content_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cfg = base / 'dds.xml'
            cfg.write_text('<dds/>', encoding='utf-8')
            processes = [{'pid': 2, 'cwd': str(base), 'environment': {'FASTRTPS_DEFAULT_PROFILES_FILE': 'dds.xml'}}]
            files, refs = audit.collect_files(base, base, processes)
            self.assertEqual(refs[0]['resolved_path'], str(cfg.resolve()))
            record = next(item for item in files if item['path'] == str(cfg.resolve()))
            self.assertEqual(record['sha256'], audit.sha256(b'<dds/>'))
            self.assertTrue(record['hash_complete'])

    def test_file_read_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'large.xml'
            path.write_bytes(b'x' * (audit.HASH_LIMIT + 20))
            record = audit.file_record(path)
            self.assertEqual(len(record['text']), audit.TEXT_LIMIT)
            self.assertTrue(record['text_truncated'])
            self.assertFalse(record['hash_complete'])
            self.assertNotIn('sha256', record)

    def test_only_metadata_read_commands_allowed(self):
        for command in audit.ROS_COMMANDS:
            if 'echo' in command:
                self.fail('runtime audit must not subscribe to topic data')
                self.assertIn('--once', command)
            self.assertNotIn('pub', command)
            self.assertNotIn('set', command)
            self.assertNotIn('call', command)
        with patch.object(audit.subprocess, 'Popen') as popen:
            with self.assertRaises(ValueError):
                audit.run_read_command(('ros2', 'topic', 'pub', '/cmd_vel'))
            popen.assert_not_called()

    def test_source_evidence_only_extracts_requested_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            build = base / 'ws_fastlio/build/fast_lio'
            source = base / 'actual_source'
            build.mkdir(parents=True)
            (source / 'src').mkdir(parents=True)
            (build / 'CMakeCache.txt').write_text('CMAKE_HOME_DIRECTORY:INTERNAL=' + str(source) + '\nCMAKE_BUILD_TYPE:STRING=Release\n', encoding='utf-8')
            (source / 'src/laserMapping.cpp').write_text('top\n' * 20 + 'lidar_buffer.push_back(scan);\n' + 'end\n' * 20, encoding='utf-8')
            result = audit.source_evidence(base)
            self.assertEqual(result['cmake']['CMAKE_BUILD_TYPE'], 'Release')
            self.assertIn('lidar_buffer', result['sources'][0]['selected_snippets'])
            self.assertNotIn('1: top', result['sources'][0]['selected_snippets'].splitlines())

    def test_logs_only_capture_relevant_bounded_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / '.ros/log/2026-test'
            directory.mkdir(parents=True)
            (directory / 'launch.log').write_text('irrelevant detail\n' +
                'lidar loop back, clear buffer\n', encoding='utf-8')
            (directory / 'other.log').write_text('time jump unrelated\n', encoding='utf-8')
            result = audit.recent_timestamp_log_evidence(Path(tmp))
            self.assertEqual(len(result['files_checked']), 1)
            self.assertEqual(len(result['matches']), 1)
            self.assertEqual(result['matches'][0]['line'], 'lidar loop back, clear buffer')

    def test_skip_ros_writes_only_requested_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'audit.json'
            with patch.object(audit, 'sample_process_cpu', return_value={}), patch.object(audit, 'collect_livox_sources', return_value=[]), patch.object(audit, 'collect_processes', return_value=[]), patch.object(audit, 'collect_files', return_value=([], [])), patch.object(audit, 'run_read_command') as runner:
                self.assertEqual(audit.main(['--skip-ros', '--output', str(output)]), 0)
                runner.assert_not_called()
            report = json.loads(output.read_text(encoding='utf-8'))
            self.assertTrue(report['ros_skipped'])
            self.assertEqual(list(Path(tmp).iterdir()), [output])


if __name__ == '__main__':
    unittest.main()
