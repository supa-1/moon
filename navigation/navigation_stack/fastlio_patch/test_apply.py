import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('patch_installer', Path(__file__).with_name('apply.py'))
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.source, self.payload, self.proc = root/'source', root/'patch', root/'proc'
        for directory in (self.source/'src', self.source/'include', self.payload/'source', self.proc):
            directory.mkdir(parents=True)
        self.old = b'original source\n'
        self.new = b'reviewed source\n'
        (self.source/'src/mapper.cpp').write_bytes(self.old)
        (self.payload/'source/mapper.cpp').write_bytes(self.new)
        (self.payload/'source/header.hpp').write_bytes(b'new header\n')
        self.manifest = {'files': [
            {'path': 'src/mapper.cpp', 'payload':'source/mapper.cpp',
             'accepted_sha256':[installer.sha(self.old), installer.sha(b'queue patched\n')],
             'patched_sha256':installer.sha(self.new)},
            {'path':'include/header.hpp', 'payload':'source/header.hpp',
             'accepted_sha256':[None], 'patched_sha256':installer.sha(b'new header\n')}]}
        self.save_manifest()

    def tearDown(self):
        self.tmp.cleanup()

    def save_manifest(self):
        (self.payload/'manifest.json').write_text(json.dumps(self.manifest), encoding='utf8')

    def run_patch(self, apply=False):
        return installer.apply_patch(self.source, self.payload, apply, self.proc)

    def test_check_changes_nothing(self):
        before = sorted(p.relative_to(self.source).as_posix() for p in self.source.rglob('*'))
        self.assertEqual(self.run_patch()['result'], 'CHECK_OK')
        self.assertEqual(before, sorted(p.relative_to(self.source).as_posix() for p in self.source.rglob('*')))
        self.assertEqual((self.source/'src/mapper.cpp').read_bytes(), self.old)

    def test_apply_backup_and_repeat(self):
        result = self.run_patch(True)
        self.assertEqual((self.source/'src/mapper.cpp').read_bytes(), self.new)
        self.assertEqual((Path(result['backup'])/'src/mapper.cpp').read_bytes(), self.old)
        self.assertEqual(self.run_patch(True)['result'], 'ALREADY_APPLIED')

    def test_recognized_queue_variant(self):
        (self.source/'src/mapper.cpp').write_bytes(b'queue patched\n')
        self.assertEqual(self.run_patch(True)['result'], 'APPLIED_REBUILD_REQUIRED')

    def test_mixed_known_versions(self):
        (self.source/'src/mapper.cpp').write_bytes(self.new)
        self.assertEqual(self.run_patch(True)['changed'], ['include/header.hpp'])

    def test_unknown_second_file_aborts_before_any_write(self):
        (self.source/'include/header.hpp').write_bytes(b'user changes')
        with self.assertRaisesRegex(ValueError, 'Unrecognized'):
            self.run_patch(True)
        self.assertEqual((self.source/'src/mapper.cpp').read_bytes(), self.old)
        self.assertEqual(list(self.source.glob('.navi*')), [])

    def test_payload_tampering(self):
        (self.payload/'source/header.hpp').write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.run_patch(True)
        self.assertEqual((self.source/'src/mapper.cpp').read_bytes(), self.old)

    def test_running_mapper_refuses(self):
        (self.proc/'12').mkdir()
        (self.proc/'12/cmdline').write_bytes(b'/ws/install/bin/fastlio_mapping\0--ros-args\0')
        self.assertEqual(self.run_patch()['result'], 'CHECK_OK')
        with self.assertRaisesRegex(ValueError, 'Running mapper'):
            self.run_patch(True)
        self.assertEqual(list(self.source.glob('.navi*')), [])

    def test_write_failure_rolls_back(self):
        real = installer.atomic_write
        def fail_second(target, data, mode=0o644):
            if target.name == 'header.hpp':
                raise OSError('simulated disk failure')
            return real(target, data, mode)
        with patch.object(installer, 'atomic_write', side_effect=fail_second):
            with self.assertRaisesRegex(OSError, 'disk failure'):
                self.run_patch(True)
        self.assertEqual((self.source/'src/mapper.cpp').read_bytes(), self.old)
        self.assertFalse((self.source/'include/header.hpp').exists())
        self.assertEqual(len(list(self.source.glob('.navi_quality_backup_*'))), 1)

    def test_path_traversal_rejected(self):
        self.manifest['files'][0]['path'] = '../outside.cpp'
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            self.run_patch(True)
        self.assertFalse((self.source.parent/'outside.cpp').exists())

    def test_exception_after_replace_rolls_back_current_file(self):
        real = installer.atomic_write
        failed = False
        def fail_after_replace(target, data, mode=0o644):
            nonlocal failed
            result = real(target, data, mode)
            if not failed:
                failed = True
                raise KeyboardInterrupt('after replace')
            return result
        with patch.object(installer, 'atomic_write', side_effect=fail_after_replace):
            with self.assertRaises(KeyboardInterrupt):
                self.run_patch(True)
        self.assertEqual((self.source/'src/mapper.cpp').read_bytes(), self.old)
        self.assertFalse((self.source/'include/header.hpp').exists())

    def test_duplicate_target_rejected(self):
        self.manifest['files'].append(self.manifest['files'][0])
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            self.run_patch(True)


if __name__ == '__main__':
    unittest.main()
