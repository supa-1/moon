import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('queue_patch', Path(__file__).resolve().parents[1] /
                                             'tools/patch_fastlio_queue_pair.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class QueuePatchTests(unittest.TestCase):
    def fixture(self):
        # Two independent callbacks plus unrelated IMU clearing, as in the audit.
        return ('void standard() {\n' + module.BEFORE + '}\nvoid livox() {\n' +
                module.BEFORE + '}\nvoid imu() { imu_buffer.clear(); }\n').encode()

    def test_unknown_source_is_never_changed_or_backed_up(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'laserMapping.cpp'
            source.write_bytes(self.fixture())
            with self.assertRaises(ValueError):
                module.patch_file(source, True)
            self.assertEqual(source.read_bytes(), self.fixture())
            self.assertEqual(list(Path(temp).iterdir()), [source])

    def test_check_apply_and_idempotence_preserve_other_code(self):
        original = self.fixture()
        with tempfile.TemporaryDirectory() as temp, patch.object(module, 'EXPECTED_SHA256', module.digest(original)), \
                patch.object(module, 'running_mappers', return_value=[]):
            source = Path(temp) / 'laserMapping.cpp'
            source.write_bytes(original)
            self.assertEqual(module.patch_file(source)[0], 'CHECK_OK_TWO_BLOCKS')
            self.assertEqual(source.read_bytes(), original)
            state, _, backup = module.patch_file(source, True)
            self.assertEqual(state, 'APPLIED_REBUILD_REQUIRED')
            self.assertEqual(backup.read_bytes(), original)
            changed = source.read_bytes()
            self.assertEqual(changed.decode().count(module.AFTER), 2)
            self.assertIn(b'void imu() { imu_buffer.clear(); }', changed)
            self.assertEqual(module.patch_file(source, True)[0], 'ALREADY_APPLIED')
            self.assertEqual(source.read_bytes(), changed)

    def test_running_mapper_blocks_mutation(self):
        original = self.fixture()
        with tempfile.TemporaryDirectory() as temp, patch.object(module, 'EXPECTED_SHA256', module.digest(original)), \
                patch.object(module, 'running_mappers', return_value=[1234]):
            source = Path(temp) / 'laserMapping.cpp'
            source.write_bytes(original)
            with self.assertRaisesRegex(ValueError, '1234'):
                module.patch_file(source, True)
            self.assertEqual(list(Path(temp).iterdir()), [source])

    def test_modified_backup_is_preserved(self):
        original = self.fixture()
        with tempfile.TemporaryDirectory() as temp, patch.object(module, 'EXPECTED_SHA256', module.digest(original)), \
                patch.object(module, 'running_mappers', return_value=[]):
            source = Path(temp) / 'laserMapping.cpp'
            source.write_bytes(original)
            backup = source.with_name(source.name + '.before_navi_queue_pair_' + module.EXPECTED_SHA256[:12])
            backup.write_bytes(b'other version')
            with self.assertRaisesRegex(ValueError, 'backup'):
                module.patch_file(source, True)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(backup.read_bytes(), b'other version')


if __name__ == '__main__':
    unittest.main()
