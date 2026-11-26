import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_core.exploration.occupancy import OccupancyGridMap
from navi_intent_core.exploration.types import OccupancyMapConfig
from navi_intent_core.exploration.progress_archive import (
    ProgressArchive, capture_checkpoint, read_checkpoint, write_checkpoint)
from navi_intent_core.exploration import progress_archive as archive_module


def grid():
    value = OccupancyGridMap(OccupancyMapConfig(
        resolution_m=.1, size_x_m=2., size_y_m=2., auto_expand=False))
    value._log_odds[10, 10] = -2.
    value._observed[10, 10] = True
    value.scan_count = 7
    return value


class ProgressArchiveTests(unittest.TestCase):
    def test_presenter_and_checkpoint_share_only_current_immutable_capture(self):
        live = grid()
        raw = live.checkpoint_arrays()
        with patch.object(live, 'checkpoint_arrays', side_effect=AssertionError('duplicate copy')):
            data = capture_checkpoint(live, {}, 100., defer_serialization=True, raw_arrays=raw)
        self.assertIs(data['log_odds'], raw['log_odds'])
        self.assertIs(data['observed'], raw['observed'])
        live.scan_count += 1
        with self.assertRaisesRegex(ValueError, 'current scan'):
            capture_checkpoint(live, {}, 101., raw_arrays=raw)

    def test_checkpoint_and_pose_json_run_only_on_writer_without_probability_snapshot(self):
        owner = threading.get_ident()
        json_threads = []
        original = archive_module._json
        def record_json(value):
            json_threads.append(threading.get_ident())
            return original(value)
        live = grid()
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(live, 'snapshot', side_effect=AssertionError('full classification')):
                with patch.object(archive_module, '_json', side_effect=record_json):
                    archive = ProgressArchive(directory)
                    archive.submit_pose(dict(x=0., y=0., yaw=0., stamp_s=100.))
                    archive.submit_checkpoint(live, {'branch_ledger': [{'id': 'kept', 'status': 'pending'}]}, 100.)
                    self.assertTrue(archive.close())
            self.assertTrue(json_threads)
            self.assertNotIn(owner, json_threads)
            status = archive.status()
            self.assertGreaterEqual(status['checkpoint_capture_max_s'], status['checkpoint_capture_s'])
            self.assertGreater(status['checkpoint_write_s'], 0.)
            self.assertEqual(read_checkpoint(archive.directory/'latest.npz')['metadata']['mission']
                ['branch_ledger'][0]['id'], 'kept')

    def test_blocked_writer_keeps_only_latest_detached_checkpoint(self):
        entered, release = threading.Event(), threading.Event()
        original = archive_module.write_checkpoint
        written = []
        def delayed_write(path, data):
            if not entered.is_set():
                entered.set()
                self.assertTrue(release.wait(2.))
            original(path, data)
            written.append(read_checkpoint(path)['metadata']['scan_stamp_s'])
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(archive_module, 'write_checkpoint', side_effect=delayed_write):
                archive = ProgressArchive(directory)
                live = grid()
                archive.submit_checkpoint(live, {'stage': 1}, 100.)
                self.assertTrue(entered.wait(2.))
                archive.submit_checkpoint(live, {'stage': 2}, 101.)
                final = {'stage': 3, 'branch_ledger': [{'status': 'pending'}]}
                archive.submit_checkpoint(live, final, 102.)
                live._log_odds.fill(4.)
                final['branch_ledger'][0]['status'] = 'visited'
                release.set()
                self.assertTrue(archive.close())
            self.assertEqual(written, [100., 102.])
            restored = read_checkpoint(archive.directory/'latest.npz')
            self.assertEqual(restored['log_odds'][10, 10], -2.)
            self.assertEqual(restored['metadata']['mission']['branch_ledger'][0]['status'], 'pending')
            self.assertEqual(archive.status()['checkpoints_replaced'], 1)

    def test_temporary_open_failure_retries_without_losing_queued_poses(self):
        original_open = Path.open
        failed = threading.Event()
        recovered = threading.Event()
        def transient_open(path, *args, **kwargs):
            if path.name == 'poses.jsonl':
                if not failed.is_set():
                    failed.set()
                    raise OSError('temporary mount failure')
                recovered.set()
            return original_open(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Path, 'open', transient_open):
                archive = ProgressArchive(directory)
                self.assertTrue(failed.wait(1.))
                self.assertTrue(archive.submit_pose(dict(x=1., y=2., yaw=.4, stamp_s=100.)))
                self.assertTrue(recovered.wait(2.))
                self.assertTrue(archive.close())
            rows = (Path(directory) / 'poses.jsonl').read_text().splitlines()
            self.assertEqual(len(rows), 1)
            self.assertEqual(archive.status()['poses_written'], 1)

    def test_close_reports_undrained_queue_when_disk_never_opens(self):
        original_open = Path.open
        failed = threading.Event()
        def broken_open(path, *args, **kwargs):
            if path.name == 'poses.jsonl':
                failed.set()
                raise OSError('mount absent')
            return original_open(path, *args, **kwargs)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(Path, 'open', broken_open):
                archive = ProgressArchive(directory)
                self.assertTrue(failed.wait(1.))
                self.assertTrue(archive.submit_pose(dict(x=0., y=0., yaw=0., stamp_s=100.)))
                self.assertFalse(archive.close())
            self.assertEqual(archive.status()['poses_written'], 0)

    def test_snapshot_is_detached_from_live_mutation_and_preserves_pending_branches(self):
        live = grid()
        state = {'home_xy': [0., 0.], 'branch_ledger': [
            {'id': 1, 'state': 'pending', 'target': [2., 1.]}]}
        data = capture_checkpoint(live, state, 100.)
        live._log_odds.fill(4.)
        state['branch_ledger'][0]['state'] = 'visited'
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'latest.npz'
            write_checkpoint(path, data)
            restored = read_checkpoint(path)
        self.assertEqual(restored['log_odds'][10, 10], -2.)
        self.assertEqual(restored['metadata']['mission']['branch_ledger'][0]['state'], 'pending')
        self.assertEqual(int(restored['scan_count']), 7)
        self.assertIn('requires_relocalization', restored['metadata']['localization_restore'])

    def test_stationary_yaw_and_takeover_poses_are_recorded_and_final_flush_completes(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = ProgressArchive.new_session(directory)
            for i in range(3):
                archive.submit_pose(dict(x=0., y=0., yaw=i*.3, stamp_s=100.+i,
                                         control_active=False))
            archive.submit_checkpoint(grid(), {'control_active': False}, 102.)
            self.assertTrue(archive.close())
            rows = [json.loads(row) for row in
                    (archive.directory / 'poses.jsonl').read_text().splitlines()]
            self.assertEqual([row['yaw'] for row in rows], [0., .3, .6])
            self.assertTrue(all(not row['control_active'] for row in rows))
            self.assertEqual(archive.status()['poses_written'], 3)
            self.assertTrue((archive.directory / 'latest.npz').is_file())
            self.assertFalse(archive.submit_pose(dict(x=0., y=0., yaw=0., stamp_s=103.)))

    def test_failed_replace_keeps_previous_complete_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'latest.npz'
            write_checkpoint(path, capture_checkpoint(grid(), {'stage': 1}, 100.))
            previous = path.read_bytes()
            with patch('navi_intent_core.exploration.progress_archive.os.replace',
                       side_effect=OSError('disk unavailable')):
                with self.assertRaises(OSError):
                    write_checkpoint(path, capture_checkpoint(grid(), {'stage': 2}, 101.))
            self.assertEqual(path.read_bytes(), previous)
            self.assertFalse(path.with_name('latest.npz.writing').exists())
            self.assertEqual(read_checkpoint(path)['metadata']['mission']['stage'], 1)

    def test_background_checkpoint_error_is_reported_without_stopping_pose_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('navi_intent_core.exploration.progress_archive.write_checkpoint',
                       side_effect=OSError('simulated full disk')):
                archive = ProgressArchive(directory)
                archive.submit_pose(dict(x=1., y=2., yaw=.4, stamp_s=100.))
                archive.submit_checkpoint(grid(), {}, 100.)
                self.assertTrue(archive.close())
            state = archive.status()
            self.assertIn('simulated full disk', state['error'])
            self.assertEqual(state['poses_written'], 1)
            self.assertEqual(state['checkpoints_written'], 0)


if __name__ == '__main__':
    unittest.main()
