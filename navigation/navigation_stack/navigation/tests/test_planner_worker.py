"""Bounded scheduling under overload, controls, epoch change, and shutdown."""
from pathlib import Path
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/navi_intent_ros'))
from navi_intent_ros.planner_worker import LatestPlannerWorker


class WorkerTests(unittest.TestCase):
    def test_overload_keeps_one_latest_pending_without_canceling_running(self):
        completed = []
        worker = None
        def process(work):
            if work.payload == 0:
                for scan in range(1, 1001):
                    worker.submit_scan(scan)
                self.assertTrue(worker.current(work.generation))
                self.assertEqual(worker.status()['pending_scans'], 1)
            completed.append(work.payload)
        worker = LatestPlannerWorker(process, start=False)
        worker.submit_scan(0)
        self.assertTrue(worker.run_one())
        self.assertTrue(worker.run_one())
        self.assertFalse(worker.run_one())
        self.assertEqual(completed, [0, 1000])
        self.assertEqual(worker.status()['replaced_scans'], 999)

    def test_epoch_invalidation_drops_pending_and_running_commit(self):
        committed = []
        worker = None
        def process(work):
            worker.submit_scan('old pending')
            worker.invalidate()
            if worker.current(work.generation):
                committed.append(work.payload)
        worker = LatestPlannerWorker(process, start=False)
        worker.submit_scan('old running')
        worker.run_one()
        self.assertFalse(worker.run_one())
        self.assertEqual(committed, [])
        self.assertEqual(worker.status()['discarded_pending'], 1)

    def test_control_state_is_bounded_and_applied_before_latest_scan(self):
        events = []
        worker = LatestPlannerWorker(lambda work: events.append((work.kind, work.payload)), start=False)
        worker.submit_scan(5)
        for count in range(1000):
            worker.submit_control('control_active', count % 2 == 0)
            worker.submit_control('return_home', True)
        worker.submit_control('reset_session', 'new frame')
        self.assertFalse(worker.submit_control('reset_session', 'duplicate'))
        self.assertEqual(worker.status()['pending_controls'], 3)
        while worker.run_one():
            pass
        self.assertEqual(events, [('control_active', False), ('reset_session', 'new frame'),
                                  ('return_home', True), ('scan', 5)])

    def test_only_one_owner_even_when_scheduler_is_called_recursively(self):
        worker = None
        def process(work):
            with self.assertRaisesRegex(RuntimeError, 'owner'):
                worker.run_one()
        worker = LatestPlannerWorker(process, start=False)
        worker.submit_scan(1)
        worker.run_one()

    def test_failure_releases_owner_and_continues_latest_work(self):
        errors, events = [], []
        def process(work):
            events.append(work.payload)
            if work.payload == 1:
                raise ValueError('bad scan')
        worker = LatestPlannerWorker(process, start=False, on_error=errors.append)
        worker.submit_scan(1)
        worker.run_one()
        worker.submit_scan(2)
        worker.run_one()
        self.assertEqual(events, [1, 2])
        self.assertEqual(len(errors), 1)
        self.assertEqual(worker.status()['failures'], 1)

    def test_shutdown_waits_for_owner_and_discards_backlog(self):
        entered, release = threading.Event(), threading.Event()
        committed = []
        worker = None
        def process(work):
            entered.set()
            self.assertTrue(release.wait(2.))
            if worker.current(work.generation):
                committed.append(work.payload)
        worker = LatestPlannerWorker(process)
        worker.submit_scan(1)
        self.assertTrue(entered.wait(2.))
        worker.submit_scan(2)
        self.assertFalse(worker.close(timeout=0.))
        self.assertFalse(worker.submit_scan(3))
        release.set()
        self.assertTrue(worker.close(timeout=2.))
        self.assertEqual(committed, [])
        self.assertEqual(worker.status()['pending_scans'], 0)

    def test_queue_and_full_handler_duration_use_injected_clock(self):
        clock = [1.]
        worker = LatestPlannerWorker(lambda item: clock.__setitem__(0, clock[0]+3.),
                                     clock=lambda: clock[0], start=False)
        worker.submit_scan(1)
        clock[0] += 2.
        worker.run_one()
        self.assertEqual(worker.status()['last_queue_wait_s'], 2.)
        self.assertEqual(worker.status()['last_worker_total_s'], 3.)

    def test_control_work_does_not_overwrite_last_scan_queue_or_duration(self):
        clock = [1.]
        def process(item):
            clock[0] += .4 if item.kind == 'scan' else .001
        worker = LatestPlannerWorker(process, clock=lambda: clock[0], start=False)
        worker.submit_scan(1)
        clock[0] += .08
        worker.run_one()
        worker.submit_control('control_active', True)
        worker.run_one()
        status = worker.status()
        self.assertEqual(status['last_work_kind'], 'control_active')
        self.assertAlmostEqual(status['last_scan_queue_wait_s'], .08)
        self.assertAlmostEqual(status['last_scan_total_s'], .4)
        self.assertAlmostEqual(status['last_worker_total_s'], .001)
        self.assertEqual(status['completed_controls'], 1)


if __name__ == '__main__':
    unittest.main()
