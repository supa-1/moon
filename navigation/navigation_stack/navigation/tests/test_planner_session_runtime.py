"""Actual planner callbacks with deterministic transport and owner scheduling."""
import ast
import asyncio
import copy
import json
import threading
import time
from types import SimpleNamespace as NS
import unittest
import uuid

from test_planner_publication_cost import PlannerPublicationTests as _Publication, SOURCE
from test_output_callbacks import quality_json
from navi_intent_ros.lio_quality import LioQualityConfig, LioQualityGate

setup_publication = _Publication.setUp
del _Publication


class PlannerSessionTests(unittest.TestCase):
    def setUp(self):
        setup_publication(self)
        self.node._lio_quality_required = True
        self.node._quality_gate = LioQualityGate(LioQualityConfig())
        self.node._quality_ready = False
        self.node._control_active = False
        self.node._motion_execute = False
        self.node._motion_received_monotonic = None
        self.node._retired_mission = None
        self.node._reset_in_progress = False
        self.resets, self.tf_floors, self.updates = [], [], []
        self.node._tf_buffer = NS(reset=self.tf_floors.append)
        self.node._clear_upper_open_cache = lambda: None
        self.node._explorer.update = lambda **kw: self.updates.append(kw) or self.decision
        self.node._reset_core = lambda: self.resets.append('new core') or setattr(
            self.node, '_explorer', copy.copy(self.node._explorer))
        names = ('_quality_callback', '_reset_blocked', '_reset_session_callback',
                 '_reset_session_on_worker', '_before_session_reset', '_after_session_reset',
                 '_motion_status_callback', '_control_active_callback')
        owner = next(node for node in ast.parse(SOURCE.read_text()).body if isinstance(node, ast.ClassDef))
        methods = [node for node in owner.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                   and node.name in names]
        scope = dict(time=time, uuid=uuid, Future=asyncio.Future, json=json)
        module = ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[]))
        exec(compile(module, str(SOURCE), 'exec'), scope)
        for method in methods:
            setattr(type(self.node), method.name, scope[method.name])

    def quality(self, sequence, stamp=100., **fields):
        self.now = stamp + .01
        self.node._quality_callback(NS(data=quality_json(stamp, sequence, **fields)))

    def good(self):
        for sequence in range(1, 4):
            self.quality(sequence, 99.7 + sequence*.1)

    def scan(self, stamp=100.):
        self.scan_message(stamp)
        self.node._worker.run_one()

    def scan_message(self, stamp):
        self.scan.header.stamp.sec = int(stamp)
        self.scan.header.stamp.nanosec = round((stamp-int(stamp))*1e9)
        self.node._scan_callback(self.scan)

    def test_initial_barrier_requires_distinct_good_frames_then_acknowledges_session(self):
        self.quality(1)
        self.scan_message(100.)
        self.node._worker.run_one()
        self.assertEqual(self.updates, [])
        self.quality(2, 100.1)
        self.quality(3, 100.2)
        self.scan_message(100.2)
        self.node._worker.run_one()
        status = json.loads(self.messages[-1].data)
        self.assertEqual(len(self.updates), 1)
        self.assertTrue(status['session_acknowledged'])
        self.assertEqual(status['localization_session_id'], 'lio-test')
        self.assertEqual(self.resets, [])

    def test_temporary_invalid_quality_recovers_same_mission_without_reset(self):
        self.good()
        self.scan_message(100.)
        self.node._worker.run_one()
        old_core, navigation = self.node._explorer, self.node._navigation_session_id
        self.quality(4, 100.1, valid=False, corrected=False, reason='no_matches')
        self.scan_message(100.1)
        self.node._worker.run_one()
        self.assertEqual(len(self.updates), 1)
        self.assertTrue(json.loads(self.messages[-1].data)['should_stop'])
        for sequence in range(5, 8):
            self.quality(sequence, 100.1+(sequence-4)*.1)
        self.scan_message(100.4)
        self.node._worker.run_one()
        self.assertEqual(len(self.updates), 2)
        self.assertIs(self.node._explorer, old_core)
        self.assertEqual(self.node._navigation_session_id, navigation)
        self.assertEqual(self.resets, [])

    def test_new_epoch_invalidates_inflight_work_and_preserves_old_mission_until_reset(self):
        self.good()
        old_core = self.node._explorer
        def change_epoch(**kwargs):
            callback = threading.Thread(target=lambda: self.quality(1, 100.1,
                localization_session_id='lio-new', session_started_s=100.05))
            callback.start()
            callback.join(2.)
            self.assertFalse(callback.is_alive())
            return self.decision
        self.node._explorer.update = change_epoch
        self.scan_message(100.)
        self.node._worker.run_one()
        self.assertFalse(any(json.loads(msg.data)['state'] == 'track' for msg in self.messages))
        self.assertEqual(self.node._quality_gate.pending_session, ('lio-new', 100.05))
        self.assertIs(self.node._explorer, old_core)
        self.assertEqual(self.resets, [])
        self.assertEqual(self.tf_floors[-1], 100.05)

    def test_explicit_reset_is_owner_serialized_archives_then_starts_new_recovery(self):
        self.good()
        self.scan_message(100.)
        self.node._worker.run_one()
        old_core, old_navigation = self.node._explorer, self.node._navigation_session_id
        self.quality(1, 100.1, localization_session_id='lio-new', session_started_s=100.05)
        events = []
        self.node._before_session_reset = lambda: events.append('archive old')
        self.node._after_session_reset = lambda: events.append('archive new')
        async def reset():
            task = asyncio.create_task(self.node._reset_session_callback(NS(), NS()))
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.assertIs(self.node._explorer, old_core)
            self.node._worker.run_one()
            return await task
        response = asyncio.run(reset())
        self.assertTrue(response.success, response.message)
        self.assertEqual(events, ['archive old', 'archive new'])
        self.assertIs(self.node._retired_mission, old_core)
        self.assertIsNot(self.node._explorer, old_core)
        self.assertNotEqual(self.node._navigation_session_id, old_navigation)
        self.assertIsNone(self.node._quality_gate.pending_session)
        self.assertFalse(self.node._quality_ready)
        self.assertEqual(self.node._session_scan_not_before_s, self.now)
        for seq in range(2, 5):
            self.quality(seq, 100.1+seq*.1, localization_session_id='lio-new', session_started_s=100.05)
        self.scan_message(100.1)  # New localization frame, but before explicit reset.
        self.node._worker.run_one()
        self.assertEqual(json.loads(self.messages[-1].data)['state'], 'scan_rejected')

    def test_reset_refuses_active_control_or_live_executor_without_core_change(self):
        self.good()
        self.quality(1, 100.1, localization_session_id='lio-new', session_started_s=100.05)
        self.node._control_active = True
        response = asyncio.run(self.node._reset_session_callback(NS(), NS()))
        self.assertFalse(response.success)
        self.node._control_active = False
        self.node._motion_status_callback(NS(data='{"execute": true}'))
        response = asyncio.run(self.node._reset_session_callback(NS(), NS()))
        self.assertFalse(response.success)
        self.assertEqual(self.resets, [])

    def test_core_work_does_not_hold_heartbeat_state_lock(self):
        self.good()
        self.scan_message(100.)
        self.node._worker.run_one()
        entered, release = threading.Event(), threading.Event()
        def busy(**kwargs):
            entered.set()
            release.wait(2.)
            return self.decision
        self.node._explorer.update = busy
        self.scan_message(100.)
        thread = threading.Thread(target=self.node._worker.run_one)
        thread.start()
        self.assertTrue(entered.wait(2.))
        before = len(self.messages)
        self.node._publish_last_status()
        self.assertEqual(len(self.messages), before+1)
        self.assertTrue(thread.is_alive())
        release.set()
        thread.join(2.)
        self.assertFalse(thread.is_alive())

    def test_repeated_control_heartbeats_do_not_fill_priority_worker_slot(self):
        for _ in range(100):
            self.node._control_active_callback(NS(data=False))
        self.assertEqual(self.node._worker.status()['pending_controls'], 0)
        for _ in range(100):
            self.node._control_active_callback(NS(data=True))
        self.assertEqual(self.node._worker.status()['pending_controls'], 1)
        self.node._worker.run_one()
        self.assertEqual(self.node._worker.status()['completed_controls'], 1)


if __name__ == '__main__':
    unittest.main()
