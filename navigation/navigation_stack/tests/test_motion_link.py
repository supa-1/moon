"""Offline tests. No ROS, real socket, SDK import or robot movement."""
import contextlib
import io
import json
import math
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_logic import IntentGate
import motion_only as runtime


def configuration():
    return SimpleNamespace(INTENT_RECEIPT_TIMEOUT_S=.35, INTENT_STAMP_TIMEOUT_S=.75,
        NAV_MAX_VX_MPS=.05, NAV_MAX_REVERSE_VX_MPS=.1, NAV_MAX_WZ_RPS=.1,
        COMMAND_RATE_HZ=50, REQUIRED_VALID_FRAMES=3, BPX_MIN_VX_COMMAND=.30,
        BPX_MAX_VX_COMMAND=.35, BPX_MIN_WZ_COMMAND=.30, BPX_MAX_WZ_COMMAND=.32,
        TURN_FIRST=False, TURN_COMMAND_EPSILON_RPS=.01, AUTO_STAND=True,
        STAND_TIMEOUT_S=10., ROBOT_CONTROL_ENABLED=True, INTENT_STARTUP_TIMEOUT_S=45.)


def scale(value, limit, lo, hi):
    return 0. if value == 0 else math.copysign(lo + min(1., abs(value)/limit)*(hi-lo), value)


def packet(sequence=1, stamp=100., **fields):
    intent = dict(schema='navi-intent-v1', frame_id='base_link', valid=True, paused=False,
                  stamp_s=stamp, sequence=sequence, vx_mps=.025, vy_mps=0., wz_rps=.05,
                  relative_direction_deg=30., reason='tracking_waypoint')
    intent.update(fields)
    return json.dumps(dict(schema='motion-relay-v1', session='test', publisher_count=1,
                           intent=intent))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cfg = configuration()
        self.gate = IntentGate(self.cfg, 'test', scale)

    def feed_ready(self, **fields):
        for i in range(3):
            self.assertTrue(self.gate.ingest(packet(i, 100.+i*.05, **fields), 100.+i*.05, i*.05))
        return self.gate.sample(100.1, .1)

    def test_needs_distinct_fresh_frames(self):
        self.gate.ingest(packet(), 100., 0.)
        for _ in range(20):
            self.gate.ingest(packet(), 100.1, .1)
        result = self.gate.sample(100.1, .1)
        self.assertFalse(result['ready'])
        self.assertEqual(result['consecutive_valid_frames'], 1)
        self.assertEqual(result['sdk_forward'], 0.)

    def test_forward_mapping_and_continuous_yaw_have_no_old_minimum_floor(self):
        result = self.feed_ready()
        self.assertTrue(result['ready'])
        self.assertAlmostEqual(result['sdk_forward'], .325)
        self.assertAlmostEqual(result['sdk_yaw'], .16)

    def test_reverse_and_negative_yaw_preserve_sign(self):
        result = self.feed_ready(vx_mps=-.1, wz_rps=-.1)
        self.assertAlmostEqual(result['sdk_forward'], -.35)
        self.assertAlmostEqual(result['sdk_yaw'], -.32)

    def test_rejects_new_default_point_two_instead_of_reinterpreting_sdk_units(self):
        self.gate.ingest(packet(vx_mps=.2), 100., 0.)
        result = self.gate.sample(100., 0.)
        self.assertFalse(result['ready'])
        self.assertIn('connected_navigation_profile', result['reason'])

    def test_real_report_invalid_intent_zeros_immediately(self):
        self.feed_ready()
        self.gate.ingest(packet(4, 100.15, valid=False, reason='plan_data_stale'), 100.15, .15)
        result = self.gate.sample(100.15, .15)
        self.assertEqual(result['reason'], 'plan_data_stale')
        self.assertEqual(result['sdk_forward'], 0.)
        self.assertEqual(result['sdk_yaw'], 0.)

    def test_rejected_intent_preserves_planner_cause_without_command_lease(self):
        self.feed_ready()
        receipt = self.gate.last_receipt
        self.gate.ingest(packet(4, 100.15, valid=False,
            reason='planner_stop_or_missing_stop_state', planner_state='result_expired',
            planner_reason='planner result exceeded source deadline', plan_age_s=.98,
            pose_age_s=.08), 100.15, .15)
        result = self.gate.sample(100.15, .15)
        self.assertFalse(result['ready'])
        self.assertIsNone(self.gate.last)
        self.assertEqual(self.gate.last_receipt, receipt)
        self.assertEqual((result['sdk_forward'], result['sdk_yaw']), (0., 0.))
        self.assertEqual(result['planner_state'], 'result_expired')
        self.assertEqual(result['planner_reason'], 'planner result exceeded source deadline')
        self.assertAlmostEqual(result['intent_plan_age_s'], .98)
        self.assertAlmostEqual(self.gate.sample(100.65, .65)['diagnostic_receipt_age_s'], .5)

    def test_diagnostic_invalid_numbers_do_not_break_json(self):
        self.gate.ingest(packet(4, 100.15, valid=False, plan_age_s=float('nan'),
            pose_age_s=float('inf')), 100.15, .15)
        result = self.gate.sample(100.15, .15)
        self.assertIsNone(result['intent_plan_age_s'])
        self.assertIsNone(result['intent_pose_age_s'])
        json.dumps(result, allow_nan=False)

    def test_silence_zeros_and_requires_reacquisition(self):
        self.feed_ready()
        self.assertFalse(self.gate.sample(100.46, .46)['ready'])
        self.gate.ingest(packet(4, 100.5), 100.5, .5)
        self.assertFalse(self.gate.sample(100.5, .5)['ready'])

    def test_stamp_timeout_independent_of_receipt(self):
        self.feed_ready()
        result = self.gate.sample(101., .11)
        self.assertEqual(result['reason'], 'intent_stamp_stale_or_future')

    def test_bad_stamp_and_velocity_are_rejected(self):
        for field in ('stamp_s', 'vx_mps', 'vy_mps', 'wz_rps', 'relative_direction_deg'):
            for value in (float('nan'), float('inf'), True, '0'):
                with self.subTest(field=field, value=value):
                    gate = IntentGate(self.cfg, 'test', scale)
                    gate.ingest(packet(**{field: value}), 100., 0.)
                    self.assertFalse(gate.sample(100., 0.)['ready'])
                    self.assertIsNone(gate.last)

    def test_flags_are_boolean_not_truthy_strings(self):
        for fields in ({'valid': 'true'}, {'valid': 1}, {'paused': 'false'}):
            self.gate.ingest(packet(**fields), 100., 0.)
            self.assertIsNone(self.gate.last)

    def test_nonunique_publishers_and_malformed_envelopes_invalidate(self):
        for payload in ('null', '[]', '{', json.dumps(dict(schema='motion-relay-v1',
                     session='test', publisher_count=2, intent=None))):
            self.gate = IntentGate(self.cfg, 'test', scale)
            self.feed_ready()
            self.gate.ingest(payload, 100.15, .15)
            self.assertFalse(self.gate.sample(100.15, .15)['ready'])

    def test_other_session_does_not_refresh(self):
        payload = packet().replace('"session": "test"', '"session": "old"')
        self.gate.ingest(payload, 100., 0.)
        self.assertEqual(self.gate.good_frames, 0)

    def test_discard_before_stand_even_when_datagram_still_fresh(self):
        self.feed_ready()
        self.gate.clear_after_stand(100.2)
        self.gate.ingest(packet(4, 100.15), 100.21, .21)
        self.assertIsNone(self.gate.last)
        self.assertIn('before_stand', self.gate.reason)
        for i in range(3):
            self.gate.ingest(packet(5+i, 100.25+i*.05), 100.25+i*.05, .25+i*.05)
        self.assertTrue(self.gate.sample(100.35, .35)['ready'])

    def test_publisher_sequence_restart_reacquires(self):
        self.feed_ready()
        self.gate.ingest(packet(0, 100.2), 100.2, .2)
        self.assertFalse(self.gate.sample(100.2, .2)['ready'])

    def test_zero_stays_zero_and_turn_first_uses_backend_setting(self):
        result = self.feed_ready(vx_mps=0., wz_rps=0.)
        self.assertEqual((result['sdk_forward'], result['sdk_yaw']), (0., 0.))
        self.cfg.TURN_FIRST = True
        self.gate = IntentGate(self.cfg, 'test', scale)
        self.assertEqual(self.feed_ready()['sdk_forward'], 0.)


class RuntimeTests(unittest.TestCase):
    def test_execute_fresh_after_stand_then_invalid_stops_and_cleanup(self):
        cfg = configuration()
        clock = SimpleNamespace(now=100.)
        handlers, channels, calls, sent, enabled_at = {}, [], [], [], []
        class Robot:
            def setZeroPositionsFlag(self): calls.append('zero_positions')
            def getCurrentMotionState(self): return 6
            def getMotionStateTimestamp(self): return int(clock.now * 1000)
            def getOdometryTimestamp(self): return int(clock.now * 1000)
            def getLegOdom(self):
                return dict(position=[clock.now-100., 0., 0.],
                            orientation=[0., 0., 0., 1.],
                            velocity_body=[0., 0., 0.], angular_velocity=[0., 0., 0.])
            def setWalk(self): calls.append('walk'); return True
            def setVelocity(self,*values): calls.append(('velocity_setup',values)); return True
            def setVelocityControlFlag(self,value):
                calls.append(('enabled',value))
                if value:
                    enabled_at.append(clock.now)
                return True
        class Controller:
            def __init__(self): self.robot=None; self.velocity_enabled=False
            def connect(self): calls.append('connect'); self.robot=Robot()
            def send(self,x,w): sent.append((clock.now,x,w))
            def shutdown(self): calls.append('shutdown'); self.velocity_enabled=False; self.robot=None
        backend = SimpleNamespace(config=cfg,directory=Path('/installed'),sha256='test',
                                  runtime=SimpleNamespace(scaled_command=scale,RobotController=Controller))
        class FakeSocket:
            def __init__(self): self.tick=None; self.sequence=0; self.closed=False; self.sent=[]
            def bind(self,addr): pass
            def setblocking(self,value): pass
            def recvfrom(self,size):
                if self.tick==clock.now: raise BlockingIOError()
                self.tick=clock.now; self.sequence+=1
                valid=clock.now < 101.30
                data=packet(self.sequence,clock.now,valid=valid,
                            reason='tracking' if valid else 'plan_data_stale')
                return data.encode(),('127.0.0.1',123)
            def sendto(self,data,addr): self.sent.append(json.loads(data))
            def close(self): self.closed=True
        def make_socket(*args):
            result=FakeSocket(); channels.append(result); return result
        class Process:
            def poll(self):
                if clock.now > 101.60: handlers[signal.SIGINT](signal.SIGINT,None)
                return None
        process,log=Process(),io.StringIO()
        delayed = []
        write_text = Path.write_text
        def slow_status_write(path, text, *args, **kwargs):
            record = json.loads(text)
            if record.get('phase') == 'running' and clock.now > 101.15 and not delayed:
                # A blocking status write crosses the navigation validity edge.
                # The next SDK send must use a fresh sample, not a cached ready=True.
                delayed.append(clock.now)
                clock.now += .4
            return write_text(path, text, *args, **kwargs)
        with tempfile.TemporaryDirectory() as d,contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(Path,'home',return_value=Path(d)))
            stack.enter_context(patch.object(runtime,'load_backend',return_value=backend))
            stack.enter_context(patch.object(runtime,'start_relay',return_value=(process,log)))
            stack.enter_context(patch.object(runtime,'stop_relay'))
            stack.enter_context(patch.object(runtime.uuid,'uuid4',return_value=SimpleNamespace(hex='test')))
            stack.enter_context(patch.object(runtime.socket,'socket',side_effect=make_socket))
            stack.enter_context(patch.object(runtime.signal,'signal',side_effect=lambda s,f:handlers.setdefault(s,f)))
            stack.enter_context(patch.object(runtime.time,'monotonic',side_effect=lambda:clock.now))
            stack.enter_context(patch.object(runtime.time,'time',side_effect=lambda:clock.now))
            stack.enter_context(patch.object(runtime.time,'sleep',side_effect=lambda dt:setattr(clock,'now',clock.now+dt)))
            stack.enter_context(patch.object(Path,'write_text',new=slow_status_write))
            self.assertEqual(runtime.main(['--execute']),0)
        self.assertTrue(delayed,'exercise blocking status/log IO')
        positive=[(t,x,w) for t,x,w in sent if x or w]
        self.assertTrue(positive,'exercise actual nonzero send branch with fake SDK')
        self.assertEqual(len(enabled_at), 1)
        self.assertTrue(all(t > enabled_at[0] for t,x,w in positive),
                        'never use input sampled before velocity control was enabled')
        self.assertTrue(all(x==0 and w==0 for t,x,w in sent if t>=101.30))
        self.assertEqual(calls.count(('enabled',True)),1)
        self.assertEqual(calls[-1],'shutdown')
        records=channels[1].sent
        self.assertTrue(any(r['control_active'] for r in records))
        self.assertFalse(records[-1]['control_active'])
        self.assertTrue(all(channel.closed for channel in channels))

    def test_importing_backend_never_calls_old_stack_or_main(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'autonomy_config.py').write_text('VALUE=42\n')
            (root/'autonomous_lidar_control.py').write_text('''import autonomy_config as cfg
class RobotController: pass
def scaled_command(*args): return cfg.VALUE
def clean_ros_environment(): return {}
def main(): raise AssertionError('old main must not run')
def start_ros_stack(): raise AssertionError('old stack must not run')
if __name__ == '__main__': main()
''')
            before = sys.modules.get('autonomy_config')
            backend = runtime.load_backend(root)
            self.assertEqual(backend.runtime.scaled_command(), 42)
            self.assertIs(sys.modules.get('autonomy_config'), before)

    def test_refused_enable_does_not_mark_velocity_enabled(self):
        calls = []
        robot = SimpleNamespace(setZeroPositionsFlag=lambda: None, getCurrentMotionState=lambda: 6,
             setWalk=lambda: calls.append('walk'), setVelocity=lambda *a: calls.append('zero'),
             setVelocityControlFlag=lambda flag: False)
        controller = SimpleNamespace(robot=robot, velocity_enabled=False)
        with patch.object(runtime.time, 'sleep', return_value=None):
            with self.assertRaisesRegex(RuntimeError, 'setVelocityControlFlag'):
                runtime.activate_robot(controller, configuration(), lambda: False, lambda: None)
        self.assertFalse(controller.velocity_enabled)
        self.assertEqual(calls, ['walk', 'zero'])

    def test_stop_during_stand_prevents_enable(self):
        controller = SimpleNamespace(robot=object(), velocity_enabled=False)
        with self.assertRaises(InterruptedError):
            runtime.activate_robot(controller, configuration(), lambda: True, lambda: None)
        self.assertFalse(controller.velocity_enabled)

    def test_observer_starts_only_relay_never_sdk_and_exclusively_binds(self):
        handlers, sockets, spawned = {}, [], []
        clock = SimpleNamespace(now=100.)
        cfg = configuration()
        backend = SimpleNamespace(config=cfg, directory=Path('/installed'), sha256='test',
           runtime=SimpleNamespace(scaled_command=scale,
               RobotController=lambda: self.fail('Observer must not create SDK controller')))

        class FakeSocket:
            def __init__(self): self.binds=[]; self.sent=[]; self.closed=False
            def bind(self, address): self.binds.append(address)
            def setblocking(self, value): pass
            def setsockopt(self, *args): raise AssertionError('Do not enable address reuse')
            def recvfrom(self, size): raise BlockingIOError()
            def sendto(self, data, address): self.sent.append((data,address))
            def close(self): self.closed=True

        def socket_factory(*args):
            result = FakeSocket(); sockets.append(result); return result

        class FakeProcess:
            count=0
            def poll(self):
                self.count+=1
                if self.count==4: handlers[signal.SIGINT](signal.SIGINT,None)
                return None

        process, log = FakeProcess(), io.StringIO()
        with tempfile.TemporaryDirectory() as d, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(Path, 'home', return_value=Path(d)))
            stack.enter_context(patch.object(runtime, 'load_backend', return_value=backend))
            start = stack.enter_context(patch.object(runtime, 'start_relay', return_value=(process,log)))
            stop = stack.enter_context(patch.object(runtime, 'stop_relay'))
            stack.enter_context(patch.object(runtime.socket,'socket',side_effect=socket_factory))
            stack.enter_context(patch.object(runtime.signal,'signal',
                side_effect=lambda s,f: handlers.setdefault(s,f)))
            stack.enter_context(patch.object(runtime.time,'monotonic', side_effect=lambda:clock.now))
            stack.enter_context(patch.object(runtime.time,'sleep', side_effect=lambda dt:setattr(clock,'now',clock.now+dt)))
            self.assertEqual(runtime.main(['--observe-only']),0)
            start.assert_called_once()
            stop.assert_called_once_with(process)
        self.assertEqual(sockets[0].binds,[('127.0.0.1',28741)])
        self.assertTrue(all(s.closed for s in sockets))
        records=[json.loads(data) for data,_ in sockets[1].sent]
        self.assertTrue(records)
        self.assertTrue(all(not r['execute'] and not r['control_active'] for r in records))
        self.assertTrue(log.closed)


if __name__ == '__main__':
    unittest.main()
