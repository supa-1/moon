"""Feedback monitor regression tests; no ROS, SDK, sockets or robot motion."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion_command import CommandShaper
from motion_feedback import FeedbackMonitor, MotionExecutor


def odom():
    return dict(position=[0., 0., 0.], orientation=[0., 0., 0., 1.],
                velocity_body=[0., 0., 0.], angular_velocity=[0., 0., 0.])


class Robot:
    def __init__(self, states=None, stamps=None):
        self.states = list(states or [6] * 20)
        self.stamps = list(stamps) if stamps is not None else None
        self.index = 0
        self.stamp_index = 0
        self.calls = {}

    def _call(self, name):
        self.calls[name] = self.calls.get(name, 0) + 1

    def getCurrentMotionState(self):
        self._call('getCurrentMotionState')
        value = self.states[min(self.index, len(self.states)-1)]
        self.index += 1
        if isinstance(value, BaseException):
            raise value
        return value

    def getMotionStateTimestamp(self):
        self._call('getMotionStateTimestamp')
        if self.stamps is None:
            return self.index * 100
        value = self.stamps[min(self.stamp_index, len(self.stamps)-1)]
        self.stamp_index += 1
        if isinstance(value, BaseException):
            raise value
        return value

    def getOdometryTimestamp(self):
        self._call('getOdometryTimestamp')
        return self.index * 100

    def getLegOdom(self):
        self._call('getLegOdom')
        return odom()

    def getControlMode(self):
        self._call('getControlMode')
        return 1

    def getBatteryTimestamp(self):
        self._call('getBatteryTimestamp')
        return self.index * 100

    def getMotorTemperature(self):
        self._call('getMotorTemperature')
        return [30.] * 12

    def getDriverTemperature(self):
        self._call('getDriverTemperature')
        return [31.] * 12


def fastlio_packet(sequence, stamp):
    return dict(schema='fastlio-motion-pose-v1', publisher_count=1,
                global_frame='camera_init', body_frame='base_link', valid=True,
                localization_session_id='session', sequence=sequence,
                source_stamp_s=stamp, stamp_s=stamp, pose=odom())


class FeedbackMonitorTests(unittest.TestCase):
    def prime_sdk(self, robot):
        monitor = FeedbackMonitor(robot, odometry_source='sdk')
        monitor.activate(0.)
        monitor.poll(0.)
        monitor.poll(.1)
        self.assertTrue(monitor.check(.1))
        return monitor

    def test_missing_connection_query_uses_timestamp_evidence(self):
        robot = Robot()
        monitor = FeedbackMonitor(robot, odometry_source='sdk')
        monitor.activate(0.)
        monitor.poll(0.)
        monitor.poll(.1)
        snapshot = monitor.snapshot(.1)
        self.assertFalse(snapshot['connection_query_available'])
        self.assertTrue(snapshot['connected'])
        self.assertEqual(snapshot['connection_evidence'],
                         'advancing_motion_and_odometry_timestamps_not_tcp_ack')

    def test_dynamic_bool_connection_property_is_supported_and_false_blocks(self):
        robot = Robot()
        robot.isConnected = True
        monitor = FeedbackMonitor(robot, odometry_source='sdk')
        monitor.activate(0.)
        monitor.poll(0.)
        monitor.poll(.1)
        snapshot = monitor.snapshot(.1)
        self.assertTrue(snapshot['connection_query_available'])
        self.assertEqual(snapshot['connection_query_mode'], 'bool_property')
        self.assertTrue(snapshot['connected'])
        robot.isConnected = False
        monitor.poll(.2)
        self.assertEqual(monitor.fault, 'sdk_disconnected_or_connection_unavailable')

    def test_present_noncallable_nonbool_connection_property_fails_closed(self):
        robot = Robot()
        robot.isConnected = 'yes'
        monitor = FeedbackMonitor(robot, odometry_source='sdk')
        monitor.activate(0.)
        monitor.poll(0.)
        self.assertEqual(monitor.connection_query_mode, 'invalid')
        self.assertEqual(monitor.fault, 'sdk_connection_query_invalid')

    def test_callable_connection_nonbool_or_exception_fails_closed(self):
        for getter in (lambda: 'yes', lambda: (_ for _ in ()).throw(RuntimeError('bad'))):
            with self.subTest(getter=getter):
                robot = Robot()
                robot.isConnected = getter
                monitor = FeedbackMonitor(robot, odometry_source='sdk')
                monitor.activate(0.)
                monitor.poll(0.)
                self.assertEqual(monitor.connection_query_mode, 'callable')
                self.assertEqual(monitor.fault, 'sdk_disconnected_or_connection_unavailable')

    def test_fastlio_mode_never_polls_unused_sdk_odometry(self):
        robot = Robot()
        monitor = FeedbackMonitor(robot, odometry_source='fastlio')
        monitor.activate(0.)
        monitor.poll(0.)
        monitor.external_pose.ingest(fastlio_packet(1, 100.), 100., .05)
        monitor.external_pose.ingest(fastlio_packet(2, 100.1), 100.1, .1)
        monitor.poll(.1)
        self.assertNotIn('getOdometryTimestamp', robot.calls)
        self.assertNotIn('getLegOdom', robot.calls)
        self.assertEqual(monitor.snapshot(.1)['sdk_odometry_return_type'],
                         'not_polled_fastlio_mode')

    def test_one_bad_motion_state_read_zeros_without_fault_then_recovers(self):
        robot = Robot(states=[6, 6, RuntimeError('temporary'), 6])
        monitor = self.prime_sdk(robot)
        sent = []
        controller = SimpleNamespace(velocity_enabled=True, robot=SimpleNamespace(),
            send=lambda forward, yaw: sent.append((forward, yaw)))
        executor = MotionExecutor(controller, monitor, CommandShaper())
        monitor.poll(.2)
        snapshot = dict(ready=True, sdk_forward=.3, sdk_yaw=.1,
                        requested_vx_mps=.05, requested_wz_rps=.03)
        self.assertFalse(executor.step(snapshot, .2, enabled=True, phase='running'))
        self.assertEqual(sent[-1], (0., 0.))
        self.assertFalse(executor.released)
        self.assertTrue(controller.velocity_enabled)
        self.assertIsNone(monitor.fault)
        self.assertEqual(monitor.snapshot(.2)['motion_state_bad_reads'], 1)
        monitor.poll(.3)
        self.assertTrue(monitor.check(.3))
        self.assertIsNone(monitor.fault)

    def test_repeated_bad_motion_state_reads_latch(self):
        robot = Robot(states=[6, 6, None, RuntimeError('bad'), 'bad'])
        monitor = self.prime_sdk(robot)
        for now in (.2, .3, .4):
            monitor.poll(now)
        self.assertEqual(monitor.fault, 'motion_state_feedback_bad_read_limit')

    def test_bad_motion_state_read_lease_latches_at_boundary(self):
        robot = Robot(states=[6, 6, None])
        monitor = self.prime_sdk(robot)
        monitor.MOTION_STATE_BAD_READ_LIMIT = 99
        monitor.poll(.2)
        self.assertFalse(monitor.check(.499))
        self.assertIsNone(monitor.fault)
        self.assertFalse(monitor.check(.5))
        self.assertEqual(monitor.fault, 'motion_state_feedback_bad_read_limit')

    def test_one_bad_motion_timestamp_read_zeros_then_recovers(self):
        robot = Robot(stamps=[100, 200, RuntimeError('temporary'), 300])
        monitor = self.prime_sdk(robot)
        sent = []
        controller = SimpleNamespace(velocity_enabled=True, robot=SimpleNamespace(),
            send=lambda forward, yaw: sent.append((forward, yaw)))
        executor = MotionExecutor(controller, monitor, CommandShaper())
        monitor.poll(.2)
        snapshot = dict(ready=True, sdk_forward=.3, sdk_yaw=.1,
                        requested_vx_mps=.05, requested_wz_rps=.03)
        self.assertFalse(executor.step(snapshot, .2, enabled=True, phase='running'))
        self.assertEqual(sent[-1], (0., 0.))
        self.assertIsNone(monitor.fault)
        monitor.poll(.3)
        self.assertTrue(monitor.check(.3))

    def test_repeated_bad_motion_timestamp_reads_latch(self):
        robot = Robot(stamps=[100, 200, None, RuntimeError('bad'), 'bad'])
        monitor = self.prime_sdk(robot)
        for now in (.2, .3, .4):
            monitor.poll(now)
        self.assertEqual(monitor.fault, 'motion_state_timestamp_bad_read_limit')

    def test_bad_motion_timestamp_read_lease_latches_at_boundary(self):
        robot = Robot(stamps=[100, 200, None])
        monitor = self.prime_sdk(robot)
        monitor.MOTION_TIMESTAMP_BAD_READ_LIMIT = 99
        monitor.poll(.2)
        self.assertFalse(monitor.check(.499))
        self.assertIsNone(monitor.fault)
        self.assertFalse(monitor.check(.5))
        self.assertEqual(monitor.fault, 'motion_state_timestamp_bad_read_limit')

    def test_motion_timestamp_regression_latches_immediately(self):
        robot = Robot(stamps=[100, 200, 100])
        monitor = self.prime_sdk(robot)
        monitor.poll(.2)
        self.assertEqual(monitor.fault, 'sdk_device_timestamp_regressed')

    def test_valid_transition_from_six_to_zero_or_three_latches_immediately(self):
        for stopped_state in (0, 3):
            with self.subTest(stopped_state=stopped_state):
                robot = Robot(states=[6, 6, stopped_state])
                monitor = self.prime_sdk(robot)
                monitor.poll(.2)
                self.assertEqual(monitor.fault,
                                 'live_motion_state_not_6: ' + str(stopped_state))

    def test_single_bad_state_read_does_not_destroy_existing_fastlio_hold(self):
        robot = Robot(states=[6, 6, 6, RuntimeError('temporary')])
        monitor = FeedbackMonitor(robot, odometry_source='fastlio')
        monitor.activate(0.)
        monitor.poll(0.)
        monitor.external_pose.ingest(fastlio_packet(1, 100.), 100., .05)
        monitor.external_pose.ingest(fastlio_packet(2, 100.1), 100.1, .1)
        monitor.poll(.1)
        self.assertTrue(monitor.check(.1))
        monitor.poll(.51)
        self.assertIsNotNone(monitor.hold)
        hold_started = monitor.hold['started_monotonic_s']
        monitor.poll(.61)
        self.assertIsNone(monitor.fault)
        self.assertIsNotNone(monitor.hold)
        self.assertEqual(monitor.hold['started_monotonic_s'], hold_started)

    def test_diagnostic_getters_stop_synchronously_after_activation(self):
        robot = Robot()
        monitor = FeedbackMonitor(robot, odometry_source='sdk')
        for step in range(61):
            monitor.poll(step / 10.)
        self.assertEqual(robot.calls['getControlMode'], 7)  # 0 through 6 seconds
        self.assertEqual(robot.calls['getMotorTemperature'], 2)  # 0 and 5 seconds
        self.assertEqual(robot.calls['getDriverTemperature'], 2)
        before = dict(robot.calls)
        monitor.activate(6.1)
        for step in range(62, 91):
            monitor.poll(step / 10.)
        for name in ('getControlMode', 'getBatteryTimestamp',
                     'getMotorTemperature', 'getDriverTemperature'):
            self.assertEqual(robot.calls[name], before[name])
        snapshot = monitor.snapshot(9.)
        self.assertEqual(snapshot['diagnostic_getter_policy'], 'pre_activation_only')
        self.assertFalse(snapshot['diagnostic_getters_enabled'])
        self.assertTrue(snapshot['temperatures']['stale_after_activation'])
        self.assertFalse(snapshot['temperatures']['sample_current'])
        self.assertFalse(snapshot['temperatures']['group_timestamp_fresh'])


if __name__ == '__main__':
    unittest.main()
