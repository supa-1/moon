"""Continuous traversal adapter: takeover leaves mapping and advice running."""
from dataclasses import fields
import math
from pathlib import Path
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Bool

from navi_intent_core.exploration.continuous_mission import ContinuousConfig, ContinuousExplorer
from navi_intent_core.exploration.progress_archive import ProgressArchive
from .course_exploration_node import CourseExplorationNode
from .exploration_node import ExplorationNode, _configure_cpu_affinity_from_environment, _stamp_seconds


class ContinuousExplorationNode(CourseExplorationNode):
    def __init__(self):
        self._progress_archive = None
        self._record_error = None
        self._last_checkpoint_monotonic = float('-inf')
        self._control_active = False
        super().__init__()
        self._return_subscription = self.create_subscription(
            Bool, self.get_parameter('continuous_return_home_topic').value,
            self._return_home_callback, 1, callback_group=self._control_callback_group)
        if self.get_parameter('continuous_record_enabled').value:
            try:
                self._progress_archive = ProgressArchive.new_session(
                    Path(self.get_parameter('continuous_record_directory').value))
            except Exception as exc:
                self._record_failure(exc)
        self.get_logger().info(
            'continuous traversal ready: control_active=false keeps mapping and advice alive; '
            'return_home=true requests a route to the original start')

    def _declare_parameters(self):
        super()._declare_parameters()
        self.declare_parameter('continuous_task_mode', 'course')
        self.declare_parameter('continuous_control_active_topic', '/navi/planner/control_active')
        self.declare_parameter('continuous_return_home_topic', '/navi/planner/return_home')
        self.declare_parameter('continuous_record_enabled', True)
        self.declare_parameter('continuous_record_directory', '~/.ros/navi_continuous')
        self.declare_parameter('continuous_checkpoint_period_s', 2.0)
        config = ContinuousConfig()
        for field in fields(ContinuousConfig):
            self.declare_parameter('continuous_' + field.name, getattr(config, field.name))

    def _load_parameters(self):
        super()._load_parameters()
        self._control_active_topic = str(self.get_parameter('continuous_control_active_topic').value)
        if not self._control_active_topic.startswith('/'):
            raise ValueError('continuous_control_active_topic must be absolute')
        mode = self.get_parameter('continuous_task_mode').value
        if mode not in ('course', 'explore'):
            raise ValueError('continuous_task_mode must be course or explore')
        self._checkpoint_period_s = float(
            self.get_parameter('continuous_checkpoint_period_s').value)
        if not math.isfinite(self._checkpoint_period_s) or self._checkpoint_period_s <= 0.:
            raise ValueError('continuous_checkpoint_period_s must be finite and positive')

    def _reset_core(self):
        if self.get_parameter('continuous_task_mode').value == 'course':
            CourseExplorationNode._reset_core(self)
        else:
            ExplorationNode._reset_core(self)
        defaults = ContinuousConfig()
        options = {}
        for field in fields(ContinuousConfig):
            key = 'continuous_' + field.name
            value = self.get_parameter(key).value
            default = getattr(defaults, field.name)
            # Bool and integer options are distinct ROS parameter types. Never
            # coerce False to 0.0 or silently truncate a fractional retry count.
            if type(default) in (bool, int):
                if type(value) is not type(default):
                    raise ValueError(key + ' must be ' + type(default).__name__)
            elif type(default) is float:
                if type(value) not in (int, float):
                    raise ValueError(key + ' must be numeric')
                value = float(value)
            options[field.name] = value
        self._explorer = ContinuousExplorer(self._explorer, config=ContinuousConfig(**options),
                                            clock=time.monotonic)
        self._explorer.set_control_active(self._control_active)

    def _return_home_callback(self, message):
        if message.data:
            self._worker.submit_control('return_home', True)

    def _record_failure(self, exception):
        message = type(exception).__name__ + ': ' + str(exception)
        if message != self._record_error:
            self.get_logger().warning('progress recording unavailable: ' + message)
        self._record_error = message

    def _lookup_pose(self, message):
        pose = super()._lookup_pose(message)
        archive = self._progress_archive
        if archive is not None:
            try:
                archive.submit_pose(dict(stamp_s=_stamp_seconds(message.header.stamp),
                    x=float(pose.x), y=float(pose.y), yaw=float(pose.yaw),
                    control_active=self._control_active,
                    global_frame=self._global_frame, base_frame=self._base_frame))
            except Exception as exc:
                self._record_failure(exc)
        return pose

    def _checkpoint(self, stamp_s):
        if self._progress_archive is not None:
            try:
                with self._state_lock:
                    session = self._session_fields_locked()
                detached = self._detached_checkpoint
                raw = detached[1] if detached is not None and detached[0] == stamp_s else None
                self._progress_archive.submit_checkpoint(self._explorer.grid,
                    dict(self._explorer.mission_metadata(), **session), stamp_s, raw_arrays=raw)
            except Exception as exc:
                self._record_failure(exc)

    def _after_scan_processed(self, stamp_s):
        now = time.monotonic()
        if now - self._last_checkpoint_monotonic >= self._checkpoint_period_s:
            self._checkpoint(stamp_s)
            self._last_checkpoint_monotonic = now

    def _before_session_reset(self):
        archive = self._progress_archive
        if archive is None:
            return
        if self._last_integrated_scan_stamp_s is not None:
            # Reset must not claim success when its final old-frame snapshot
            # was rejected; ordinary periodic recording remains best effort.
            with self._state_lock:
                session = self._session_fields_locked()
            if not archive.submit_checkpoint(self._explorer.grid,
                    dict(self._explorer.mission_metadata(), **session), self._last_integrated_scan_stamp_s):
                raise RuntimeError('old mission checkpoint was rejected; reset refused')
        if not archive.close():
            raise RuntimeError('old mission archive did not finish; reset refused')
        if archive.status().get('error'):
            raise RuntimeError('old mission archive failed; reset refused')
        self._progress_archive = None

    def _after_session_reset(self):
        self._last_checkpoint_monotonic = float('-inf')
        if self.get_parameter('continuous_record_enabled').value:
            try:
                self._progress_archive = ProgressArchive.new_session(
                    Path(self.get_parameter('continuous_record_directory').value))
            except Exception as exc:
                self._record_failure(exc)

    def _publish_status(self, **fields):
        if self._progress_archive is not None:
            status = self._progress_archive.status()
            fields['progress_recording'] = status
            if status.get('error'):
                self._record_failure(RuntimeError(status['error']))
        if self._record_error:
            fields['progress_recording_error'] = self._record_error
        super()._publish_status(**fields)

    def destroy_node(self):
        self._stop_worker()
        if self._progress_archive is not None:
            if self._last_integrated_scan_stamp_s is not None:
                self._checkpoint(self._last_integrated_scan_stamp_s)
            if not self._progress_archive.close():
                self.get_logger().warning(
                    'progress writer did not finish its final flush; inspect recording status and files')
        return super().destroy_node()


def main(args=None):
    _configure_cpu_affinity_from_environment()
    rclpy.init(args=args)
    node, executor = None, None
    try:
        node = ContinuousExplorationNode()
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        while rclpy.ok():
            executor.spin_once(timeout_sec=.05)
            time.sleep(.001)
    except KeyboardInterrupt:
        pass
    finally:
        if executor is not None:
            executor.shutdown(timeout_sec=1.)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
