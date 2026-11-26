"""ROS runs in system Python; YOLO and arm run in an isolated Python worker."""
from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from .config import ROOT, load
from .proof import StationaryProof
from .messages import say


class Worker:
    def __init__(self, config, config_path, mode, execute):
        env = dict(os.environ)
        for key in list(env):
            if key.startswith(('AMENT_', 'COLCON_', 'ROS_', 'RMW_')) or key in (
                    'PYTHONPATH', 'PYTHONHOME', 'LD_LIBRARY_PATH', 'LD_PRELOAD',
                    'VIRTUAL_ENV', 'CONDA_PREFIX', 'CONDA_DEFAULT_ENV', 'CMAKE_PREFIX_PATH'):
                env.pop(key, None)
        interpreter = config['vision_python']
        env['PATH'] = str(Path(interpreter).parent)+os.pathsep+'/usr/bin:/bin'
        self.events = deque(maxlen=128)
        self.complete = False
        self.stopping = False
        self.process = subprocess.Popen(
            [interpreter, '-u', '-m', 'mission.worker', mode, '--config', str(config_path)] +
            (['--execute'] if execute and mode == 'cycle' else []), cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding='utf-8', bufsize=1, start_new_session=True)

        def read():
            last_printed={}
            for line in self.process.stdout:
                record=None
                try:
                    record = json.loads(line)
                    if isinstance(record, dict) and record.get('event'):
                        self.events.append((record, time.monotonic()))
                except (ValueError, TypeError):
                    pass
                event=record.get('event') if isinstance(record,dict) else None
                if event in ('held','no_target'):continue
                if event in ('target','measurement'):
                    now=time.monotonic()
                    if now-last_printed.get(event,float('-inf'))<2.:continue
                    last_printed[event]=now
                if self.stopping and isinstance(record,dict) and record.get('error')=='parent lease lost':
                    print('[%s] 视觉进程退出：父连接已关闭。'%mode,flush=True)
                else:print('[%s] %s' % (mode, line.rstrip()), flush=True)
        threading.Thread(target=read, daemon=True).start()

    def heartbeat(self, allowed, phase=None, reference=None, motion_progress=None):
        if not allowed or self.stopping or self.process.poll() is not None:
            return
        message=dict(lease=True, monotonic_s=time.monotonic(), phase=phase)
        if reference is not None:message['reference']=reference
        if motion_progress is not None:message['motion_progress']=motion_progress
        self.process.stdin.write(json.dumps(message,allow_nan=False)+'\n')
        self.process.stdin.flush()

    def stop(self):
        if not self.stopping:
            self.stopping = True
            try:
                self.process.stdin.close()
            except (OSError, ValueError):
                pass

    def close(self):
        self.stop()
        try:
            self.process.wait(timeout=8.)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3.)


def run(config_path, execute=False):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from std_msgs.msg import String
    from std_srvs.srv import SetBool

    config_path = Path(config_path).resolve()
    config = load(config_path)
    if os.name != 'posix':
        raise RuntimeError('The live mission runs on Jetson Linux; use simulate on Windows')
    import fcntl
    task_lock = open('/tmp/bpx_integrated_task_%s.lock'%os.getuid(),'w')
    try:
        fcntl.flock(task_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        task_lock.close()
        raise RuntimeError('Another mission coordinator is already running')

    class Mission(Node):
        def __init__(self):
            super().__init__('bpx_integrated_mission')
            self.phase, self.reason = 'STARTING', 'loading vision'
            self.phase_since = time.monotonic()
            self.status = None
            self.status_at = None
            self.session = None
            self.bound_session = None
            self.seq = 0
            self.cycles = 0
            self.preview_ready = False
            self.last_vision_at = None
            self.paused_ack = False
            self.pause_future = None
            self.last_pause_call = float('-inf')
            self.worker = None
            self.rearm_after_absence = False
            self.absent_since = None
            self.proof = StationaryProof(config['settle_s'],config['max_stationary_speed_mps'],
                config['max_stationary_yaw_rate_rps'],config['max_stationary_displacement_m'],
                config['max_stationary_rotation_deg'],config['status_timeout_s'])
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.pause = self.create_client(SetBool, '/navi_intent_output/set_paused')
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(String, '/navi/motion/status', self.on_status, qos)
            self.publisher = self.create_publisher(String, '/mission/status', 1)
            self.timer = self.create_timer(.1, self.tick)
            self.worker = Worker(config, config_path, 'preview', False)

        def change(self, phase, reason):
            self.phase, self.reason = phase, reason
            self.phase_since = time.monotonic()
            self.get_logger().info('%s: %s' % (phase, reason))
            names={'STARTING':'启动准备','NAVIGATING':'避障导航与 RGB 识别','OBSERVING':'只观察',
                   'STOPPING':'停车并等待停稳','CYCLE':'测距抓取与回位','RESUMING':'恢复导航',
                   'COMPLETE':'抓取任务完成，继续导航','FAULT':'任务中止'}
            say('正常模式/'+names.get(phase,phase),'失败' if phase=='FAULT' else '阶段切换',reason)

        def fail(self, reason):
            if self.phase == 'FAULT':
                return
            self.change('FAULT', reason)
            self.paused_ack = False
            self.pause_future = None
            if self.worker:
                self.worker.stop()

        def fresh_status(self, now):
            return self.status is not None and self.status_at is not None and 0 <= now-self.status_at <= config['status_timeout_s']

        def on_status(self, msg):
            now = time.monotonic()
            try:
                record = json.loads(msg.data)
                if (self.count_publishers('/navi/motion/status') != 1 or
                        record.get('schema') != 'motion-status-v1' or
                        record.get('task_interlock', {}).get('required') is not True or
                        not isinstance(record.get('session'), str) or not record['session']):
                    raise ValueError('Use the integrated motion launcher with one publisher')
                if self.bound_session and record['session'] != self.bound_session:
                    raise ValueError('Motion controller session changed during a task')
                if (record.get('feedback') or {}).get('fault_latched') is True:
                    raise ValueError('Motion controller fault is latched')
                self.status, self.status_at, self.session = record, now, record['session']
                if self.phase in ('STOPPING', 'CYCLE'):
                    self.proof.update(record, now)
            except (ValueError, AttributeError, TypeError):
                self.proof.reset()
                if execute:
                    self.fail('Invalid, competing or faulted motion feedback')

        def request_pause(self, desired, now):
            if self.pause_future is not None:
                future, asked, began = self.pause_future
                if future.done():
                    self.pause_future = None
                    try:
                        if future.result().success and asked == desired:
                            self.paused_ack = asked
                            if not asked and self.phase == 'RESUMING':
                                self.bound_session = None
                                if self.cycles >= config['max_cycles']:
                                    self.change('COMPLETE', 'arm cycle finished; navigation continues')
                                else:
                                    self.preview_ready = False
                                    self.rearm_after_absence = True
                                    self.absent_since = None
                                    self.worker = Worker(config, config_path, 'preview', False)
                                    self.change('STARTING', 'waiting for a new target after absence')
                    except Exception as exc:
                        self.fail('Pause service failed: '+str(exc))
                elif now-began > 2.:
                    future.cancel()
                    self.pause_future = None
                return
            if now-self.last_pause_call >= .5 and self.pause.service_is_ready():
                request = SetBool.Request()
                request.data = desired
                self.pause_future = self.pause.call_async(request), desired, now
                self.last_pause_call = now

        def handle_events(self, now):
            worker = self.worker
            if worker is None:
                return
            while worker.events:
                event, received = worker.events.popleft()
                kind = event.get('event')
                if kind in ('ready', 'target', 'no_target'):
                    self.last_vision_at = received
                if kind == 'ready' and self.phase == 'STARTING':
                    self.preview_ready = True
                    self.change('NAVIGATING' if execute else 'OBSERVING', 'vision is ready')
                elif kind == 'no_target' and self.rearm_after_absence:
                    if self.absent_since is None:
                        self.absent_since = received
                    if received-self.absent_since >= 2.:
                        self.rearm_after_absence = False
                elif kind == 'target':
                    self.absent_since = None
                    observation = event.get('observation', {})
                    captured = observation.get('captured_monotonic')
                    if (self.phase == 'NAVIGATING' and not self.rearm_after_absence and
                            self.fresh_status(now) and self.status.get('control_active') is True and
                            type(captured) in (int, float) and math.isfinite(captured) and
                            0 <= now-captured <= config['trigger_max_age_s'] and now-received <= .25):
                        self.bound_session = self.session
                        self.proof.reset()
                        self.paused_ack = False
                        self.pause_future = None
                        self.change('STOPPING', 'hold the dog, then reacquire a fresh arm target')
                        worker.stop()
                elif kind == 'complete' and self.phase == 'CYCLE':
                    worker.complete = (event.get('state') == 'STANDBY' and event.get('fault') == 'NONE')
                elif kind == 'error' and not worker.stopping:
                    self.fail('Worker error: '+str(event.get('error')))
            code = worker.process.poll()
            if code is not None:
                # Reader may still be draining final completion bytes after waitpid.
                if not hasattr(worker, 'exited_at'):
                    worker.exited_at = now
                    return
                if now-worker.exited_at < .15:
                    return
                self.worker = None
                if self.phase == 'CYCLE' and code == 0 and worker.complete:
                    self.cycles += 1
                    self.change('RESUMING', 'healthy STANDBY confirmed; request navigation resume')
                    self.pause_future = None
                elif self.phase not in ('STOPPING', 'FAULT'):
                    self.fail('Worker exited without a completed cycle (code=%s)' % code)

        def tick(self):
            now = time.monotonic()
            try:
                self.handle_events(now)
                if (self.phase == 'NAVIGATING' and self.last_vision_at is not None and
                        now-self.last_vision_at > config['vision_stall_timeout_s']):
                    self.fail('RGB vision stopped responding')
                if execute and self.phase in ('STOPPING', 'CYCLE', 'FAULT'):
                    self.request_pause(True, now)
                elif self.phase == 'RESUMING':
                    self.request_pause(False, now)
                if self.phase == 'STARTING' and now-self.phase_since > 180.:
                    self.fail('Vision startup timed out')
                if self.phase == 'STOPPING':
                    if now-self.phase_since > config['stop_timeout_s']:
                        self.fail('No fresh measured stationary confirmation before timeout')
                    elif (self.paused_ack and self.worker is None and self.fresh_status(now) and
                          self.proof.fresh(now)):
                        self.worker = Worker(config, config_path, 'cycle', True)
                        self.change('CYCLE', 'new RGB-D observation, grasp, return and optional basket')
                if self.phase == 'CYCLE':
                    if not self.fresh_status(now) or not self.proof.fresh(now):
                        self.fail('Stationary feedback lost during arm operation')
                    elif now-self.phase_since > config['cycle_timeout_s']:
                        self.fail('Arm cycle timeout; no automatic retry')
                if self.phase == 'RESUMING' and now-self.phase_since > 10.:
                    self.fail('Navigation resume service timed out')
                if self.worker:
                    self.worker.heartbeat(self.phase != 'FAULT')
                allow = bool(execute and self.phase in ('NAVIGATING', 'COMPLETE') and
                             self.fresh_status(now))
                if self.session:
                    self.seq += 1
                    packet = dict(schema='bpx-task-lease-v1', session=self.session, seq=self.seq,
                                  monotonic_s=time.monotonic(), allow_navigation=allow)
                    self.sock.sendto(json.dumps(packet).encode(), ('127.0.0.1', config['interlock_port']))
                self.publisher.publish(String(data=json.dumps(dict(
                    phase=self.phase, reason=self.reason, cycles=self.cycles,
                    allow_navigation=allow, object_capture_verified=False))))
            except Exception as exc:
                self.fail('Mission error: '+str(exc))

        def close(self):
            self.fail('Mission stopped by operator')
            self.tick()
            if self.worker:
                self.worker.close()
            self.sock.close()

    rclpy.init(args=[])
    node = None
    try:
        node = Mission()
        rclpy.spin(node)
    finally:
        if node:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        task_lock.close()
