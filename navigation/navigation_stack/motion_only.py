#!/usr/bin/env python3
"""Attach the installed dog_navi_1027 SDK backend to an already-running navigator.

Default: observe only. --execute: enable after valid input and posture readiness.
Never invokes the old backend main/start_ros_stack or launches sensors/navigation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
import uuid

from motion_logic import IntentGate
from motion_command import CommandShaper
from motion_feedback import BoundedHistory, FeedbackMonitor, MotionExecutor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from mission.interlock import TaskInterlock, open_receiver, drain as drain_task


def load_backend(directory, overrides=None):
    directory = Path(directory).expanduser().resolve()
    if '.Trash' in directory.parts or 'Trash' in directory.parts:
        raise RuntimeError('请选择实际安装目录，不使用回收站副本')
    config_path = directory / 'autonomy_config.py'
    main_path = directory / 'autonomous_lidar_control.py'
    for path in (config_path, main_path):
        if not path.is_file():
            raise RuntimeError('找不到主控文件：' + str(path))

    def read_module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    config = read_module('_installed_dog_motion_config', config_path)
    from mission.config import motion_overrides
    for key, value in (motion_overrides() if overrides is None else overrides).items():
        setattr(config, key, value)
    previous = sys.modules.get('autonomy_config')
    try:
        sys.modules['autonomy_config'] = config
        runtime = read_module('_installed_dog_motion_backend', main_path)
    finally:
        if previous is None:
            sys.modules.pop('autonomy_config', None)
        else:
            sys.modules['autonomy_config'] = previous
    for name in ('RobotController', 'scaled_command', 'clean_ros_environment'):
        if not hasattr(runtime, name):
            raise RuntimeError('不兼容的原主控版本，缺少 ' + name)
    return SimpleNamespace(config=config, runtime=runtime, directory=directory,
                           sha256=hashlib.sha256(main_path.read_bytes()).hexdigest())


def activate_robot(controller, config, stopping, progress, report_state=None):
    """Wait for Motion(6); manual mode sends no posture commands or calibration."""
    robot = controller.robot
    if robot is None:
        raise RuntimeError('BPX not connected')

    def check():
        if stopping():
            raise InterruptedError('停止请求')
        progress()
        if stopping():
            raise InterruptedError('停止请求')

    timeout = float(config.STAND_TIMEOUT_S)
    if not 0. < timeout <= 120.:
        raise ValueError('STAND_TIMEOUT_S must be in (0, 120]')
    deadline = time.monotonic() + timeout
    stand_requested = False
    last_stand_request = None
    while True:
        check()
        raw_state = robot.getCurrentMotionState()
        state = None if raw_state is None else int(raw_state)
        if report_state is not None:
            report_state(state)
        # progress() keeps receiving intents while no movement is permitted.
        check()
        if state == 6:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError('等待 motion_state=6 超时；last_motion_state=%s; '
                               'auto_stand=%s; stand_requested=%s' %
                               (state, bool(config.AUTO_STAND), stand_requested))
        if config.AUTO_STAND:
            if state not in (None, 0, 1):
                raise RuntimeError('不在可自动起立状态：motion_state=%s；请使用遥控器确认姿态' % state)
            # Retain the vendor's 200 ms stand-request cadence. This is not
            # calibration; Motion(6) exits the loop before another request.
            if state in (0, 1) and (last_stand_request is None or
                                   time.monotonic() - last_stand_request >= .2):
                if robot.setStandUp() is False:
                    raise RuntimeError('BPX 拒绝起立')
                stand_requested = True
                last_stand_request = time.monotonic()
        time.sleep(.05)
    check()
    for name, args in (('setWalk', ()), ('setVelocity', (0., 0., 0.)),
                       ('setVelocityControlFlag', (True,))):
        check()
        if getattr(robot, name)(*args) is False:
            raise RuntimeError('BPX 拒绝 ' + name)
    controller.velocity_enabled = True


def drain_socket(sock, gate, *, discard=False, feedback=None, session=None):
    # Bounded draining prevents an input flood starving the 50 Hz stop path.
    for _ in range(64):
        try:
            payload, address = sock.recvfrom(65507)
        except BlockingIOError:
            return
        if address[0] != '127.0.0.1' or discard:
            continue
        wall, mono = time.time(), time.monotonic()
        if feedback is not None:
            feedback.ingest_envelope(payload, wall, mono, session)
        gate.ingest(payload, wall, mono)


def start_relay(backend, session, intent_port, status_port, log_directory):
    script = 'source "$1" underlays && shift && exec /usr/bin/python3 -s -B "$@"'
    command = ['/bin/bash', '--noprofile', '--norc', '-c', script, 'motion-relay',
               str(ROOT / 'navigation/env.sh'),
               str(ROOT / 'motion_relay.py'), '--session', session,
               '--intent-port', str(intent_port), '--status-port', str(status_port)]
    if getattr(backend, 'feedback_odometry', 'sdk') == 'fastlio':
        command.extend(['--feedback-odometry', 'fastlio'])
    log = (log_directory / 'relay.log').open('w', encoding='utf-8')
    try:
        process = subprocess.Popen(command, env=backend.runtime.clean_ros_environment(),
                                   cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
    except BaseException:
        log.close()
        raise
    return process, log


def stop_relay(process):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=3)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=2)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controller-dir', type=Path, default=Path.home() / 'dog_navi_1027')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='有效意图到达后自动起立并运动')
    mode.add_argument('--observe-only', action='store_true', help='只观察；默认模式，不导入SDK')
    parser.add_argument('--manual-stand', action='store_true',
                        help='本次运行不发起立或零位标定命令，等待遥控器起立到状态6')
    parser.add_argument('--keep-posture-on-exit', action='store_true',
                        help='本次运行关闭原主控 SIT_ON_EXIT，退出仍停车并释放控制')
    parser.add_argument('--feedback-odometry', choices=('sdk', 'fastlio'), default='sdk',
                        help='运动响应检查的位姿来源；fastlio 使用质量有效、同一时刻的机身 TF')
    parser.add_argument('--intent-port', type=int, default=28741)
    parser.add_argument('--status-port', type=int, default=28742)
    parser.add_argument('--task-interlock-port', type=int, default=0,
                        help='Optional local mission lease receiver; holds motion until permission arrives')
    parser.add_argument('--stand-ready-file', type=Path, help='先起立，写入本次运行就绪文件，再等待导航')
    parser.add_argument('--shutdown-result-file', type=Path)
    parser.add_argument('--cube-config', type=Path, help='持续RGB魔方识别，识别后接管并终止导航运动')
    parser.add_argument('--archive-navigation',action='store_true',help='Use the archived backend parameters without integrated overrides')
    args = parser.parse_args(argv)
    if args.cube_config and not args.execute:
        parser.error('--cube-config requires --execute')
    if args.stand_ready_file and not args.execute:
        parser.error('--stand-ready-file requires --execute')
    if (args.manual_stand or args.keep_posture_on_exit) and not args.execute:
        parser.error('姿态选项仅适用于 --execute')
    if not all(1024 <= p <= 65535 for p in (args.intent_port, args.status_port)) or args.intent_port == args.status_port:
        parser.error('两个端口须不同，且在1024至65535之间')
    if args.task_interlock_port and (not 1024 <= args.task_interlock_port <= 65535 or
                                   args.task_interlock_port in (args.intent_port, args.status_port)):
        parser.error('task interlock port must be distinct and in 1024..65535')
    backend = load_backend(args.controller_dir,overrides={}) if args.archive_navigation else load_backend(args.controller_dir)
    backend.feedback_odometry = args.feedback_odometry
    config = backend.config
    if args.manual_stand:
        config.AUTO_STAND = False
    if args.keep_posture_on_exit:
        config.SIT_ON_EXIT = False
    if args.execute and not config.ROBOT_CONTROL_ENABLED:
        parser.error('原配置 ROBOT_CONTROL_ENABLED=False；不会覆盖原配置启用运动')
    session = uuid.uuid4().hex
    gate = IntentGate(config, session, backend.runtime.scaled_command)
    from mission.config import master
    task_lease = TaskInterlock(session, master().TASK['status_timeout_s']) if args.task_interlock_port else None
    task_receiver = None

    def sample_command(wall, now):
        if task_receiver is not None:
            drain_task(task_receiver, task_lease, now)
        snapshot = gate.sample(wall, now)
        return task_lease.gate(snapshot, now) if task_lease is not None else snapshot
    log_directory = Path.home() / '.ros/navi_motion' / (time.strftime('%Y%m%d_%H%M%S') + '_' + session[:8])
    log_directory.mkdir(parents=True, exist_ok=True)
    stop = False

    def request_stop(_signum, _frame):
        nonlocal stop
        stop = True

    old_handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
    receiver = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    process = log = controller = cube = None
    phase, last_print, last_status, last_reason = 'waiting_for_intent', -1e10, -1e10, None
    started = False
    has_run = False
    failure = None
    activation_state = None
    feedback = executor = None
    shaper = CommandShaper(yaw_slew_per_s=float(getattr(config, 'SDK_YAW_SLEW_PER_S', .8)),
                          max_dt_s=float(getattr(config, 'SDK_YAW_MAX_SLEW_DT_S', .1)))
    history = BoundedHistory(log_directory)

    def status(snapshot, *, force=False):
        nonlocal last_status, last_print, last_reason
        now = time.monotonic()
        live = feedback.snapshot(now) if feedback is not None else None
        active = bool(args.execute and controller is not None and controller.velocity_enabled
                      and started and snapshot['ready'] and not stop and phase == 'running'
                      and live is not None and live['ready'] and not live['fault_latched'])
        record = dict(snapshot, schema='motion-status-v1', session=session, stamp_s=time.time(),
                      phase=phase, execute=bool(args.execute), control_active=active,
                      activation_policy='no-auto-zero-v2',
                      feedback_policy='feedback-monitor-v5-preactivation-diagnostics',
                      feedback_odometry_source=args.feedback_odometry,
                      auto_stand=bool(config.AUTO_STAND),
                      sit_on_exit=bool(getattr(config, 'SIT_ON_EXIT', False)),
                      activation_motion_state=activation_state,
                      connected=live['connected'] if live is not None else None,
                      live_motion_state=live['motion_state'] if live is not None else None,
                      feedback=live, command_shaper=shaper.diagnostics(),
                      velocity_enabled=bool(controller is not None and controller.velocity_enabled),
                      controller_directory=str(backend.directory), controller_sha256=backend.sha256,
                      nav_max_vx_mps=config.NAV_MAX_VX_MPS, sdk_values_are_physical_units=False,
                      prepared_sdk_forward=snapshot['sdk_forward'],
                      prepared_sdk_yaw=snapshot['sdk_yaw'],
                      history_dropped=history.dropped, history_error=history.error)
        record.update(executor.last_send if executor is not None else dict(
            sent_sdk_forward=None, sent_sdk_yaw=None, sdk_send_completed_wall_s=None,
            sdk_send_completed_monotonic_s=None,
            sdk_send_result='no_send_completed'))
        record['task_interlock'] = (task_lease.snapshot(now) if task_lease is not None else
                                    dict(required=False, allowed=True))
        completed = record['sdk_send_completed_monotonic_s']
        record['sdk_send_completed_age_s'] = None if completed is None else max(0., now-completed)
        record['navigation_ready'] = bool(snapshot['ready'])
        record['navigation_reason'] = snapshot['reason']
        if args.execute:
            record['ready'] = bool(snapshot['ready'] and live is not None and live['ready']
                                   and not live['fault_latched'] and not stop)
            if live is None:
                record['reason'] = 'waiting_for_sdk_feedback'
            elif live['fault_latched'] or not live['ready']:
                record['reason'] = live['fault_reason'] or live['reason'] or 'waiting_for_post_activation_feedback'
        if phase == 'cube_target_takeover':
            record.update(ready=False,control_active=False,reason='cube_target_takeover',
                          cube_task_phase=cube.machine.phase)
        if force or now - last_status >= .1:
            encoded = json.dumps(record, ensure_ascii=False, allow_nan=False)
            sender.sendto(encoded.encode(), ('127.0.0.1', args.status_port))
            (log_directory / 'latest.json').write_text(encoded + '\n', encoding='utf-8')
            history.append(dict(record, kind='status'))
            last_status = now
        key = (phase, record['reason'], record['ready'], snapshot.get('planner_reason'),
               live['fault_reason'] if live else None)
        if force or key != last_reason or now - last_print >= 1.:
            print(f"[{phase}] ready={record['ready']} reason={record['reason']} "
                  f"nav(vx,wz)=({snapshot['requested_vx_mps']:.3f},{snapshot['requested_wz_rps']:.3f}) "
                  f"SDK last completed=({record['sent_sdk_forward']},{record['sent_sdk_yaw']}) "
                  f"active={active} live_state={record['live_motion_state']} "
                  f"feedback={live['reason'] if live else 'observe_only'} pose_source={args.feedback_odometry} "
                  f"planner={snapshot.get('planner_state', '')}:"
                  f"{snapshot.get('planner_reason', '')}", flush=True)
            last_print, last_reason = now, key

    def progress():
        if cube is not None and not started:
            cube.scan(active=False)  # Keep camera lease alive during stand-up.
        if process.poll() is not None:
            raise RuntimeError('ROS relay 已退出；查看 ' + str(log_directory / 'relay.log'))
        drain_socket(receiver, gate, feedback=feedback, session=session)
        if feedback is not None:
            feedback.poll(time.monotonic())
        status(sample_command(time.time(), time.monotonic()))

    def report_activation_state(state):
        nonlocal activation_state
        activation_state = state

    try:
        if args.task_interlock_port:
            task_receiver = open_receiver(args.task_interlock_port)
        # No SO_REUSEADDR: duplicate original/new executors cannot share this port.
        receiver.bind(('127.0.0.1', args.intent_port))
        receiver.setblocking(False)
        process, log = start_relay(backend, session, args.intent_port, args.status_port, log_directory)
        print(f"主控来源：{backend.directory}\n日志：{log_directory}\n"
              '仅连接现有导航，不启动雷达、FAST-LIO 或旧导航。', flush=True)
        print(('执行模式：auto_stand=%s; sit_on_exit=%s; 不进行自动零位标定。' %
               (bool(config.AUTO_STAND), bool(getattr(config, 'SIT_ON_EXIT', False)))) if args.execute else
              '只观察模式：不导入 BPX SDK，不连接或控制机械狗。', flush=True)
        if args.execute:
            phase = 'connecting'
            status(sample_command(time.time(), time.monotonic()), force=True)
            controller = backend.runtime.RobotController()
            controller.connect()
            feedback = FeedbackMonitor(controller.robot, odometry_source=args.feedback_odometry)
            executor = MotionExecutor(controller, feedback, shaper, history.append)
            feedback.poll(time.monotonic())
            if feedback.missing_required:
                raise RuntimeError('required SDK feedback getters unavailable: ' + ','.join(feedback.missing_required))
            if args.cube_config:
                from mission.cube_navigation import CubeNavigation
                cube=CubeNavigation(args.cube_config,controller,lambda:stop)
                cube.warmup()
        if args.stand_ready_file:
            phase = 'standing'
            activate_robot(controller, config, lambda: stop, progress, report_activation_state)
            # FAST-LIO starts only after this stand barrier. Arm the motion
            # feedback monitor when the first valid navigation arrives below.
            drain_socket(receiver, gate, discard=True)
            gate.clear_after_stand(time.time())
            started = True
            args.stand_ready_file.write_text(json.dumps(dict(motion_state=activation_state, pid=os.getpid())), encoding='utf-8')
            print('[总程序] 机械狗起立完成，等待启动导航', flush=True)
        phase = 'waiting_for_intent' if args.execute else 'observing'
        startup_deadline = time.monotonic() + config.INTENT_STARTUP_TIMEOUT_S
        interval = 1. / config.COMMAND_RATE_HZ
        while not stop:
            tick = time.monotonic()
            # Status logging may block. Do it BEFORE taking the command snapshot.
            progress()
            drain_socket(receiver, gate, feedback=feedback, session=session)
            snapshot = sample_command(time.time(), time.monotonic())
            if cube is not None and cube.scan(active=started and has_run):
                phase='cube_target_takeover'
                # scan() has completed a zero-speed send; clear the old motion expectation.
                shaper.update(0.,0.,time.monotonic(),enabled=False)
                feedback.record_command(0.,0.,0.,0.,time.monotonic(),(phase,None,None))
                outcome=cube.approach(maintenance=lambda:status(sample_command(time.time(),time.monotonic())))
                if outcome=='resume_after_pickup':
                    cube.prepare_resume_after_pickup(maintenance=lambda:status(sample_command(time.time(),time.monotonic())))
                    feedback=FeedbackMonitor(controller.robot,odometry_source=args.feedback_odometry)
                    executor=MotionExecutor(controller,feedback,shaper,history.append)
                    def pickup_stand_progress():
                        cube.scan(active=False)
                        progress()
                    activate_robot(controller,config,lambda:stop,pickup_stand_progress,report_activation_state)
                    feedback.activate(time.monotonic())
                    outcome='resume_navigation'
                if outcome!='resume_navigation':
                    return outcome
                # Ignore commands queued during confirmation and collect fresh nav intent.
                drain_socket(receiver,gate,discard=True)
                gate.clear_after_stand(time.time())
                phase='waiting_for_intent'
                snapshot=sample_command(time.time(),time.monotonic())
            if (args.execute and started and snapshot['ready'] and
                    feedback.activated_at is None):
                feedback.activate(time.monotonic())
            if (args.execute and not started and snapshot['ready'] and
                    feedback.connection_state(tick) is not True):
                # A present-but-false/invalid connection report must not reach
                # the posture or velocity-enable sequence. When the binding has
                # no connection API, FeedbackMonitor requires timestamp progress.
                phase = 'waiting_for_sdk_feedback'
            elif args.execute and not started and snapshot['ready']:
                phase = 'standing' if config.AUTO_STAND else 'waiting_for_manual_stand'
                activate_robot(controller, config, lambda: stop, progress, report_activation_state)
                history.append(dict(kind='action', action='activation_sequence_completed',
                                    result='call_completion_not_hardware_ack', stamp_s=time.time(),
                                    auto_stand=bool(config.AUTO_STAND)))
                feedback.activate(time.monotonic())
                drain_socket(receiver, gate, discard=True)
                gate.clear_after_stand(time.time())
                phase = 'waiting_after_stand'
                # Do not apply the command collected before standing.
                started = True
                startup_deadline = time.monotonic() + config.INTENT_STARTUP_TIMEOUT_S
                snapshot = sample_command(time.time(), time.monotonic())
            elif args.execute and feedback is not None and feedback.fault:
                phase = 'execution_blocked'
            elif args.execute and started and snapshot['ready'] and feedback.check(time.monotonic()):
                phase = 'running'
                has_run = True
            elif args.execute and started and feedback.hold is not None:
                phase = 'feedback_hold'
            elif phase in ('running', 'feedback_hold') and not snapshot['ready']:
                phase = 'waiting_for_intent'
            if args.execute and executor is not None and started:
                # Recheck after activation/state transitions; no logging or other
                # blocking work may intervene between this sample and SDK send.
                snapshot = sample_command(time.time(), time.monotonic())
                if not snapshot['ready'] and phase == 'running':
                    phase = 'waiting_for_intent'
                moving = phase == 'running' and snapshot['ready'] and not stop
                executor.step(snapshot, time.monotonic(), enabled=moving, phase=phase,
                              sample_latest=lambda: sample_command(time.time(), time.monotonic()),
                              can_execute=lambda: not stop and phase == 'running')
                snapshot = sample_command(time.time(), time.monotonic())
                if feedback.fault:
                    phase = 'execution_blocked'
                    # Faults never enter the old backend's optional sit-on-exit path.
                    config.SIT_ON_EXIT = False
                elif feedback.hold is not None:
                    phase = 'feedback_hold'
                elif not snapshot['ready'] and phase == 'running':
                    phase = 'waiting_for_intent'
            if args.execute and phase in ('waiting_for_intent', 'waiting_for_sdk_feedback',
                                          'waiting_after_stand') and not has_run:
                if tick > startup_deadline:
                    raise RuntimeError('等待有效导航超时：' + snapshot['reason'])
            status(snapshot)
            time.sleep(max(0., interval - (time.monotonic() - tick)))
        return 0
    except InterruptedError:
        return 0
    except Exception as exc:
        failure = f'{type(exc).__name__}: {exc}'
        if feedback is not None:
            feedback.trip('runtime_exception: ' + failure)
        config.SIT_ON_EXIT = False
        print('启动/执行失败：' + failure, file=sys.stderr, flush=True)
        return 1
    finally:
        phase = 'stopping'
        gate.invalidate(failure or 'user_stopped')
        try:
            status(sample_command(time.time(), time.monotonic()), force=True)
        except Exception:
            pass
        try:
            if controller is not None:
                from dog_shutdown import sit_and_wait
                from mission.config import master
                confirmed = False
                config.SIT_ON_EXIT = False
                try:
                    confirmed = sit_and_wait(controller.robot, master().SHUTDOWN)
                    history.append(dict(kind='action', action='exit_sit', confirmed_state0=confirmed,
                                        stamp_s=time.time()))
                finally:
                    try:
                        controller.shutdown()
                    finally:
                        if args.shutdown_result_file:
                            args.shutdown_result_file.write_text(json.dumps(dict(confirmed_state0=confirmed)), encoding='utf-8')
        finally:
            if cube is not None:
                try:cube.close()
                except Exception as error:print('关闭视觉进程失败: '+str(error),flush=True)
            history.close()
            stop_relay(process)
            if log is not None:
                log.close()
            receiver.close()
            sender.close()
            if task_receiver is not None:
                task_receiver.close()
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


if __name__ == '__main__':
    raise SystemExit(main())
