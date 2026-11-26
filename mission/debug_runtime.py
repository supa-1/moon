"""Debug mode: one SDK owner, no ROS/LiDAR/planner launch or navigation import."""
from __future__ import annotations
import json
from pathlib import Path
import signal
import sys
import time

from .config import ROOT, load, check_firmware_configuration
from .debug_flow import DebugMachine
from .runtime import Worker
from .messages import Progress, say


def wait_arm(config):
    say('C板预检','开始','连接 '+config['arm_port']+'，检查初始化和故障状态')
    sys.path.insert(0,str(ROOT/'arm/jetson'))
    from bpx_bridge.client import RobotClient
    with RobotClient(config['arm_port']) as client:
        deadline = time.monotonic()+config['target_timeout_s']
        last_status=None
        while True:
            status = client.status()
            key=(status.state,status.fault)
            if key!=last_status:
                say('C板状态','等待' if status.state=='HOMING' else '反馈',
                    '状态=%s；故障=%s'%(status.state,status.fault))
                last_status=key
            if status.fault != 'NONE':
                raise RuntimeError('C board is faulted: '+status.fault)
            if status.state == 'STANDBY':
                if not status.protocol_ready:
                    raise RuntimeError('C board firmware has not enabled the motion protocol')
                if config['basket']:
                    client.require_waypoint_support()
                say('C板预检','通过','健康 STANDBY，允许继续启动')
                return
            if status.state != 'HOMING' or time.monotonic() >= deadline:
                raise RuntimeError('C board must finish initialization in STANDBY, got '+status.state)
            time.sleep(.1)


class Telemetry:
    def __init__(self, robot, config):
        from motion_feedback import TimestampProgress
        self.robot,self.config = robot,config
        self.motion_clock,self.pose_clock = TimestampProgress(),TimestampProgress()

    def poll(self,now):
        from motion_feedback import pose_from_odom
        robot = self.robot
        connected = getattr(robot,'isConnected',None)
        if callable(connected):
            connected = connected()
        state = robot.getCurrentMotionState()
        mode_getter=getattr(robot,'getControlMode',None)
        control_mode=mode_getter() if callable(mode_getter) else None
        estop_getter=getattr(robot,'getHardEstop',None)
        hard_estop=estop_getter() if callable(estop_getter) else None
        state_ok = type(state) in (int,float) and int(state) == state
        motion_ok = self.motion_clock.update(robot.getMotionStateTimestamp(),now)
        pose_ok = self.pose_clock.update(robot.getOdometryTimestamp(),now)
        pose = pose_from_odom(robot.getLegOdom())
        lease = self.config['status_timeout_s']
        finished = time.monotonic()
        return dict(state=int(state) if state_ok else None,
                    control_mode=control_mode,hard_estop=hard_estop,
                    motion_stamp_ms=self.motion_clock.value,
                    odometry_age_s=self.pose_clock.age(finished),
                    motion_age_s=self.motion_clock.age(finished),
                    fresh=(connected is not False and (connected is None or type(connected) is bool) and
                           state_ok and motion_ok and not self.motion_clock.regressions and
                           self.motion_clock.fresh(finished,lease) and finished-now <= lease),
                    pose_fresh=bool(pose_ok and pose is not None and not self.pose_clock.regressions and
                                    self.pose_clock.fresh(finished,lease)),
                    pose=pose,pose_stamp_ms=self.pose_clock.value)


def run(config_path):
    config = load(config_path)
    dog_only = config.get('mode') == 'debug_detect_sit'
    approach_enabled=dog_only and config.get('dog_approach',{}).get('enabled',False)
    if approach_enabled:
        from .approach_config import validate
        validate(config['dog_approach'],config['motion_overrides'],config['debug'],for_motion=True)
    if not config['motion_overrides'].get('ROBOT_CONTROL_ENABLED',True):
        raise RuntimeError('ROBOT_CONTROL_ENABLED is False; movement is disabled')
    if not dog_only:
        check_firmware_configuration(config)
    sys.path.insert(0,str(ROOT/'navigation/navigation_stack'))
    from motion_only import load_backend
    backend = load_backend(config['robot_backend'], overrides=config['motion_overrides'])
    backend.config.SIT_ON_EXIT = False
    controller = worker = monitor = None
    progress=Progress(config.get('prompt_interval_s',2.))
    current_step='C板预检'
    handlers = {sig:signal.getsignal(sig) for sig in (signal.SIGINT,signal.SIGTERM)}
    def cancel(_sig,_frame):
        raise KeyboardInterrupt()
    for sig in handlers:
        signal.signal(sig,cancel)
    try:
        # Read-only arm preflight. No ARM, MOVE, reset or gripper command here.
        if not dog_only:
            wait_arm(config)
        else:
            say('机械狗单独调试','通过','不连接机械臂和夹爪；'+('相机发现即停、静止测距、里程计靠近后坐下' if approach_enabled else '仅RGB识别目标物后坐下'))
        current_step='机械狗连接'
        say(current_step,'开始','连接配置中的机械狗 IP')
        controller = backend.runtime.RobotController()
        controller.connect()
        say(current_step,'通过','SDK 连接已建立；状态数据仍需单独验证')
        monitor = Telemetry(controller.robot,config)
        if approach_enabled:
            from .approach_flow import ApproachMachine
            machine=ApproachMachine(config,time.monotonic())
        else:machine=DebugMachine(config,time.monotonic())
        worker = Worker(config,config_path,'preview',False)
        preview_ready = False
        last_vision = time.monotonic()
        last_phase = None
        completed = False
        candidate=None
        latest_measurement=None
        camera_frozen=False
        while machine.phase not in ('DONE','FAULT'):
            now = time.monotonic()
            target = False
            target_captured = None
            if worker:
                while worker.events:
                    event,received = worker.events.popleft()
                    if event.get('event') in ('ready','target','no_target','measurement','held'):
                        last_vision = received
                    if event.get('event') == 'ready':
                        preview_ready = True
                    if event.get('event') == 'target':
                        if approach_enabled:
                            proposed=event.get('observation')
                            if machine.valid_candidate(proposed,time.monotonic()):candidate=proposed
                            continue
                        captured = event.get('observation',{}).get('captured_monotonic',float('-inf'))
                        target = target or (machine.phase in ('WALK_READY','WALK') and captured > machine.since and
                                            0 <= now-captured <= config['trigger_max_age_s'])
                        if target:
                            target_captured = captured
                    if approach_enabled and event.get('event')=='measurement':
                        latest_measurement=event.get('observation')
                    if approach_enabled and event.get('event')=='held' and event.get('observation',{}).get('frozen') is True:
                        if machine.phase=='FREEZE_VISION' and received>=machine.since:camera_frozen=True
                    if event.get('event') == 'complete':
                        completed = event.get('state') == 'STANDBY' and event.get('fault') == 'NONE'
                    if event.get('event') == 'error':
                        raise RuntimeError('Vision/arm worker: '+str(event.get('error')))
            code = worker.process.poll() if worker else None
            if code is not None and worker is not None and not hasattr(worker,'exited_at'):
                worker.exited_at = now
            arm_done = completed and code == 0
            arm_failed = (machine.phase == 'GRASP' and code is not None and
                          (code != 0 or (not completed and now-worker.exited_at > .5)))
            closing = machine.phase == 'PREPARE'
            vision_alive = ((not preview_ready or now-last_vision <= config['vision_stall_timeout_s']) and
                            (code is None or closing or machine.phase == 'GRASP'))
            stop_latched=False
            if approach_enabled and machine.valid_candidate(candidate,time.monotonic()):
                if controller.robot.setVelocity(0.,0.,0.) is False:
                    raise RuntimeError('SDK rejected immediate candidate stop')
                machine.latch_candidate(candidate,time.monotonic(),{})
                candidate=None
                say('候选目标触发停车','开始','已立即下发零速度；取消本次10秒搜索计时，停稳后确认深度')
            if approach_enabled and machine.phase=='APPROACH' and not machine.forward_allowed(time.monotonic()):
                if controller.robot.setVelocity(0.,0.,0.) is False:
                    raise RuntimeError('SDK rejected approach pulse stop')
            # A validated detection zeroes velocity before any further SDK getters.
            if target and target_captured is not None and 0 <= time.monotonic()-target_captured <= config['trigger_max_age_s']:
                if controller.robot.setVelocity(0.,0.,0.) is False:
                    raise RuntimeError('SDK rejected immediate target stop')
                stop_latched=True
                say('目标物触发停车','开始','已立即下发零速度，随后验证停稳、释放并坐下')
            telemetry = monitor.poll(now)
            now = time.monotonic()
            target = stop_latched or bool(target and target_captured is not None and
                          0 <= now-target_captured <= config['trigger_max_age_s'])
            extra=dict(candidate=candidate,measurement=latest_measurement,vision_frozen=camera_frozen) if approach_enabled else {}
            actions = machine.tick(now,telemetry,preview_ready=preview_ready,vision_alive=vision_alive,
                                   target=target,preview_closed=closing and code is not None,
                                   arm_done=arm_done,arm_failed=arm_failed,**extra)
            current_step=machine.phase
            for action in actions:
                robot = controller.robot
                if action == 'stand':
                    result = robot.setStandUp()
                elif action == 'enable':
                    for call in (robot.setWalk,lambda:robot.setVelocityControlFlag(True),
                                 lambda:robot.setVelocity(0.,0.,0.)):
                        if call() is False:
                            raise RuntimeError('SDK refused walking activation')
                    controller.velocity_enabled = True
                    result = True
                elif action == 'forward':
                    result = robot.setVelocity(config['debug']['forward_sdk_command'],0.,0.)
                elif action == 'approach_forward':
                    if not machine.forward_allowed(time.monotonic()):
                        result=robot.setVelocity(0.,0.,0.)
                        machine.brake(time.monotonic(),'odometry/pulse permission expired before command; zero now')
                    else:result=robot.setVelocity(config['dog_approach']['advance_speed_mps'],0.,0.)
                elif action == 'zero':
                    result = robot.setVelocity(0.,0.,0.) if controller.velocity_enabled else True
                elif action == 'release':
                    result = robot.setVelocityControlFlag(False)
                    controller.velocity_enabled = False
                elif action == 'sit':
                    result = robot.setSitDown()
                elif action == 'close_preview':
                    worker.stop()
                    result = True
                elif action == 'start_arm':
                    if dog_only:raise RuntimeError('Dog-only prohibits arm')
                    worker.close()
                    worker = Worker(config,config_path,'cycle',True)
                    result = True
                elif action == 'cancel_worker':
                    if worker:
                        worker.stop()
                    result = True
                else:
                    raise RuntimeError('Unknown debug action: '+action)
                if result is False:
                    raise RuntimeError('SDK rejected '+action)
            if worker:
                extra=dict(reference=machine.reference,motion_progress=machine.progress(now,telemetry)) if approach_enabled else {}
                worker.heartbeat(machine.phase not in ('FAULT','DONE'), phase=machine.phase,**extra)
            if last_phase != machine.phase:
                print(json.dumps(dict(phase=machine.phase,reason=machine.reason),ensure_ascii=False),flush=True)
                if approach_enabled and machine.phase=='FINAL_STOP' and machine.final_cause=='confirmation_failed':
                    detail=machine.progress(now,telemetry).get('confirmation') or {}
                    say('未执行靠近','诊断','；'.join(detail.get('blockers',[])) or str(machine.reason))
                    from .depth_diagnostics import depth_line
                    say('最后测距数据','诊断',depth_line(dict(machine.latest_measurement or {},phase='PRECISION',
                        batch_required_samples=config['dog_approach']['depth_batch_size'])))
                last_phase = machine.phase
            progress.update(machine.phase,machine.reason,now,telemetry,preview_ready)
            time.sleep(config['tick_s'])
        if dog_only and worker and machine.phase=='DONE':
            worker.stop()  # End the vision lease before the longer SDK cleanup.
        if approach_enabled:
            from .depth_diagnostics import save_report
            try:say('测距诊断记录','保存',str(save_report(config,machine,telemetry,time.monotonic())))
            except (OSError,ValueError,TypeError) as exc:say('测距诊断记录','提示','保存失败：'+str(exc))
        if machine.phase == 'FAULT':
            raise RuntimeError(machine.reason)
        print('流程结束：已确认趴下完成(state=0)；原因='+str(machine.outcome)+'；未启动机械臂。',flush=True)
        return 0
    except KeyboardInterrupt:
        say(current_step,'中止','用户取消，正在停车和退出清理；机械狗单独调试模式随后释放控制并请求坐下')
        raise
    except Exception as exc:
        say(current_step,'失败',str(exc))
        raise
    finally:
        for sig in handlers:signal.signal(sig,signal.SIG_IGN)
        try:
            if controller and controller.robot:
                try:
                    if dog_only:
                        from .dog_shutdown import stop_release_sit
                        stop_release_sit(controller,config,monitor)
                    else:
                        if controller.velocity_enabled:controller.stop(backend.config.STOP_COMMAND_REPEAT)
                        controller.robot.setVelocityControlFlag(False)
                        controller.velocity_enabled=False
                finally:
                    try:
                        controller.robot.disconnect()
                        say('控制连接退出','完成','SDK连接已断开；请现场确认手柄恢复，关闭速度标志本身不代表控制权已交接')
                    finally:
                        if worker:worker.close()
            elif worker:worker.close()
        finally:
            for sig,handler in handlers.items():signal.signal(sig,handler)
