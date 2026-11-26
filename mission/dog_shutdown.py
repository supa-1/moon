"""Bounded best-effort zero, release, sit, fresh telemetry confirmation."""
import time
from .messages import say

def stop_release_sit(controller,config,monitor):
    robot=controller.robot
    say('退出停车','开始','发送零速度，然后释放速度控制并请求坐下')
    errors=[]
    for _ in range(config['debug'].get('exit_stop_repeat',30)):
        try:
            if robot.setVelocity(0.,0.,0.) is False:errors.append('zero refused')
        except Exception as exc:errors.append(str(exc))
        time.sleep(config['debug'].get('exit_stop_interval_s',.02))
    released=False
    for _ in range(config['release_repeat']):
        try:released=(robot.setVelocityControlFlag(False) is not False) or released
        except Exception as exc:errors.append(str(exc))
        time.sleep(config['release_interval_s'])
    controller.velocity_enabled=False
    time.sleep(config['release_settle_s'])
    if not released:
        say('退出坐下','失败','释放请求均失败，请用手柄接管停车/坐下')
        return False
    say('退出坐下','开始','释放请求已发送，等待坐姿反馈；SDK调用成功不等于已完成物理交接')
    deadline=time.monotonic()+config['debug']['sit_timeout_s'];last=float('-inf')
    while time.monotonic()<deadline:
        now=time.monotonic()
        f={}
        if monitor:
            try:
                f=monitor.poll(now)
            except Exception as exc:
                errors.append('feedback: '+str(exc))
        if f.get('hard_estop')==1:
            say('退出坐下','中止','硬急停处于按下状态，不请求姿态动作；即将断开SDK')
            return False
        if f.get('fresh') and f.get('state')==config['debug']['sitting_state']:
            say('退出坐下','通过','收到新鲜趴下完成反馈(state=0)'+('；此前SDK错误：'+';'.join(errors[-3:]) if errors else ''))
            return True
        # A failed odometry getter must not skip the best-effort sit request.
        try:
            estop=getattr(robot,'getHardEstop',None)
            if callable(estop) and estop()==1:
                say('退出坐下','中止','硬急停处于按下状态')
                return False
            if f.get('state') != 3 and now-last>=config['debug']['posture_request_interval_s']:
                last=now
                if robot.setSitDown() is False:errors.append('sit refused')
        except Exception as exc:errors.append(str(exc))
        time.sleep(config['tick_s'])
    say('退出坐下','失败','未确认坐姿，请用手柄接管；'+';'.join(errors[-3:]))
    return False
