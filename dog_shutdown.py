"""Request zero velocity, release velocity control, then wait for lying state 0."""
import sys
import time
from pathlib import Path
from mission.config import master


def sit_and_wait(robot, settings, stopping=lambda: False):
    if robot is None:
        return False
    for _ in range(settings['zero_repeat']):
        try:
            robot.setVelocity(0., 0., 0.)
        except Exception:
            pass
        time.sleep(settings['zero_interval_s'])
    try:
        robot.setVelocityControlFlag(False)
    except Exception:
        pass
    deadline = time.monotonic() + settings['sit_timeout_s']
    while time.monotonic() < deadline and not stopping():
        try:
            state = robot.getCurrentMotionState()
            if state is not None and int(state) == 0:
                print('[退出坐下] 已收到趴下完成反馈 state=0', flush=True)
                return True
            robot.setSitDown()
        except Exception as exc:
            print('[退出坐下] 请求/反馈失败: '+str(exc), flush=True)
        time.sleep(settings['sit_interval_s'])
    print('[退出坐下] 未确认state=0，请用遥控器接管', flush=True)
    return False


def main():
    from mission.sdk110 import load_sdk
    config = master()
    robot = load_sdk().MotionLevelControl()
    try:
        robot.setRobotIp(config.MOTION['ROBOT_IP'])
        robot.setTcpLocalPort(0)
        robot.setRobotStateUploadRate(config.MOTION['COMMAND_RATE_HZ'])
        robot.setMotionCommandRate(config.MOTION['COMMAND_RATE_HZ'])
        if not robot.connect():
            raise RuntimeError('坐下连接失败')
        deadline = time.monotonic()+config.SHUTDOWN['connect_timeout_s']
        while not robot.isConnected():
            if time.monotonic() >= deadline:
                raise RuntimeError('坐下连接超时')
            time.sleep(.05)
        return 0 if sit_and_wait(robot, config.SHUTDOWN) else 1
    finally:
        robot.disconnect()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        print('[退出坐下] '+str(exc)+'；请用遥控器接管', flush=True)
        sys.exit(1)
