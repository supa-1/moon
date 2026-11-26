#!/usr/bin/env python3
"""机械臂四条A6初始化 -> 额外等待10秒 -> 机械狗起立 -> 雷达导航。无视觉。"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from arm_wire import Frame, StreamDecoder, encode
from mission.config import master, export_navigation, absolute

ROOT = Path(__file__).resolve().parent


def say(message):
    print(time.strftime('[%H:%M:%S] ') + message, flush=True)


class Arm:
    def __init__(self, config, serial_instance=None):
        self.config = config
        if serial_instance is None:
            import serial
            from serial.tools import list_ports
            port = config['port']
            if not port:
                ports = [p.device for p in list_ports.comports() if p.vid == 0x0483 and p.pid == 0x5740]
                if len(ports) != 1:
                    raise RuntimeError('未找到唯一C板，请在robot_config.py的ARM.port填写/dev/ttyACM0或实际串口')
                port = ports[0]
            serial_instance = serial.Serial(port, config['baudrate'], timeout=.03, write_timeout=.3)
        self.serial = serial_instance
        self.decoder = StreamDecoder()
        self.seq = 0
        self.active = False
        self.checked = False
        self.last_rx = time.monotonic()

    def send(self, kind):
        self.seq += 1
        packet = encode(Frame(self.seq, kind))
        if self.serial.write(packet) != len(packet):
            raise RuntimeError('C板USB写入不完整')
        return self.seq

    def read(self):
        frames = self.decoder.feed(self.serial.read(256))
        if self.decoder.rejected:
            raise RuntimeError('C板USB校验失败')
        if frames:
            self.last_rx = time.monotonic()
        for frame in frames:
            if frame.kind == 'CANSTAT' and len(frame.fields) == 6:
                try:
                    bus, hal, esr, tsr, events, rx = map(int, frame.fields)
                    say('CAN%d: ESR=0x%08X HAL=0x%08X TEC=%d REC=%d warning=%d passive=%d bus_off=%d events=%d rx=%d TSR=0x%08X' %
                        (bus, esr, hal, (esr>>16)&255, (esr>>24)&255, esr&1, (esr>>1)&1, (esr>>2)&1, events, rx, tsr))
                except ValueError:
                    say('CANSTAT: '+repr(frame.fields))
        return frames

    def request(self, kind, terminal):
        seq = self.send(kind)
        deadline = time.monotonic() + self.config['request_timeout_s']
        while time.monotonic() < deadline:
            for frame in self.read():
                if frame.seq == seq and frame.kind == 'ERR':
                    raise RuntimeError('C板错误: ' + ','.join(frame.fields))
                if frame.seq == seq and frame.kind == terminal:
                    return frame
        raise RuntimeError('C板查询超时: ' + kind)

    def hello(self):
        info = self.request('HELLO', 'INFO')
        if len(info.fields) != 4 or tuple(info.fields[:3]) not in self.config['firmware_profiles']:
            raise RuntimeError('C板不是匹配的四条A6固件: ' + ','.join(info.fields))
        self.seq = max(self.seq, int(info.fields[3]))
        self.checked = True

    def initialize(self):
        self.hello()
        self.rearm()
        self.request('STATUS', 'DETAIL')
        self.action('INIT', 'COMMANDS_SENT_POSITION_UNVERIFIED')

    def park(self):
        if not self.checked:
            raise RuntimeError('尚未核对C板，无法收纳')
        self.action('PARK', 'PARK_SENT_POSITION_UNVERIFIED')

    def action(self, command, expected_done):
        self.active = True
        # A new action needs its own response window. The C board is quiet
        # throughout navigation and while the dog lies down.
        self.last_rx = time.monotonic()
        sequence = self.send(command)
        deadline = time.monotonic() + self.config['init_timeout_s']
        heartbeat = 0.
        status_at = 0.
        while time.monotonic() < deadline:
            now = time.monotonic()
            if now - self.last_rx > self.config['receive_timeout_s']:
                raise RuntimeError('%s时C板通信中断' % command)
            if now >= heartbeat:
                self.send('HEARTBEAT')
                heartbeat = now + self.config['heartbeat_s']
            if now >= status_at:
                self.send('STATUS')
                status_at = now + self.config['status_poll_s']
            for frame in self.read():
                if frame.kind == 'ERR':
                    raise RuntimeError('C板错误: ' + ','.join(frame.fields))
                if frame.seq == sequence and frame.kind == 'DONE':
                    if frame.fields != (expected_done,):
                        raise RuntimeError('未知初始化完成回复: ' + repr(frame.fields))
                    self.active = False
                    return
        raise RuntimeError('等待C板发完初始化指令超时')

    def rearm(self):
        if not self.checked:
            return
        frame = self.request('REARM', 'ACK')
        if frame.fields != ('READY_HOLD_PRESERVED',):
            raise RuntimeError('C板未确认保持电机状态并恢复就绪')
        self.active = False
        say('C板已恢复IDLE；仅清理运行状态，不发送停止/卸力指令')

    def abort(self):
        if self.active:
            self.request('STOP', 'ACK')
            self.active = False

    def finish(self):
        # Only failed/incomplete actions receive STOP. Normal completion must
        # retain holding torque and only clear the C-board state.
        self.abort()
        self.rearm()

    def close(self):
        try:
            if self.active:
                self.send('STOP')
        finally:
            self.serial.close()


def sequence(initialize, wait, stand, navigate, settle_s):
    say('阶段1：C板执行机械臂初始化 J2 → J3 → J4 → J1')
    initialize()
    say('四条指令已发送；额外等待 %.1f 秒复位（无编码器到位验证）' % settle_s)
    wait(settle_s)
    say('阶段2：机械臂等待结束，开始机械狗初始化及起立')
    stand()
    say('阶段3：已收到机械狗状态6，启动雷达、定位及导航')
    navigate()


def exit_sequence(sit, park, wait, rearm, park_s):
    if not sit():
        say('未确认机械狗state=0，不执行机械臂收纳')
        return False
    say('机械狗已趴下，机械臂按 J1 → J4 → J3 → J2 收纳')
    park()
    say('收纳指令已发送，额外等待 %.1f 秒；未验证编码器到位' % park_s)
    wait(park_s)
    rearm()
    say('收纳等待结束，C板已恢复就绪，下次无需按RESET')
    return True


def stop_child(child, timeout):
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGINT)
        child.wait(timeout=timeout)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run(config):
    from mission.launcher import clean_env
    stack = ROOT/'navigation/navigation_stack'
    generated = export_navigation()
    env = clean_env()
    env.update(NAVI_PARAMS_FILE=str(generated/('continuous_'+config.NAVIGATION['mode']+'.yaml')),
               NAVI_RUNTIME_BUDGET_FILE=str(generated/'runtime_budget.json'),
               NAVI_FASTLIO_CONFIG=str(generated/'fastlio.yaml'))
    if (config.STARTUP['build_navigation_if_missing'] and
            not (stack/'navigation/install/local_setup.bash').is_file()):
        say('首次运行：编译本目录导航Python工作空间；此时不连接机械臂或机械狗')
        subprocess.run(['bash', str(stack/'navigation/build.sh')], cwd=ROOT, env=env, check=True)
    children = []
    arm = None
    def spawn(command, environment):
        child = subprocess.Popen(command, cwd=ROOT, env=environment, start_new_session=True)
        children.append(child)
        return child
    with tempfile.TemporaryDirectory(prefix='bpx_arm_nav_') as temporary:
        ready = Path(temporary)/'stand_ready.json'
        seated = Path(temporary)/'sit_complete.json'
        def initialize():
            nonlocal arm
            arm = Arm(config.ARM)
            arm.initialize()
        def stand():
            child = spawn([sys.executable, '-u', str(stack/'motion_only.py'), '--execute',
                           '--controller-dir', absolute(config.PATHS['robot_backend']),
                           '--feedback-odometry', config.STARTUP['feedback_odometry'],
                           '--shutdown-result-file', str(seated),
                           '--stand-ready-file', str(ready)], dict(os.environ))
            deadline = time.monotonic() + config.STARTUP['stand_timeout_s']
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError('机械狗初始化进程退出: %s' % child.returncode)
                if ready.is_file():
                    try:
                        if json.loads(ready.read_text())['motion_state'] == 6:
                            return
                    except (ValueError, KeyError):
                        pass
                time.sleep(config.STARTUP['poll_s'])
            raise RuntimeError('机械狗起立超时，不启动导航')
        def navigate():
            for child in children:
                if child.poll() is not None:
                    raise RuntimeError('起立后运动主控已退出，不启动导航')
            spawn(['bash', str(stack/'start_stack.sh'), 'mode:='+config.NAVIGATION['mode']], env)
            while True:
                for child in children:
                    if child.poll() is not None:
                        raise RuntimeError('运行组件退出: %s' % child.returncode)
                time.sleep(config.STARTUP['poll_s'])
        try:
            sequence(initialize, time.sleep, stand, navigate, config.ARM['settle_s'])
        finally:
            say('开始退出：先确认机械狗趴下，再收纳机械臂，请等待清理完成')
            saved_handlers = {sig: signal.signal(sig, lambda *_: say('正在退出清理，请等待完成'))
                              for sig in (signal.SIGINT, signal.SIGTERM)}
            sit_confirmed = False
            def sit():
                nonlocal sit_confirmed
                if sit_confirmed:
                    return True
                if children:
                    stop_child(children[0], config.STARTUP['shutdown_timeout_s'])
                if seated.is_file():
                    try:
                        if json.loads(seated.read_text()).get('confirmed_state0') is True:
                            sit_confirmed = True
                            return True
                    except ValueError:
                        pass
                say('退出坐下：使用独立坐下请求确认state=0')
                try:
                    result = subprocess.run([sys.executable, '-u', str(ROOT/'dog_shutdown.py')], cwd=ROOT,
                                            timeout=config.SHUTDOWN['fallback_timeout_s'])
                    sit_confirmed = result.returncode == 0
                    return sit_confirmed
                except Exception as error:
                    say('未确认机械狗趴下，请用遥控器接管: '+str(error))
                    return False
            try:
                if arm is not None and arm.checked:
                    if arm.active:
                        arm.abort()
                        sit()
                        say('机械臂位置动作被中断，已请求停止；本次不继续自动收纳')
                    else:
                        exit_sequence(sit, arm.park, time.sleep, arm.rearm, config.ARM['park_settle_s'])
                else:
                    sit()
            except Exception as error:
                say('退出收纳未完成: '+str(error))
                # Even a C-board failure must not bypass the dog stop/sit path.
                sit()
            finally:
                if arm is not None:
                    try:
                        arm.finish()
                    except Exception as error:
                        say('C板恢复就绪失败: '+str(error))
                    finally:
                        try:
                            arm.close()
                        except Exception as error:
                            say('关闭机械臂连接失败: '+str(error))
                for child in children:
                    stop_child(child, config.STARTUP['shutdown_timeout_s'])
                for sig, handler in saved_handlers.items():
                    signal.signal(sig, handler)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=['run','check','simulate','interpreter','can-check'], default='run')
    args = parser.parse_args()
    config = master()
    if args.action == 'interpreter':
        print(Path(config.PATHS['python']).expanduser())
        return 0
    if args.action == 'check':
        export_navigation()
        say('配置已读取，导航配置已生成；未连接硬件。ARM额外等待=%s秒' % config.ARM['settle_s'])
        return 0
    if args.action == 'can-check':
        arm = Arm(config.ARM)
        try:
            arm.hello()
            arm.request('STATUS','DETAIL')
            arm.request('CANSTAT','DONE')
            say('只读CAN检查完成，未发送电机位置或停止指令')
        finally:
            arm.close()
        return 0
    if args.action == 'simulate':
        sequence(lambda: say('[模拟] C板DONE'), lambda s: say('[模拟] 等待%s秒'%s),
                 lambda: say('[模拟] 状态6'), lambda: say('[模拟] 导航启动'), config.ARM['settle_s'])
        exit_sequence(lambda: (say('[模拟] 机械狗state=0') or True),
                      lambda: say('[模拟] J1 → J4 → J3 → J2 指令已发送'),
                      lambda s: say('[模拟] 等待%s秒'%s), lambda: say('[模拟] C板IDLE'),
                      config.ARM['park_settle_s'])
        return 0
    if sys.platform != 'linux':
        raise RuntimeError('实机运行请使用Jetson；本机可运行check或simulate')
    def terminate(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        run(config)
    except KeyboardInterrupt:
        say('总程序已退出')
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        say('总程序停止: ' + str(error))
        raise SystemExit(1)
