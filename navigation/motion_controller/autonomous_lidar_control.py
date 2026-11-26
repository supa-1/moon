#!/usr/bin/env python3
"""One-command MID-360 navigation and direct BPX Python SDK control."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time

import autonomy_config as cfg

PROJECT_DIR = Path(__file__).resolve().parent
LOG_DIR = PROJECT_DIR / "logs"


def clean_ros_environment():
    env = dict(os.environ)
    # Each child sources its declared underlay/overlay from a clean base.
    # Keep ROS_DOMAIN_ID, RMW_IMPLEMENTATION and DDS/network settings intact.
    for name in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_PROMPT_MODIFIER",
                 "CONDA_PYTHON_EXE", "CONDA_EXE", "CONDA_SHLVL", "_CE_CONDA", "_CE_M",
                 "VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH",
                 "LD_PRELOAD", "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH",
                 "COLCON_PREFIX_PATH", "ROS_PACKAGE_PATH", "PKG_CONFIG_PATH",
                 "ROS_VERSION", "ROS_DISTRO", "ROS_PYTHON_VERSION"):
        env.pop(name, None)
    for name in tuple(env):
        if name.startswith("CONDA_PREFIX_"):
            env.pop(name, None)
    env["PATH"] = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    env["PYTHONNOUSERSITE"] = "1"
    env["COLCON_PYTHON_EXECUTABLE"] = "/usr/bin/python3"
    return env


def load_plain_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载配置：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inverse_mount(xyz, rpy_deg):
    roll, pitch, yaw = (math.radians(float(v)) for v in rpy_deg)
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                               math.sin(pitch), math.cos(yaw), math.sin(yaw))
    rotation = ((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
                (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr),
                (-sp, cp*sr, cp*cr))
    translation = tuple(-sum(rotation[r][c] * float(xyz[r]) for r in range(3))
                        for c in range(3))
    cr, sr, cp, sp, cy, sy = (math.cos(roll/2), math.sin(roll/2), math.cos(pitch/2),
                               math.sin(pitch/2), math.cos(yaw/2), math.sin(yaw/2))
    quaternion = (-(sr*cp*cy-cr*sp*sy), -(cr*sp*cy+sr*cp*sy),
                  -(cr*cp*sy-sr*sp*cy), cr*cp*cy+sr*sp*sy)
    return translation, quaternion


class ManagedProcess:
    def __init__(self, name, command, env, cwd):
        self.name = name
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log_path = LOG_DIR / f"{name}.log"
        self.log_file = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(command, cwd=str(cwd), env=env,
            stdout=self.log_file, stderr=subprocess.STDOUT, start_new_session=True, text=True)
        print(f"[{name}] 已启动，PID={self.process.pid}，日志={self.log_path}", flush=True)

    def ensure_running(self):
        code = self.process.poll()
        if code is not None:
            raise RuntimeError(f"{self.name} 已退出，exit={code}；查看 {self.log_path}")

    def stop(self):
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        self.log_file.close()


class FastlioConstraintGuard:
    """Latch when FAST-LIO repeatedly reports that no scan constraint was usable."""

    MARKER = "No Effective Points!"

    def __init__(self, log_path, limit):
        self.log_path = Path(log_path)
        self.limit = int(limit)
        if self.limit < 1:
            raise ValueError("FASTLIO_NO_EFFECTIVE_POINTS_LIMIT 必须大于0")
        self.offset = 0
        self.partial = ""
        self.count = 0
        self.latched = False

    def ensure_healthy(self):
        if self.latched:
            raise RuntimeError("FAST-LIO点云匹配已失效，运动控制保持锁止")
        try:
            with self.log_path.open("r", encoding="utf-8", errors="replace") as stream:
                stream.seek(self.offset)
                text = self.partial + stream.read()
                self.offset = stream.tell()
        except FileNotFoundError:
            return
        lines = text.splitlines(keepends=True)
        self.partial = ""
        if lines and not lines[-1].endswith(("\n", "\r")):
            self.partial = lines.pop()
        for line in lines:
            if self.MARKER in line:
                self.count += 1
                if self.count >= self.limit:
                    self.latched = True
                    raise RuntimeError(
                        f"FAST-LIO连续无法获得有效点云匹配（已检测到{self.count}次）；"
                        "为防止定位发散，已锁止机械狗运动")


def shell_process(name, script, env, cwd):
    return ManagedProcess(name, ["/bin/bash", "--noprofile", "--norc", "-c", script], env, cwd)


class RobotController:
    def __init__(self):
        # Installed wheel only; legacy sdk_root must not shadow 1.0.10.
        sys.path.insert(0,str(PROJECT_DIR.parents[1]))
        from mission.sdk110 import load_sdk
        self.sdk = load_sdk()
        print('[BPX SDK] version=%s; package=%s' % (self.sdk.__version__,self.sdk.__file__),flush=True)
        self.robot = None
        self.velocity_enabled = False

    def connect(self):
        deadline, last_error = time.monotonic() + cfg.ROBOT_CONNECT_TIMEOUT_S, ""
        while time.monotonic() < deadline:
            robot = self.sdk.MotionLevelControl()
            try:
                robot.setRobotIp(cfg.ROBOT_IP)
                robot.setTcpLocalPort(0)
                robot.setRobotStateUploadRate(cfg.COMMAND_RATE_HZ)
                robot.setMotionCommandRate(cfg.COMMAND_RATE_HZ)
                requested=robot.connect()
                while requested and not robot.isConnected() and time.monotonic()<deadline:
                    time.sleep(.05)
                if requested and robot.isConnected():
                    self.robot = robot
                    print(f"[BPX] 已连接 {cfg.ROBOT_IP}", flush=True)
                    return
                last_error = "connect 返回 False"
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            try:
                robot.disconnect()
            except Exception:
                pass
            time.sleep(1)
        raise RuntimeError(f"连接机械狗超时：{last_error}")

    def stand_and_enable(self):
        if self.robot is None:
            raise RuntimeError("机械狗尚未连接")
        if cfg.AUTO_STAND:
            deadline = time.monotonic() + cfg.STAND_TIMEOUT_S
            while time.monotonic() < deadline:
                state = self.robot.getCurrentMotionState()
                if state is not None and int(state) == 6:
                    break
                if self.robot.setStandUp() is False:
                    raise RuntimeError("BPX拒绝起立指令")
                time.sleep(0.2)
            else:
                raise RuntimeError("起立超时，未进入 motion_state=6")
        self.robot.setWalk()
        self.robot.setVelocityControlFlag(True)
        if self.robot.setVelocity(0.0, 0.0, 0.0) is False:
            raise RuntimeError('SDK refused zero velocity during activation')
        self.velocity_enabled = True
        print("[BPX] 已起立并启用速度控制", flush=True)

    def send(self, forward, yaw):
        if self.robot is not None and self.velocity_enabled:
            if self.robot.setVelocity(float(forward), 0.0, float(yaw)) is False:
                raise RuntimeError("BPX setVelocity 返回 False")

    def stop(self, repeat=20):
        if self.robot is None:
            return
        for _ in range(repeat):
            try:
                self.robot.setVelocity(0.0, 0.0, 0.0)
            except Exception:
                break
            time.sleep(0.02)

    def shutdown(self):
        if self.robot is None:
            return
        self.stop(cfg.STOP_COMMAND_REPEAT)
        release_sent = False
        for _ in range(cfg.RELEASE_CONTROL_REPEAT):
            try:
                result = self.robot.setVelocityControlFlag(False)
                release_sent = result is not False or release_sent
            except Exception:
                pass
            time.sleep(cfg.RELEASE_CONTROL_INTERVAL_S)
        self.velocity_enabled = False
        time.sleep(cfg.RELEASE_CONTROL_SETTLE_S)
        if not release_sent:
            print("[BPX] 警告：SDK 未确认速度控制权释放；请用手柄切换运动模式或重启机械狗", flush=True)
        if cfg.SIT_ON_EXIT:
            for _ in range(20):
                try:
                    self.robot.setSitDown()
                except Exception:
                    break
                time.sleep(0.2)
        try:
            self.robot.disconnect()
        except Exception:
            pass
        self.robot, self.velocity_enabled = None, False
        print("[BPX] 已停车并释放连接", flush=True)


def scaled_command(value, physical_limit, sdk_min, sdk_max):
    if getattr(cfg,'SDK_VELOCITY_SI',False):
        return math.copysign(min(abs(float(value)),physical_limit,sdk_max),value)
    if value == 0.0:
        return 0.0
    ratio = min(1.0, abs(float(value)) / physical_limit)
    return math.copysign(sdk_min + ratio * (sdk_max - sdk_min), value)


def parse_intent(payload, received_wall):
    data = json.loads(payload.decode("utf-8"))
    if data.get("schema") != "navi-intent-v1" or data.get("frame_id") != "base_link":
        raise ValueError("unexpected_schema_or_frame")
    if not data.get("valid") or data.get("paused"):
        raise ValueError(str(data.get("reason", "intent_invalid")))
    stamp = float(data["stamp_s"])
    if stamp > received_wall + 0.05 or received_wall - stamp > cfg.INTENT_STAMP_TIMEOUT_S:
        raise ValueError("intent_stamp_stale")
    vx, vy, wz = float(data["vx_mps"]), float(data["vy_mps"]), float(data["wz_rps"])
    if not all(math.isfinite(v) for v in (vx, vy, wz)):
        raise ValueError("nonfinite_velocity")
    if (vx < -cfg.NAV_MAX_REVERSE_VX_MPS - 1e-6 or
            vx > cfg.NAV_MAX_VX_MPS + 1e-6 or abs(vy) > 1e-6):
        raise ValueError("unsupported_linear_velocity")
    if abs(wz) > cfg.NAV_MAX_WZ_RPS + 1e-6:
        raise ValueError("yaw_velocity_out_of_range")
    return vx, wz, str(data.get("reason", ""))


def start_ros_stack(*, enable_rviz=None):
    ws = cfg.ROS_WORKSPACE.resolve()
    nav_ws = cfg.NAVIGATION_WORKSPACE.resolve()
    if not (ws / "install/setup.bash").is_file():
        raise RuntimeError(f"ROS工作区未编译：{ws}")
    if not (nav_ws / "install/local_setup.bash").is_file():
        raise RuntimeError(
            f"新版导航工作区未编译：{nav_ws}；请先执行 bash build_navigation.sh")
    if not cfg.NAVIGATION_PARAMS_FILE.is_file():
        raise RuntimeError(f"找不到新版导航参数：{cfg.NAVIGATION_PARAMS_FILE}")
    system_path = ws / "src/bpx_step_control/config/system_config.py"
    system = load_plain_module(system_path, "autonomy_system_config")
    if not bool(system.LIDAR_MOUNT_CONFIRMED):
        raise RuntimeError("LIDAR_MOUNT_CONFIRMED 不是 True")
    translation, quaternion = inverse_mount(system.LIDAR_MOUNT_XYZ_M, system.LIDAR_MOUNT_RPY_DEG)
    env, processes = clean_ros_environment(), []
    fastlio_config = cfg.FASTLIO_CONFIG_FILE.resolve()
    if not fastlio_config.is_file():
        raise RuntimeError(f"缺少本项目 FAST-LIO 配置：{fastlio_config}")
    env["NAVI_FASTLIO_CONFIG"] = str(fastlio_config)
    try:
        processes.append(ManagedProcess("livox", ["/bin/bash", str(ws / "run_livox.sh")], env, ws))
        time.sleep(cfg.LIVOX_STARTUP_WAIT_S); processes[-1].ensure_running()
        rviz_enabled = cfg.ENABLE_RVIZ if enable_rviz is None else bool(enable_rviz)
        processes.append(ManagedProcess("fastlio", ["/bin/bash", str(ws / "run_fastlio.sh"),
            f"rviz:={str(rviz_enabled).lower()}"], env, ws))
        time.sleep(cfg.FASTLIO_STARTUP_WAIT_S); processes[-1].ensure_running()
        args = {"params_file": cfg.NAVIGATION_PARAMS_FILE, "cloud_topic": system.CLOUD_TOPIC,
            "mode": cfg.NAVIGATION_TASK_MODE,
            "publish_odom_alias": str(bool(system.PUBLISH_ODOM_ALIAS)).lower(),
            "publish_mount_tf": str(bool(system.PUBLISH_MOUNT_TF)).lower(),
            "mount_x": translation[0], "mount_y": translation[1], "mount_z": translation[2],
            "mount_qx": quaternion[0], "mount_qy": quaternion[1],
            "mount_qz": quaternion[2], "mount_qw": quaternion[3], "use_sim_time": "false"}
        launch_args = " ".join(f"{k}:={shlex.quote(str(v))}" for k, v in args.items())
        prefix = ("source /opt/ros/humble/setup.bash && "
                  f"source {shlex.quote(str(nav_ws / 'install/local_setup.bash'))} && ")
        processes.append(shell_process("navigation", prefix +
            f"exec ros2 launch navi_intent_ros {shlex.quote(cfg.NAVIGATION_LAUNCH_FILE)} " +
            launch_args, env, nav_ws))
        time.sleep(cfg.NAVIGATION_STARTUP_WAIT_S); processes[-1].ensure_running()
        processes.append(shell_process("intent_relay", prefix +
            f"exec /usr/bin/python3 {shlex.quote(str(PROJECT_DIR / 'intent_relay.py'))}", env, PROJECT_DIR))
        time.sleep(1); processes[-1].ensure_running()
        return processes
    except Exception:
        for process in reversed(processes):
            process.stop()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observe-only", action="store_true",
                        help="只启动雷达、FAST-LIO、导航和意图接收，不导入或调用 BPX SDK")
    parser.add_argument("--no-rviz", action="store_true",
                        help="本次运行向 FAST-LIO 启动脚本传入 rviz:=false")
    options = parser.parse_args(argv)
    control_enabled = bool(cfg.ROBOT_CONTROL_ENABLED) and not options.observe_only
    stopped = False
    def request_stop(signum, _frame):
        nonlocal stopped
        print(f"\n收到信号 {signum}，安全停车……", flush=True)
        stopped = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    processes, robot, fastlio_guard = [], None, None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((cfg.INTENT_HOST, cfg.INTENT_PORT)); sock.settimeout(0.05)
    last_payload, last_receipt, valid_frames, last_reason = None, 0.0, 0, ""
    try:
        if control_enabled:
            robot = RobotController()
        else:
            print("[只观察] 不导入 BPX SDK，不连接、不起立、不发送机器人指令。", flush=True)
        print("启动 ROS雷达与纯导航……", flush=True)
        processes = start_ros_stack(enable_rviz=False if options.no_rviz else None)
        if robot is not None:
            fastlio_process = next(process for process in processes if process.name == "fastlio")
            fastlio_guard = FastlioConstraintGuard(
                fastlio_process.log_path, cfg.FASTLIO_NO_EFFECTIVE_POINTS_LIMIT)
            robot.connect()
            deadline = time.monotonic() + cfg.INTENT_STARTUP_TIMEOUT_S
            print("等待稳定的有效导航意图……", flush=True)
            while not stopped and valid_frames < cfg.REQUIRED_VALID_FRAMES:
                for process in processes: process.ensure_running()
                fastlio_guard.ensure_healthy()
                try:
                    payload, _ = sock.recvfrom(65507); parse_intent(payload, time.time())
                    valid_frames += 1; last_payload, last_receipt = payload, time.monotonic()
                except socket.timeout:
                    pass
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    valid_frames, last_reason = 0, str(exc)
                if time.monotonic() > deadline:
                    raise RuntimeError(f"等待有效导航超时：{last_reason}")
            if stopped: return 0
            robot.stand_and_enable()
            print("自主导航已开始；无需后续操作。", flush=True)
        else:
            print("[只观察] 持续接收导航意图；缺失或无效意图不会触发启动超时退出。"
                  "只显示换算值，不会发送机器人指令。", flush=True)
        sock.setblocking(False)
        interval, next_send = 1.0 / cfg.COMMAND_RATE_HZ, time.monotonic()
        while not stopped:
            for process in processes: process.ensure_running()
            if fastlio_guard is not None:
                fastlio_guard.ensure_healthy()
            try:
                while True:
                    last_payload, _ = sock.recvfrom(65507); last_receipt = time.monotonic()
            except BlockingIOError:
                pass
            now = time.monotonic()
            if last_payload is None or now - last_receipt > cfg.INTENT_RECEIPT_TIMEOUT_S:
                forward = yaw = 0.0; reason = "intent_receipt_timeout"
            else:
                try:
                    vx, wz, reason = parse_intent(last_payload, time.time())
                    linear_limit = (cfg.NAV_MAX_REVERSE_VX_MPS
                                    if vx < 0.0 else cfg.NAV_MAX_VX_MPS)
                    forward = scaled_command(vx, linear_limit,
                        cfg.BPX_MIN_VX_COMMAND, cfg.BPX_MAX_VX_COMMAND)
                    yaw = scaled_command(wz, cfg.NAV_MAX_WZ_RPS,
                        cfg.BPX_MIN_WZ_COMMAND, cfg.BPX_MAX_WZ_COMMAND)
                    if cfg.TURN_FIRST and abs(wz) > cfg.TURN_COMMAND_EPSILON_RPS:
                        forward = 0.0
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    forward = yaw = 0.0; reason = str(exc)
            if reason != last_reason:
                print(f"[导航] {reason}；BPX=({forward:.3f}, 0, {yaw:.3f})", flush=True)
                last_reason = reason
            if now >= next_send:
                if robot is not None:
                    robot.send(forward, yaw)
                next_send = now + interval
            time.sleep(max(0.0, min(interval, next_send - time.monotonic())))
    except Exception as exc:
        print(f"致命错误：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        if robot is not None:
            robot.shutdown()
        for process in reversed(processes): process.stop()
        sock.close(); print("所有子进程已停止。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
