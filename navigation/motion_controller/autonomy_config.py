"""自主导航执行器的集中配置。"""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
# 原工作区继续提供 Livox、FAST-LIO、雷达安装参数和 BPX SDK。
ROS_WORKSPACE = Path("/home/nvidia/lidar_step_control")
BPX_SDK_ROOT = ROS_WORKSPACE / "vendor/bpx_sdk_open"
# 仅更换导航入口；执行约束以 reference_constraints 中的用户备份为准。
NAVIGATION_WORKSPACE = PROJECT_DIR / "navigation_ws"
NAVIGATION_LAUNCH_FILE = "continuous_navigation.launch.py"
NAVIGATION_TASK_MODE = "explore"
NAVIGATION_PARAMS_FILE = PROJECT_DIR / "config/continuous_explore.yaml"
# 使用本项目内的保守 FAST-LIO 配置，避免继续依赖外部目录中可能变化的配置。
FASTLIO_CONFIG_FILE = PROJECT_DIR / "config/fastlio_mid360_robust.yaml"
ROBOT_IP = "10.21.20.1"
# 实机控制已完成联调；如只想观察导航输出、不让机械狗运动，可临时改为 False。
ROBOT_CONTROL_ENABLED = True
INTENT_HOST = "127.0.0.1"
INTENT_PORT = 28741

LIVOX_STARTUP_WAIT_S = 2.0
FASTLIO_STARTUP_WAIT_S = 3.0
NAVIGATION_STARTUP_WAIT_S = 2.0
ROBOT_CONNECT_TIMEOUT_S = 30.0
INTENT_STARTUP_TIMEOUT_S = 45.0
INTENT_RECEIPT_TIMEOUT_S = 0.35
INTENT_STAMP_TIMEOUT_S = 0.75
REQUIRED_VALID_FRAMES = 10
# FAST-LIO 连续失去有效点云匹配时，不允许机械狗继续运动。
FASTLIO_NO_EFFECTIVE_POINTS_LIMIT = 5

NAV_MAX_VX_MPS = 0.05
# 新导航的 back_up 恢复模式会输出负向速度，默认幅值为 0.10 m/s。
NAV_MAX_REVERSE_VX_MPS = 0.10
NAV_MAX_WZ_RPS = 0.10
BPX_MIN_VX_COMMAND = 0.30
BPX_MAX_VX_COMMAND = 0.35
BPX_MIN_WZ_COMMAND = 0.30
BPX_MAX_WZ_COMMAND = 0.32

TURN_FIRST = False
TURN_COMMAND_EPSILON_RPS = 0.01
COMMAND_RATE_HZ = 50
# 现场调试要求保留 RViz；导航配置已放宽数据时效以适配 Jetson 负载。
ENABLE_RVIZ = True
AUTO_STAND = True
STAND_TIMEOUT_S = 10.0
SIT_ON_EXIT = True

# Ctrl+C 退出时，先连续发零速度，再重复释放 SDK 的速度控制权。
# 重复发送和断开前等待可避免“释放指令刚发出，TCP 就被关闭”的情况。
STOP_COMMAND_REPEAT = 30
RELEASE_CONTROL_REPEAT = 10
RELEASE_CONTROL_INTERVAL_S = 0.05
RELEASE_CONTROL_SETTLE_S = 0.50
