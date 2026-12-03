# Moon 真机集成

`moon` 保留原整合版的启动接口、运行参数和硬件控制逻辑，可作为独立项目目录复制到 Jetson。导航和魔方识别共用机械狗运动主控。机械臂 A6 初始化与收纳由无视觉入口单独编排。

## 启动入口

| 任务 | Jetson 命令 | 使用的硬件 |
| --- | --- | --- |
| 机械臂初始化后连续导航 | `bash run.sh run` | C 板、机械臂、机械狗、MID-360 |
| 导航中识别魔方，模拟夹取后继续探索 | `bash run_cube_navigation.sh run --execute` | 机械狗、MID-360、OAK |
| 独立魔方行走测试，最多直行搜索 10 秒 | `bash run_cube_walk.sh run --execute` | 机械狗、OAK |
| 独立 RGB 魔方预览，默认可在 `http://127.0.0.1:8765` 查看 | `bash run_cube_vision.sh` | OAK |

前三个入口支持 `check` 和 `simulate`，可先在 Jetson 离线检查。Windows 可用下方的 Python 命令。`bash run.sh` 省略参数会直接进入真机流程。若在 Jetson 选择预览或带视觉的控制入口，同一时间只运行一个会打开 OAK 的程序。魔方导航与独立行走均使用同一个本地预览端口。

```bash
python run.py check
python run.py simulate
python cube_navigation_entry.py check
python cube_navigation_entry.py simulate
python cube_walk_entry.py check
python cube_walk_entry.py simulate
python cube_rgb_preview.py --check-model
```

## 运行架构

```mermaid
flowchart LR
    lidar["MID-360"] --> livox["Livox ROS 驱动"]
    livox --> lio["FAST-LIO 定位"]
    lio --> planner["ROS 连续探索与速度建议"]
    planner -->|"/navi/intent"| relay["motion_relay.py"]
    lio -->|"定位反馈"| relay
    relay -->|"本机 UDP"| motion["motion_only.py"]
    motion -->|"控制状态"| relay
    relay -->|"/navi/planner/control_active"| planner
    motion -->|"BPX SDK 1.0.10"| dog["机械狗"]
    oak["OAK RGB-D"] --> worker["视觉 Worker / YOLO"]
    worker -->|"目标与深度事件"| cube["CubeNavigation"]
    cube -->|"识别停车与靠近"| motion
    run["run.py"] -->|"USB 串口"| board["STM32 C 板"]
    board -->|"CAN"| arm["机械臂"]
```

- **传感器与规划**由 `start_stack.sh` 和 `navigation/tools/stack_runner.py` 启动 Livox、FAST-LIO 和 ROS 规划节点。规划入口等待定位就绪，然后根据点云、位姿与探索状态发布 `/navi/intent`。规划节点只生成建议。
- **运动与反馈**由 `motion_only.py` 持有 BPX SDK 连接。`motion_relay.py` 在 ROS 系统 Python 中运行，通过回环 UDP 转发导航建议及反馈。运动侧检查数据时效、定位反馈和控制状态，再将命令交给 SDK。视觉接管时发布 `control_active=false`，恢复时清掉积压指令，再接收新的导航建议。
- **识别与靠近**由 `mission/worker.py` 和 `mission/runtime.py` 管理相机和后台进程。`mission/cube_navigation.py` 在现有运动主控中使用 `approach_flow.py` 的状态机。深度锁定后等待相机关闭确认，再使用里程计和分段速度控制靠近。
- **机械臂**由 `run.py` 通过串口调用 C 板。C 板校验协议状态并向电机发 CAN 指令。主机在收到动作完成响应后另行等待，固定等待无法确认编码器到位。

### 两条真机主流程

#### 无视觉导航

C 板身份握手与 REARM → 按 J2、J3、J4、J1 初始化 → 默认等待 10 秒 → 机械狗起立并确认 `state=6` → 启动雷达、定位和导航。退出先停车、释放速度控制并确认机械狗趴下 `state=0`，再按 J1、J4、J3、J2 收纳，等待后 REARM。若姿态未确认或臂动作中断，自动收纳会被阻止。

#### RGB 魔方导航

相机和模型预热 → 起立 → 导航同时持续识别 → 候选命中即停车 → 停稳后确认目标并采集 25 帧中心深度，至少保留 12 帧有效值。确认失败会继续原导航。确认成功后沿停车时的机身朝向靠近至估计剩余 0.5 米，已在该距离以内则跳过前进。确认趴下后默认等待 5 秒模拟夹取，同时重新预热相机。相机就绪且等待结束后才起立并恢复原导航。此入口仅模拟夹取，保留探索地图与进度。运行故障或 Ctrl+C 走停车趴下清理流程，通信故障时需现场确认姿态。

## 文件与参数

| 路径 | 职责 |
| --- | --- |
| `run*.sh`、`run.py`、`cube_*_entry.py`、`cube_rgb_preview.py` | Jetson 启动入口及任务编排 |
| `robot_config.py` | 无视觉入口的 Python 路径、机械臂串口、等待时间、起立和退出参数。两条导航入口均读取 `NAVIGATION.mode` |
| `cube_navigation_config.py`、`cube_walk_config.py`、`cube_vision_config.py` | 分别配置导航视觉、独立行走和独立预览。RGB 魔方默认权重为 `models/rubik_cube_rgb.pt`，置信度为 0.7 |
| `mission/` | 配置加载、视觉进程、深度平均、靠近状态机、SDK 校验和退出逻辑 |
| `navigation/navigation_stack/` | 运动主控、速度检查、反馈、ROS 中继及传感器和规划启动 |
| `navigation/navigation_stack/navigation/src/navi_intent_ros/` | ROS 包。内部的 `navi_intent_core/` 是探索与规划算法，`navi_intent_ros/` 是节点和 ROS 接口 |
| `navigation/motion_controller/` | BPX 运动后端及默认速度配置。整合入口加载后端类 |
| `navigation/fastlio_workspace_src/`、`navigation/livox_workspace_src/` | 传感器工作空间源码，供维护与重建 |
| `navigation/livox_sdk2/` | 真机备份中的 Livox SDK2 源码，提供 MID-360 驱动所需的头文件和共享库 |
| `firmware_a6/` | 当前 A6 HEX、构建记录及 `hold_source/` 固件源码。主机期望身份为 `BPX_A6_DIRECTION_20261117`，模式 `MANUAL_A6_HOLD`，参数指纹 `4e2ea9314c3ffff8` |
| `arm/`、`sdk_source/` | 机械臂诊断和旧协议组件、BPX SDK 1.0.10 源码归档 |
| `tests/`、`navigation/navigation_stack/tests/` | 整合层与运动接口离线测试。规划算法测试位于导航工作空间的 `navigation/tests/` |

### 导航参数的实际来源

走廊 `explore` 的前进意图上限为 `0.10 m/s`。这是规划请求值，BPX 实际速度由安装的运动后端和机身反馈决定。

- 无视觉入口会从 `robot_config.py` 生成 `.generated/`。当前 `run_navigation.sh` 始终选择 `navigation/navigation_stack/profiles/continuous_<mode>.yaml`，所以只改 `robot_config.py` 的 `NAVIGATION.profiles` 不会改变当前规划器的 profile。该入口使用生成的 `.generated/runtime_budget.json` 和 `.generated/fastlio.yaml`。
- 魔方导航使用相同的 `profiles/continuous_<mode>.yaml`，并使用该目录的 `runtime_budget.json`、导航工作空间的 `config/fastlio_hallway.yaml`，默认 RMW 为 `rmw_cyclonedds_cpp`。修改视觉参数走 `cube_navigation_config.py`。

## Jetson 环境与诊断

在 Jetson 克隆项目后，把已有权重放到下表对应位置。仓库保留模型的配置和说明，权重由 Jetson 本地提供。

```bash
git clone https://github.com/supa-1/moon.git "$HOME/moon"
cd "$HOME/moon"
mkdir -p models arm/jetson/arm_vision/models
```

| 用途 | 克隆目录内的权重路径 |
| --- | --- |
| RGB 魔方导航、独立行走及预览 | `models/rubik_cube_rgb.pt` |
| 科学目标备用配置 | `models/science_targets_rgb.pt`、`models/science_targets_gray.pt` |
| 旧机械臂视觉工具 | `arm/jetson/arm_vision/models/yolo.pt`、`arm/jetson/arm_vision/models/sam2.pt` |

魔方导航和独立行走的 `check` 会校验 RGB 权重。放好权重后先运行 `bash run_cube_navigation.sh check`。

Jetson 继续使用系统 ROS 2 Humble 和原有 BPX Python 环境。Shell 入口的默认解释器为当前用户的 `~/miniconda3/envs/bpx/bin/python`，可在对应配置文件中修改。运动侧依赖已安装的 BPX SDK 1.0.10，视觉侧还需 DepthAI 2.x、OpenCV、PyTorch 与 Ultralytics。ROS 工作空间使用系统 Python 和 `colcon`，需要在未激活 Conda 的 shell 中启动。首次运行两条主流程时，会先构建缺少的本地导航工作空间。也可单独运行 `bash navigation/navigation_stack/navigation/build.sh`，该命令只构建。

Moon 的雷达、FAST-LIO、定位检查、规划、ROS 运动中继和 RViz 入口默认使用 Cyclone DDS。Jetson 需有 ROS 2 Humble 的 `ros-humble-rmw-cyclonedds-cpp` 包。使用项目入口时无需为每个终端单独设置 `RMW_IMPLEMENTATION`。在 Jetson 图形桌面从项目根目录打开 RViz：

```bash
bash navigation/navigation_stack/run_rviz.sh
```

手动使用 `ros2` 诊断命令前，先执行 `source navigation/navigation_stack/navigation/env.sh underlays`。做中间件对照时，在所有相关进程启动前显式设置同一个 `RMW_IMPLEMENTATION`。实验结果见 [Jetson 静止导航验证基线](AGENTS.md#jetson-静止导航验证基线)。

- `bash run.sh can-check` 连接 C 板读取身份、状态和 CAN 诊断，无位置指令。
- `camera_view.py` 和 `diagnose_vision.py` 是不驱动机器人的视觉诊断。`dog_shutdown.py` 会实际发送停车和趴下请求，是退出兜底入口。
- `read_arm_pose.py` 适用于提供 `READ_ENCODERS` 的旧机械臂固件，并依赖其配套的串口和轴配置。当前 `MANUAL_A6_HOLD` 固件只提供 A6 初始化、收纳及状态诊断，当前配置也没有旧脚本要求的字段。使用当前 A6 固件时，可通过 `bash run.sh can-check` 核查板端身份与 CAN 状态。
- 运动记录与 `relay.log` 位于 `~/.ros/navi_motion/`，导航调试输出默认位于 `~/.ros/navi_debug/`，测距诊断位于项目的 `logs/`。传感器子进程的启动输出可在启动终端查看。

### 重建 MID-360 与 FAST-LIO 工作空间

真机备份 `final` 中的 `ws_livox/src`、`ws_fastlio/src` 和 `bpx最终整合版/firmware_a6/hold_source` 与本项目的对应运行源码一致。Livox SDK2 来自备份的 `livox_deps/Livox-SDK2`，上游提交为 [`08f523c`](https://github.com/Livox-SDK/Livox-SDK2/commit/08f523c930b2f0ba1e98a6afaa8d7476bf479908)。

启动脚本优先使用 `moon/.generated/` 下的两套工作空间。如果项目内两套均未构建，则兼容原有的 `~/ws_livox` 和 `~/ws_fastlio`。项目内构建需要完成两套工作空间，以保证 FAST-LIO 和 Livox 驱动使用同一套消息包。

准备 ROS 2 Humble、系统 `colcon`、CMake、C/C++ 编译器和两个 ROS 包清单要求的依赖后，在未激活 Conda 的终端进入 `moon` 根目录执行以下命令。SDK 安装和 ROS 构建产物均位于 `.generated/` 下。迁移到新目录或机器时，在新检出目录重建这些产物。

```bash
(
set -e
moon_root="$(pwd -P)"
generated="$moon_root/.generated"
sdk_prefix="$generated/livox_sdk2/install"
cmake -S "$moon_root/navigation/livox_sdk2" \
  -B "$generated/livox_sdk2/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$sdk_prefix"
cmake --build "$generated/livox_sdk2/build" --parallel 2
cmake --install "$generated/livox_sdk2/build"

source /opt/ros/humble/setup.bash
export LD_LIBRARY_PATH="$sdk_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$generated/ws_livox" "$generated/ws_fastlio"
cd "$generated/ws_livox"
colcon build --base-paths "$moon_root/navigation/livox_workspace_src" \
  --packages-select livox_ros_driver2 \
  --cmake-args -DROS_EDITION=ROS2 -DDISTRO_ROS=humble -DBUILD_TESTING=OFF \
  -DLIVOX_LIDAR_SDK_INCLUDE_DIR="$sdk_prefix/include" \
  -DLIVOX_LIDAR_SDK_LIBRARY="$sdk_prefix/lib/liblivox_lidar_sdk_shared.so"
source "$generated/ws_livox/install/local_setup.bash"

cd "$generated/ws_fastlio"
colcon build --base-paths "$moon_root/navigation/fastlio_workspace_src" \
  --packages-select fast_lio --cmake-args -DCMAKE_BUILD_TYPE=Release
source "$generated/ws_fastlio/install/local_setup.bash"
ros2 pkg prefix livox_ros_driver2
ros2 pkg prefix fast_lio
)
```

驱动启动时读取其 ROS 安装包里的 `MID360_config.json`。真机备份配置的 Jetson 雷达网口地址为 `192.168.10.150`，MID-360 地址为 `192.168.10.152`。换设备或网段时，在构建前按实际地址更新 `navigation/livox_workspace_src/livox_ros_driver2/config/MID360_config.json`。末尾两个 `ros2 pkg prefix` 命令只核查 ROS 包能否找到。

## 整理范围与验证

项目保留当前代码、配置、固件和默认模型。历史增量 ZIP、旧 A6 固件版本、重复导航工作空间、FAST-LIO 演示素材、构建安装目录及历史日志可在上一级原整合目录查阅。当前导航源码与参数沿用原整合版的 2026-11-12 基线。

Windows 离线验证中，三个任务入口的 `check` 和 `simulate`、RGB 模型的空帧推理、22 个 Bash 脚本的语法检查均通过。运动接口、SDK 校验、退出与预览相关的定向测试通过 83 项。整合层与运动接口合计 217 项回归中，原目录与本目录均为 111 项通过、106 项失败，典型失败是旧测试仍从当前无视觉主配置读取 `VISION` 字段。模拟覆盖既有状态机时序，魔方导航的模拟入口止于趴下。Jetson 构建、设备接入和真机运动尚待现场验证。
