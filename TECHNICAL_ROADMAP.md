# Moon 整体技术路线

Moon 以 Jetson 为主机，将 BPX 机械狗、MID-360 激光雷达、OAK RGB-D 相机和 STM32 C 板机械臂接入同一项目。移动底盘由 BPX SDK 1.0.10 驱动，雷达定位与规划运行在 ROS 2 Humble，C 板经 CAN 控制机械臂。系统目前有两条集成任务路线：先初始化机械臂再自主导航，以及导航中识别魔方、靠近并模拟夹取。两条路线共用同一套雷达导航和机械狗运动主控。

代码基线为 `c9cd819`。本文中的数值为当前默认配置，实际部署以对应入口加载的配置为准。

## 系统架构与数据流

```mermaid
flowchart LR
    lidar["MID-360"] --> livox["Livox ROS 2 驱动"]
    livox --> lio["FAST-LIO 里程计与定位质量"]
    lio --> cloud["配准点云转二维扫描"]
    cloud --> planner["连续探索与路径规划"]
    lio --> planner
    planner --> intent["ROS 速度建议 /navi/intent"]
    intent --> relay["ROS 中继 motion_relay.py"]
    lio --> relay
    relay <-->|"本机 UDP：建议、反馈与接管状态"| motion["运动主控 motion_only.py"]
    relay -->|"control_active"| planner
    motion <-->|"BPX SDK：速度、姿态与反馈"| dog["BPX 机械狗"]
    oak["OAK RGB-D"] --> vision["视觉 Worker：YOLO 与深度测量"]
    vision -->|"候选、测距与相机状态"| cube["魔方任务状态机"]
    cube -->|"停车、靠近与恢复请求"| motion
    task["无视觉编排 run.py"] -->|"USB 串口"| board["STM32 C 板 A6 固件"]
    board -->|"CAN"| arm["机械臂电机"]
```

Jetson 上，传感器、规划节点和 ROS 中继使用系统 Python。运动、视觉与任务编排使用 BPX Python 环境。导航建议和反馈经回环 UDP 跨环境传递。集成任务由 `motion_only.py` 持有工作期间的 SDK 连接，规划和视觉共享这一执行出口。相机由独立视觉进程管理，机械臂由无视觉入口通过串口单独编排。

## 激光定位与连续导航

1. **启动与定位。** `start_stack.sh` 启动 Livox、FAST-LIO 和导航。 `run_navigation.sh` 先通过 `wait_localization.sh` 等待校正后的定位会话就绪，再启动规划节点。启动失败时栈管理进程结束相关子进程。
2. **点云到地图。** FAST-LIO 输出配准点云、里程计及定位质量。默认将 `/cloud_registered_body` 投影到 `base_link` 下的二维扫描 `/navi/scan`，规划器结合位姿递推占据栅格，保持未观测区域为未知。默认栅格分辨率为 0.05 米，初始地图为 12 × 12 米，随观测扩展。
3. **任务规划。** 默认 `explore` 模式从已观测空间提取探索前沿，维护分支访问和实际行驶轨迹。在当前配置下，完整探索并退出一条物理分支后触发沿已走轨迹返航。任务预算为 600 秒，预留最后 180 秒给超时返航。 `course` 模式使用预设的双开放端赛道布局及航点。
4. **路径与执行。** 算法层以可通行栅格、路径代价和机身外形进行规划与局部验证，输出路径与前视航点。ROS 输出节点发布速度建议，运动主控检查建议时效、定位质量和执行反馈，整形后通过 SDK 下发。当前两条导航入口的运动反馈配置使用 FAST-LIO 里程计，机械狗姿态和连接状态仍通过 SDK 获取。

算法位于导航 ROS 包的 `navi_intent_core/`，ROS 节点、定位质量与任务状态接口位于 `navi_intent_ros/`。 [导航启动](navigation/navigation_stack/start_stack.sh) · [ROS 启动文件](navigation/navigation_stack/navigation/src/navi_intent_ros/launch/continuous_navigation.launch.py) · [导航 ROS 包](navigation/navigation_stack/navigation/src/navi_intent_ros/) · [探索参数](navigation/navigation_stack/profiles/continuous_explore.yaml) · [赛道参数](navigation/navigation_stack/profiles/continuous_course.yaml)

## 任务入口与运行时序

| 用途 | Jetson 入口 | 运行结果 |
| --- | --- | --- |
| 机械臂初始化与无视觉导航 | `bash run.sh run` | 初始化机械臂，启动自主导航，结束后确认趴下并收纳 |
| RGB 魔方导航 | `bash run_cube_navigation.sh run --execute` | 探索中持续识别，确认后靠近并模拟夹取，再恢复探索 |
| 独立魔方行走 | `bash run_cube_walk.sh run --execute` | 用机械狗和 OAK 单独验证直行搜索、深度锁定和靠近。默认搜索最长 10 秒，目标余距 0.3 米 |
| 独立 RGB 预览 | `bash run_cube_vision.sh` | 验证 OAK 画面和魔方检测，默认预览地址为 `http://127.0.0.1:8765` |

### 无视觉导航与机械臂收纳

`run.py` 通过 USB 串口检查 C 板身份、固件模式和参数指纹，并执行 `REARM`。A6 固件通过 CAN 按 J2 → J3 → J4 → J1 发送初始化位置指令。主机收到动作完成响应后默认等待 10 秒，再请求机械狗起立。确认 `state=6` 后启动雷达、定位和规划。

退出时先将速度归零，释放速度控制并请求趴下。只有确认机械狗进入 `state=0` 且机械臂状态满足收纳条件，主机才请求按 J1 → J4 → J3 → J2 收纳，随后等待并重新 `REARM`。固件 `DONE` 表示该阶段指令已发送，关节到位仍需独立验证。 [任务编排](run.py) · [串口协议](arm_wire.py) · [A6 固件](firmware_a6/hold_source/)

### 魔方导航与模拟夹取

1. **预热并跟随导航。** OAK 和 YOLO 就绪后请求起立。运动主控收到有效导航建议后开始执行，同时使用 1080p RGB 持续扫描魔方，置信度阈值为 0.7。
2. **停车并锁定深度。** 候选命中后立即发零速。确认机身停稳后，视觉进程重新确认目标，并在对齐的深度图上读取检测框中心像素。深度批次为 25 帧，剔除无效及离群样本后至少保留 12 帧，取保留样本均值。确认失败时清除本次候选并恢复导航。
3. **沿机身朝向靠近。** 目标余距设为 0.5 米，已在该距离以内时直接进入停车趴下流程。需要前进时先等待相机关闭确认，再用锁定深度计算所需位移，并通过 SDK 里程计计算沿起始朝向的进度。默认前进速度 0.3 米/秒，单次脉冲最多 0.8 秒。每段之间停车并检查反馈。0.5 米为估计停止余距，终点真实距离未经相机复测。
4. **模拟夹取并恢复导航。** 完成靠近后停车、释放速度控制并确认趴下。保持 `state=0` 时重新预热相机，默认模拟夹取等待 5 秒。等预热和等待均完成后请求起立，丢弃积压速度建议，等待新建议并恢复原探索任务。整个过程沿用原定位会话、地图和探索进度，夹取阶段以趴下等待模拟机械臂动作。

接管期间 `/navi/planner/control_active` 为 `false`，规划器暂停依赖运动执行的恢复计时。定位、导航或视觉发生故障时，相关入口进入停车与退出清理。趴下未获确认时会尝试独立停车趴下请求，通信故障时由现场确认姿态。 [魔方导航入口](cube_navigation_entry.py) · [运动主控](navigation/navigation_stack/motion_only.py) · [ROS 中继](navigation/navigation_stack/motion_relay.py) · [魔方任务](mission/cube_navigation.py) · [靠近状态机](mission/approach_flow.py) · [深度平均](mission/depth_average.py)

## 部署与参数来源

| 参数或依赖 | 实际来源 |
| --- | --- |
| 导航模式 | `robot_config.py` 的 `NAVIGATION.mode`，默认 `explore` |
| 规划与局部通行参数 | 两条集成入口都读 `navigation/navigation_stack/profiles/continuous_<mode>.yaml`。修改 `robot_config.py` 中的 `NAVIGATION.profiles` 不会改变当前规划器实际加载值 |
| 无视觉入口的 FAST-LIO 与运行预算 | `robot_config.py` 导出至 `.generated/fastlio.yaml` 与 `.generated/runtime_budget.json` |
| 魔方导航的 FAST-LIO 与运行预算 | `navigation/navigation_stack/navigation/config/fastlio_hallway.yaml` 与 `navigation/navigation_stack/profiles/runtime_budget.json`，默认使用 `rmw_cyclonedds_cpp` |
| 魔方模型、测距与靠近参数 | `cube_navigation_config.py`、`cube_walk_config.py` 和 `cube_vision_config.py` 按入口加载，RGB 权重由部署环境提供，路径为 `models/rubik_cube_rgb.pt` |
| 机械臂与退出参数 | `robot_config.py` 配置串口、等待时间、姿态确认及退出超时，A6 固件的身份和参数指纹需要匹配 |

Jetson 部署使用 ROS 2 Humble、Livox 与 FAST-LIO 工作空间、BPX SDK 1.0.10，以及视觉所需的 DepthAI 2.x、OpenCV、PyTorch 和 Ultralytics。传感器工作空间优先从项目内 `.generated/` 加载，也可使用原 Jetson 上位于用户家目录的两套工作空间。导航工作空间用系统 Python 和 `colcon` 构建，两个集成入口可在缺少本地构建产物时触发构建。三个使用 OAK 的入口应分别运行，以独占相机设备。 [部署说明](README.md#jetson-环境与诊断) · [主配置](robot_config.py) · [魔方导航配置](cube_navigation_config.py)

## 验证路径与当前边界

| 层次 | 验证方式与当前结果 |
| --- | --- |
| 配置与任务时序 | Windows 下三个运行入口的 `check` 和 `simulate` 均通过。魔方导航模拟覆盖到趴下，模拟夹取后重启相机、起立和恢复导航需单独验证 |
| 运动接口与规划 | 运动链路、SDK、退出、进程租约和预览定向测试共 83 项通过。连续探索、赛道任务及运动守护定向测试共 61 项通过 |
| 深度测试基线 | `tests/test_depth_average.py` 的 12 项在初始化阶段失败，旧测试从无视觉主配置读取 `VISION`，测距断言尚未执行 |
| Jetson 与设备联调 | 待验证 Jetson 构建、定位和反馈时效、停车接管、失败候选后恢复、靠近余距、趴下后恢复导航，以及机械臂初始化和收纳的关节到位 |

现场定位问题时，运动记录和中继日志位于 `~/.ros/navi_motion/`，导航调试输出默认位于 `~/.ros/navi_debug/`，测距诊断位于项目的 `logs/`。通过定位质量、运动接管状态、状态机阶段和实测姿态，可检查从传感器输入到动作执行的各个接口。
