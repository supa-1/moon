# Moon 项目维护指南

本文件适用于 `moon` 仓库。这里是 BPX 机械狗、STM32 C 板机械臂、MID-360 和 OAK RGB-D 相机的 Jetson 部署项目。日常在本目录修改，早期整合目录用于查阅历史。部署环境、启动命令和数据流见 [README.md](README.md)。

## 连接 Jetson 与 BPX 机械狗

1. **Windows → Jetson SSH**。在 Jetson 本机运行 `ip -br -4 addr`，读出 `wlP1p1s0` 当前的 Wi-Fi 地址，或取 Windows 可访问的 `tailscale0` 地址。在 Windows PowerShell 执行下面的命令并输入实际 IP。Wi-Fi 地址可能随网络或租约变化。已有主机密钥记录时沿用，初次遇到新主机密钥时先在 Jetson 上核对指纹。密码在 SSH 提示处输入，凭据不得写入仓库、脚本或日志。

   ```powershell
   $jetsonIp = Read-Host 'Jetson IP'
   ssh "nvidia@$jetsonIp"
   ```

2. **登录后进入主目录**。用 `hostname` 核对主机为 `nvidia-desktop`，用 `cd "$HOME/moon"` 进入项目。真机主目录为 `/home/nvidia/moon`。
3. **Jetson → 机械狗有线连接**。默认机械狗地址是 `10.21.20.1`，以 `robot_config.py` 的 `MOTION['ROBOT_IP']` 为准。当前接线由机械狗经网线、USB 网卡和扩展坞连接到 Jetson。已验证的网卡名为 `enx9c69d3ca83ae`，其 Jetson 端地址是 `10.21.20.58/24`。更换 USB 网卡后根据链路和路由重新确认接口。`eno1` 是 MID-360 的独立网口，Jetson 雷达地址为 `192.168.10.150/24`。

   ```bash
   ip -br link
   ip -br -4 addr
   ip route get 10.21.20.1
   ```

   当前接线下，机械狗路由应显示 `dev enx9c69d3ca83ae src 10.21.20.58`。Windows 若访问这个有线地址时在 SSH 握手前收到 HTTP 403，应检查 Windows 是否把该网段交给了代理或虚拟网卡，并改用可直接访问的 Jetson Wi-Fi 或 Tailscale 地址。

4. **核查范围**。在获得真机连接授权后，SSH 和上述网络检查可用于核对链路。需要读取本体状态时，在 Jetson 的 BPX Python 环境（默认 `~/miniconda3/envs/bpx/bin/python`）中用 `mission.sdk110.load_sdk()` 校验已安装的 SDK 1.0.10，再使用 SDK 的 `RequestRobotState`。`run_motion_only.sh --observe-only` 只观察 ROS 导航意图，不连接机械狗。执行 `--execute`、起立、行走、趴下或机械臂动作须取得相应授权。仅做连接核查时，避免运行 `run.sh` 的默认真机流程。

## Jetson 静止导航验证基线

- Moon 的 Jetson ROS 入口默认使用 Cyclone DDS。雷达启动并开始发布点云与 IMU 后，再启动 FAST-LIO。定位检查通过后启动规划器和 `bash navigation/navigation_stack/run_rviz.sh`。直接运行 `ros2` 诊断命令前，在项目根目录执行 `source navigation/navigation_stack/navigation/env.sh underlays`。如需做 DDS 对照，在所有相关终端启动进程前设置同一个 `RMW_IMPLEMENTATION` 覆盖值。
- **2026-12-02 真机静止对照**。Fast DDS 与 Cyclone DDS 各交替启动 12 次。每次都先确认连续 5 帧点云有新鲜 IMU 覆盖。Cyclone DDS 通过 12/12，Fast DDS 通过 4/12，其余 8 次均由 `missing_imu_group` 触发 `restart_required`。Cyclone DDS 下另做两次独立规划观察，每次 60 秒，共收到 1,855 条规划器状态，未观察到 TF 时间外推错误。定位帧龄最大 0.396 秒，低于 0.5 秒门槛。此结论适用于当前 Jetson 静止条件，实走及 Fast DDS 内部延迟机制尚未验证。
- 同机同版本直接沿用 Cyclone DDS 基线。构建、传感器或中间件发生变化，或 Cyclone DDS 下再次出现定位或 TF 故障时，再开展针对性复测。若复发，优先同窗比对 `/fast_lio/localization_status` 和 `/tf`。故障后的 `localization_data_stale_or_future` 可能来自故障状态保留旧帧，不能单据此判定雷达时钟错误。保持现有定位时效和恢复门槛。

## 代码入口与职责

| 改动范围 | 先看这些文件 |
| --- | --- |
| 无视觉导航、机械臂初始化与收纳 | `run.sh`、`run.py`、`robot_config.py`、`firmware_a6/hold_source/` |
| RGB 魔方导航 | `run_cube_navigation.sh`、`cube_navigation_entry.py`、`cube_navigation_config.py`、`mission/cube_navigation.py` |
| 独立行走与视觉预览 | `cube_walk_entry.py`、`cube_walk_config.py`、`cube_rgb_preview.py`、`cube_vision_config.py` |
| BPX 速度、反馈与退出 | `navigation/navigation_stack/motion_only.py`、`navigation/navigation_stack/motion_relay.py`、`navigation/motion_controller/`、`mission/sdk110.py` |
| ROS 启动、规划与定位参数 | `navigation/navigation_stack/start_stack.sh`、同目录的 `profiles/`、`navigation/navigation_stack/navigation/src/navi_intent_ros/` |

- 无视觉入口先初始化机械臂，再等待机械狗起立。退出时确认机械狗趴下后才收纳机械臂。改动应保留 C 板身份和参数指纹校验、动作超时与退出顺序。
- RGB 魔方入口由运动主控独占 SDK 连接。候选未确认时恢复原导航，成功靠近后趴下等待并重新起立，模拟夹取全程不调用机械臂。修改接管逻辑时验证停车、反馈时效、旧速度指令清理和异常退出。
- 两条导航入口的规划参数由 `navigation/navigation_stack/profiles/continuous_<mode>.yaml` 提供。FAST-LIO 与运行预算的来源随入口而异，修改前核对 README 的参数来源表。

## 修改与验证

1. 先查 `git status --short`，结合入口和调用链定位改动。复用现有模块，保留用户的其他改动。
2. 先跑受影响入口的离线 `check` 与 `simulate`。Windows 使用 Python 入口。RGB 检查需有 `models/rubik_cube_rgb.pt`，未装权重的检出目录可用无视觉入口和模拟单元测试验证适用范围。
3. 运动接口、SDK 或退出逻辑改动优先运行下列定向测试。整合层旧用例含配置兼容方面的已知基线失败，比较失败项并区分基线与本次回归。

   ```bash
   python -m pytest -q navigation/navigation_stack/tests tests/test_sdk110.py tests/test_dog_only.py tests/test_parent_lease.py tests/test_uncompressed_preview.py
   ```

4. 默认离线验证。连接真实设备、执行走动或机械臂动作、烧录固件前需用户授权。报告中区分模拟、Jetson 构建和真机结果。

## GitHub 维护

- `origin` 为 [supa-1/moon](https://github.com/supa-1/moon)，常用分支为 `main`。开始修改前查看本地状态和远端进度。远端领先且本地工作区干净时可快进同步。历史分叉或文件冲突时先核对双方改动，保留现有提交与用户修改。
- 每次项目改动完成后，先验证并检查差异，再提交本任务文件。启动方式、运行参数或部署依赖发生变化时，同一提交更新 README 的对应说明。
- 将已验证的提交正常推送到 `origin/main`，并对照本地提交和远端引用确认同步。禁止强推、覆盖远端提交或把无关的本地修改混入此次提交。推送受阻时报告本地提交及具体原因。
- 模型权重由 Jetson 本地提供。README 记录每个权重的放置路径。提交前确认权重、凭据、设备采集数据、运行日志、`.generated/` 和构建目录均未进入暂存区。
