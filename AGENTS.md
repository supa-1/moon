# Moon 项目维护指南

本文件适用于 `moon` 仓库。这里是 BPX 机械狗、STM32 C 板机械臂、MID-360 和 OAK RGB-D 相机的 Jetson 部署项目。日常在本目录修改，早期整合目录用于查阅历史。部署环境、启动命令和数据流见 [README.md](README.md)。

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
