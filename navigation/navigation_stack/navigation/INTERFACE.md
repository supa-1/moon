# 导航方向与速度建议接口

2026-10-25 连续版补充：主话题和 26 个 JSON 字段不变。后退建议允许 `vx_mps < 0`，`speed_mps` 始终是速度大小；新增的任务接管和返程接口见《连续遍历使用说明_20261025.md》。临时接管应使用 `control_active`，不使用本文的输出暂停服务。

本工作空间输出供同事订阅的导航建议，默认发布频率为 **20 Hz**。它不连接 BPX、不发送执行指令；两个订阅示例只打印消息。

## 主接口

| 项目 | 约定 |
| --- | --- |
| 话题 | `/navi/intent` |
| ROS 2 类型 | `std_msgs/msg/String` |
| 消息内容 | 单条完整 JSON；`schema` 为 `navi-intent-v1` |
| 坐标系 | `frame_id: base_link`，机身前方为 +X，左侧为 +Y，逆时针旋转为正 |
| 输出性质 | `actuation_enabled` 始终为 `false` |

一条 JSON 同时包含方向、速度、有效性和时间戳，订阅者应整体读取，避免把不同周期的数据拼在一起。

| 字段 | 类型与单位 | 含义 |
| --- | --- | --- |
| `schema` | 字符串 | 接口版本 `navi-intent-v1` |
| `stamp_s` | 数值，秒 | 本次建议的 ROS 发布时间 |
| `frame_id` | 字符串 | `base_link` |
| `source_stamp_s` | 数值或 `null`，秒 | 当前规划对应的原始扫描时间戳 |
| `pose_stamp_s` | 数值或 `null`，秒 | 计算建议时使用的最新定位 TF 时间戳 |
| `plan_age_s` | 数值或 `null`，秒 | 当前规划源数据的年龄 |
| `pose_age_s` | 数值或 `null`，秒 | 定位源数据的年龄 |
| `valid` | 布尔值 | 本次建议是否满足节点的数据检查 |
| `reason` | 字符串 | 本次建议有效、等待或无效的原因 |
| `planner_state` | 字符串 | 规划器状态 |
| `planner_reason` | 字符串 | 规划器提供的原因 |
| `paused` | 布尔值 | 建议输出是否处于人工暂停状态 |
| `relative_direction_rad` | 数值或 `null`，弧度 | 目标相对机身前方的方位角 |
| `relative_direction_deg` | 数值或 `null`，度 | 同一方位角的角度形式 |
| `target_distance_m` | 数值或 `null`，米 | 当前位置到目标的平面距离 |
| `target_body_x_m` | 数值或 `null`，米 | 目标在机身坐标系中的前后分量 |
| `target_body_y_m` | 数值或 `null`，米 | 目标在机身坐标系中的左右分量 |
| `speed_mps` | 数值，米/秒 | 转弯曲率约束和到点减速后的平移速度大小，等于 `hypot(vx_mps, vy_mps)`；当前等于 `abs(vx_mps)` |
| `vx_mps` | 数值，米/秒 | 机身前后速度建议：正值前进，负值后退 |
| `vy_mps` | 数值，米/秒 | 建议横向速度，默认固定为 0 |
| `wz_rps` | 数值，弧度/秒 | 建议偏航角速度，左转为正 |
| `actuation_enabled` | 布尔值 | 固定 `false`，此节点没有执行权限 |

缺少目标或定位时，相关几何或时间字段为 `null`；只有 `valid=true` 时才能使用方向和目标信息。`valid=false` 时，`speed_mps`、`vx_mps`、`vy_mps`、`wz_rps` 均为 0。目标已到达时，也可以是 `valid=true` 且速度建议为 0。

主接口另外四个原有字段包括 `sequence`（进程内发布序号）、`decision_receipt_age_s`（距收到规划消息的秒数）、`global_frame`（规划坐标系，默认 `odom`）及 `goal_xy`（该规划坐标系中的目标 `[x, y]`，米；无有效目标时为 `null`）。`goal_xy` 与机身坐标 `target_body_x_m/target_body_y_m` 不可混用。

示例消息如下，数值仅用于说明字段：

```json
{
  "schema": "navi-intent-v1",
  "sequence": 42,
  "stamp_s": 1791085411.5,
  "frame_id": "base_link",
  "global_frame": "odom",
  "source_stamp_s": 1791085411.4,
  "pose_stamp_s": 1791085411.45,
  "plan_age_s": 0.1,
  "pose_age_s": 0.05,
  "decision_receipt_age_s": 0.1,
  "valid": true,
  "reason": "tracking_waypoint",
  "planner_state": "track",
  "planner_reason": "frontier_waypoint",
  "paused": false,
  "relative_direction_rad": 0.0,
  "relative_direction_deg": 0.0,
  "target_distance_m": 1.0,
  "target_body_x_m": 1.0,
  "target_body_y_m": 0.0,
  "goal_xy": [1.0, 0.0],
  "speed_mps": 0.2,
  "vx_mps": 0.2,
  "vy_mps": 0.0,
  "wz_rps": 0.0,
  "actuation_enabled": false
}
```

## 方向和速度怎么解释

`relative_direction_*` 表示**目标方位**：正前方为 0，左侧为正，右侧为负。它不是车体在世界坐标系中的航向，也不是速度向量的方向。建议默认没有横移，因此目标在左前方时可以同时得到正的目标方位角、正的 `vx_mps`、零 `vy_mps` 和正的 `wz_rps`。

连续版平移速度上限为 **0.20 m/s**，后退上限 **0.10 m/s**，偏航角速度上限为 **0.10 rad/s**。跟踪采用纯追踪曲率 `kappa=2*y/d²`（`x,y` 为目标机身坐标，`d=hypot(x,y)`），速度同时受到点减速和曲率限制，`wz=kappa*vx`；后退使用负 `vx`，转向随实际目标和位姿持续更新。原地对准阈值取决于配置；连续版前进使用进入 60°、退出 30°，后退目标不在尾部 60° 范围内时先调整朝向。`heading_gain` 仅用于原地对准。不要将 `relative_direction_rad` 直接当作角速度。

参数只在节点启动时读取；调整速度上限、时效阈值或坐标系后，需要保存配置 YAML 并重启节点才生效。

## 有效性、暂停和恢复

无目标、无 TF、规划或定位过期等情况输出 `valid=false` 和零速度建议。基本数据错误不会锁存；新数据满足检查后可自动恢复建议。扫描时间回退被识别为新周期时，旧目标会被丢弃。

`valid=true` 仅表示建议节点的数据条件满足。节点不读取 BPX 的站立、连接、armed、健康或速度反馈，也没有运动控制器的碰撞执行检查。执行端仍需自行决定能否采用建议。

订阅方还应检查消息持续到达，并用本地接收时间及 `stamp_s` 判断建议是否过期。节点退出或链路中断时，不保证能再收到一条 `valid=false`，不能一直使用最后一条有效建议。跨设备比较 ROS 时间前应保证时钟一致。

暂停和恢复使用同一个服务：

```bash
# 暂停建议：valid=false，速度建议为 0
ros2 service call /navi_intent_output/set_paused std_srvs/srv/SetBool '{data: true}'

# 显式恢复建议：仍需当前目标和定位有效
ros2 service call /navi_intent_output/set_paused std_srvs/srv/SetBool '{data: false}'
```

暂停服务只改变建议节点，不会向机器人发送停止指令；服务成功不能证明机器狗已经停止。恢复服务也不会使能机器人。

## 可选 Twist 输出

`/navi/intent/twist` 的类型为 `geometry_msgs/msg/TwistStamped`，是接入侧可选用的辅助速度建议副本。其 `header.stamp` 与同一周期 JSON 的 `stamp_s` 相同，`header.frame_id` 为 `base_link`；`linear.x/y` 对应 `vx_mps/vy_mps`，`angular.z` 对应 `wz_rps`，其他分量为 0。

Twist 本身没有 `valid`、`paused` 或原因字段，因此接入时优先使用 JSON 主接口。该话题不是执行命令，不应未经执行端校验直接转发或重映射到机器人的命令话题。

## 只读订阅示例

在已配置本工作空间 ROS 环境的终端，进入 `navi_intent_ws` 根目录运行：

```bash
ros2 topic echo /navi/intent std_msgs/msg/String --once --full-length
python3 examples/read_intent.py
```

Python 示例检查版本、坐标系、执行标志和有效性后打印目标方位及速度；它不创建发布者。C++ 示例 `examples/read_intent.cpp` 只依赖 `rclcpp` 和 `std_msgs`，直接打印 JSON，不需要额外 JSON 库。

将 C++ 示例放入同事自己的 `ament_cmake` 包后，可添加：

```cmake
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
add_executable(read_intent examples/read_intent.cpp)
ament_target_dependencies(read_intent rclcpp std_msgs)
install(TARGETS read_intent DESTINATION lib/${PROJECT_NAME})
```

同时在该包的 `package.xml` 声明 `rclcpp` 和 `std_msgs` 依赖。两个示例都不会转发消息、连接 BPX 或调用使能服务。

## 进洞模式诊断（2026-10-07）

用 `bash run_cave.sh` 启动。主接口 schema 和字段不变；新增诊断位于 `/navi/planner/status`：

| 字段 | 含义 |
|---|---|
| `entry_active` | 正处于初始进洞约束阶段 |
| `entry_released` | 已达到初始朝向上的推进距离，约束已解除 |
| `entry_progress_m` | 当前定位相对起点、沿初始朝向的投影，非累计里程 |
| `entry_distance_m` | 解除约束所需投影距离，默认 2 m；0 关闭此模式 |
| `entry_half_angle_deg` | 候选前沿相对初始朝向的半角，默认 60° |
| `entry_origin_xy` | 首帧有效定位的起点 |
| `initial_heading_yaw_rad` | 初始朝向，单位 rad，世界坐标系 |

`entry_waiting_for_forward_frontier` / `entry_no_known_free_path_to_forward_frontier` 表示进洞方向暂时不可规划；主接口 `valid=false`、速度全零，`planner_reason` 保留具体原因。每次有效扫描继续建图并重试。`robot_outside_entry_region` 表示进洞期间实际位置已退到起始平面后方超过允许范围。方向参数不是洞口识别器。

执行端必须联合使用本条消息中的 `vx_mps` 和 `wz_rps`；若只读方向后自行固定前进速度，曲率修正不会生效。沿用原坐标约定，避免把角度值当作角速度或反转转向符号。

## 固定 180° 掉头、返回路口与接口兼容

最新版使用原命令 `bash run.sh`，默认读取 `navigation.yaml`，启用进洞、固定 180° 掉头和未探索分支任务。`run_cave_explore.sh` 仍可使用，其独立配置为 `cave_explore.yaml`，两份配置初始内容等效；后续应编辑实际启动入口使用的那份。

`/navi/intent` 严格保留原版 **26 个字段**，没有增加 `mission_phase`、`motion_mode`、`target_yaw_rad` 或 `turn_error_rad`。无需更换 schema、话题或读取示例。内部计算记录可以包含诊断，但发布前会投影回原接口。

掉头时，`valid=true`、`vx_mps=vy_mps=speed_mps=0`，`wz_rps` 为有界转向建议。对准完成但规划器尚未切换时，可以 `valid=true` 且速度全零。`relative_direction_*` 仍是航点相对方位，不是掉头剩余角度；执行端应联合采用同一条消息的速度字段，不按方向角自行补固定前进速度。

原地掉头开始时，将目标锁定为当时定位朝向加 π，默认误差不超过 3° 完成；此后路径跟踪仍随弯道调整朝向。最初的地图坐标系、起点和进洞朝向不随分支切换重置。

任务诊断通过原有 `/navi/planner/status`（`std_msgs/msg/String`）提供，原字段保留，以下为扩展字段；该诊断话题允许增加字段，严格校验其键集合的订阅者需要容许扩展：

| 字段 | 含义 |
|---|---|
| `mission_phase` | `exploring`、`confirming_end`、`turnaround`、`backtracking_to_junction`、`exploring_branch`、`returning`、`return_blocked`、`home_reached` 或 `stopped` |
| `motion_mode` | `track` 或 `turn_in_place`，规划器对本帧的运动模式要求 |
| `target_yaw_rad` | 本帧原地对准的世界坐标航向；普通跟踪时为 `null` |
| `turn_start_yaw_rad` / `turn_locked_target_yaw_rad` | 本轮掉头起始朝向及锁定的反向朝向 |
| `return_goal_kind` / `return_goal_xy` | 回到路口、进入分支或返回起点的目标类别和坐标 |
| `selected_branch_frontier_xy` | 选定的未探索分支前沿 |

`turn_error_rad` 只在内部计算记录中使用，不是对外字段。诊断只用于观察，不要求执行端拼接规划状态和速度消息。`reason`、`planner_reason` 保持字符串类型，但新增任务会产生新的原因值，不是封闭枚举。

确认尽头、路线受阻、回到起点、外部终止、数据过期和任务切换帧均可能输出 `valid=false` 与零建议，原暂停服务及时间检查继续生效。详见 [INTERFACE_COMPAT_20261007.md](INTERFACE_COMPAT_20261007.md) 和 [BRANCH_180_20261007.md](BRANCH_180_20261007.md)。

## 本图场地模式

新增 `run_course.sh`，原 26 字段和发布回调继续使用。只在场地模式启用额外地图/圆弧包络检查，结果会反映在原 `valid`、`reason` 和速度字段。规划诊断新增 `course_*` 字段；原主接口没有增加键。新模式的输出规划时效为 0.50 秒、位姿时效为 0.30 秒、地图时效为 1.0 秒，输出到点门限为 0.05 米，默认速度上限不变。详见 `COURSE_LAYOUT_GUIDE_20261007.md`。
