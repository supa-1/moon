# Jetson 视觉模块

这一版把原来的 YOLO / SAM2 / 深度计算共享线程改成同步单帧处理。默认只需 YOLO 和框内深度聚类即可给出三维位置；SAM2 是可选增强。视觉模块不会控制电机、发送 USB 指令或执行手眼坐标转换。

## 对外接口

从工程的 `jetson` 目录运行：

```python
from arm_vision import VisionSystem

with VisionSystem(device="auto", segmentation="bbox") as vision:
    observation = vision.observe()
    if observation is not None:
        xyz_m = observation.position_m
        # 相机坐标：X 向右、Y 向下、Z 向前；单位米。
        # USB bridge 只在控制器 READY 且固定观察姿态稳定时采样。
```

接口：`start()`、`observe() -> Observation | None`、`close()`。也支持 `config_path="vision.json"`、`target_class_id=...`。单个实例只从一个线程调用。

`Observation` 包含：

| 字段 | 含义 |
|---|---|
| position_m | 相机坐标三元组，米；没有额外变换 |
| captured_monotonic | 曝光时刻映射到 Python monotonic，不是推理完成时刻 |
| frame_number / target_id | RGB 帧号 / 当前空间关联目标 ID |
| confidence | 检测分数与深度质量的启发式组合，不是抓取成功概率 |
| normal | 局部三维平面法向量，朝相机；非平面/退化时为 None |
| width_m | 当前有效深度表面的投影跨度，不是夹爪开度 |
| class_id / class_name / bbox_xyxy | 检测信息 |
| valid_pixels | 用于定位的有效深度点数 |

正对相机的平面法向量约为 `(0, 0, -1)`。这里只提供几何信息，不自动生成姿态或接近动作。

## 数据一致性与失效

每次 `observe()` 获取一个 `FrameBundle`：RGB、depth、内参、曝光时间、帧号。检测、分割和三维计算全部消费该 bundle，不使用旧掩码，不把不同帧的深度拼接到掩码上。缺目标、深度无效、超时、重复帧、同步失败或帧龄超限时立即清空 `last_observation` 并返回 None；异常先清空结果再向调用者抛出。

默认允许 RGB 与 depth 曝光时间差不超过 15 ms（30 fps 时小于半个帧周期）。每个包保留原始设备时间，按时间匹配而非假定两个传感器序号相同。队列有界，优先最近匹配对；`getTimestamp()` 与 `dai.Clock.now()` 的差用于恢复采集年龄，所以旧队列包不会伪装为新帧。

默认最大帧龄 0.75 s，采集后及推理后都检查；慢 SAM2 若超限，结果会被丢弃。需要放宽时同时核对 USB bridge 的帧龄设置，固定观察姿态下可配置为 2.0 s。不能把帧龄放宽当作运动场景补偿。

目标按同类别、IoU/中心距关联；目标消失或改选后分配新 ID。没有跨目标 EMA。ID 只是空间关联，不是身份识别：同类别目标遮挡交叉时仍需场景验证。

## 相机与内参

运行目标是 DepthAI **2.29.x**。驱动拒绝 3.x，不自动改装 JetPack 的 PyTorch、torchvision 或 OpenCV。

RGB 使用 DepthAI `Camera` 节点的 `setSize(640,360)` 与 `setMeshSource(CALIBRATION)`；双目用 720P、左右一致性检查、extended disparity，`StereoDepth.setDepthAlign(CAM_A)` 和 `setOutputSize(640,360)`。两条输出均为相同 16:9 视场配置，RGB 焦距锁为 EEPROM 标定焦距。代码不再采用 4:3 preview 隐式裁剪配上独立 resize 的深度图。

采用 SDK 默认标定 K，不设置 alpha：RGB 校正 mesh、depth 投影和反投影内参都来源于同一 `CalibrationHandler`。不在主机再次 remap depth，也不混入另一个 `getOptimalNewCameraMatrix`。输出实际大小不匹配会报错，不尝试通过 resize 掩盖问题。相机启动后 `camera.calibration_info` 保存尺寸、profile、相机 ID、焦距、K、D、来源；`--camera-only` 会打印此快照。

**原始 `calibration/camera_calibration.npz` 是 640×480 标定，只为保留原始材料，默认禁用。** 它不能直接用于新的 640×360 管线；显式加载也会因尺寸或 profile 不匹配被拒绝。默认使用设备 EEPROM。

可选新标定要求分辨率、profile、原始图像空间、相机 ID、焦距全部一致。自定义 K/D 仅更改 RAM 中 CAM_A 的内参/畸变条目，同时提供给 RGB 校正和 depth 对齐；不刷写 EEPROM，不更改双目/相机外参。不提供从旧 640×480 内参猜测新标定的自动换算。

实现参考：

- [Luxonis RGB / depth 对齐示例（2.x 节点与默认/可选 alpha 配置）](https://raw.githubusercontent.com/luxonis/depthai-python/v2.24.0.0/examples/StereoDepth/rgb_depth_aligned.py)
- [官方 RGB Depth Aligned 文档：输出尺寸与同步要求](https://docs.luxonis.com/software/depthai/examples/rgb_depth_aligned)
- [官方 CameraProperties：calibration mesh 和可选 calibAlpha](https://raw.githubusercontent.com/luxonis/depthai-shared/main/include/depthai-shared/properties/CameraProperties.hpp)

这些 API 和配置已按官方材料核查，但此交付没有连接相机。必须在具体 OAK-D Pro、DepthAI 2.29 和 JetPack 环境用边缘叠图、棋盘及已知距离复核实际内参/投影匹配；主机合成测试不替代硬件几何验收。

## 深度定位

默认 bbox 模式对框边缘内缩，在中心区域选深度主峰，限制深度范围并选连通区域，排除零深度、离群值和大部分背景。SAM2 模式在同一帧分割后再做同样的深度过滤。定位点选择真实有效像素，避免空洞/环形物体中心落在无深度区域；局部法向量由三维米制点的 PCA 求得，不再用毫米 Sobel 梯度除焦距。

透明/反光物体、框中心为背景、同深度相连物体、非常倾斜表面等仍可能定位失败或选错表面。默认工作深度 0.2–2.0 m 是软件过滤范围，实际最近测距能力取决于相机双目配置。返回的物体表面点不是经过碰撞、可达性和夹持验证的抓取规划。

## 配置示例

```json
{
  "vision": {
    "max_frame_age_s": 0.75,
    "sync_tolerance_s": 0.015,
    "target_class_id": null,
    "yolo_confidence": 0.4,
    "min_depth_m": 0.2,
    "max_depth_m": 2.0,
    "calibration_path": null
  }
}
```

模型路径可在 JSON 中指定；相对路径相对于 JSON 所在目录。完整配置见 `config.py`。Python 模块默认权重为包内 `models/yolo.pt`、`models/sam2.pt`。原模型权重未修改。

## 运行与验证

```bash
# 以下命令在 jetson 目录；会打开相机，但不会让机械臂运动
python -m arm_vision.pipeline --camera-only
python -m arm_vision.pipeline --segmentation bbox --device auto
python -m arm_vision.pipeline --segmentation bbox --headless --frames 10
python -m arm_vision.pipeline --segmentation sam2 --device cuda:0
python -m arm_vision.pipeline --config vision.json

# 主机离线测试：只需要 NumPy，不开相机、不加载 torch/SAM2
python -m unittest discover -s ../tests -p 'test_vision*.py' -v
```

`auto` 有 CUDA 则使用 CUDA，否则使用 CPU；CPU 能完成 bbox 定位流程，但处理过慢仍会触发帧龄保护。SAM2 按官方包独立安装，模块只在 `segmentation="sam2"` 时导入，不再引用丢失的旁边源码目录。依赖安装按工程部署说明保留 JetPack 匹配版本。

旧 `debug/*.py` 入口已明确停用并提示新命令；`pipeline.py --no-sam2` 保留为 bbox 模式别名。

重新标定使用 9×6 内角点、25 mm 方格棋盘。采集明确禁用 RGB mesh，避免对已校正图像重复标定：

```bash
python -m arm_vision.calibration.calibrate_camera --mode capture --directory calibration_new
python -m arm_vision.calibration.calibrate_camera --mode compute --directory calibration_new --output calibration_new/camera_640x360.npz
python -m arm_vision.calibration.calibrate_camera --mode validate --output calibration_new/camera_640x360.npz
```

采集按 C 保存、Q 退出，至少 15 张不同位置和角度；默认目标 25 张。compute 计算正确的像素 RMS，并拒绝 RMS 超过 1 px 的结果。validate 只验证文件/schema；不是物理精度测试。新文件须通过配置显式启用，并重新核验目标边缘叠图和已知 XYZ 尺寸。重投影误差不代表深度精度，也不代表机械臂定位精度。
