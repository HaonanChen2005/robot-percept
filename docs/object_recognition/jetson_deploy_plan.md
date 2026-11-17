# Jetson FoundationPose 部署现状

本文只说明 Jetson 上已经完成的 FoundationPose 部署、当前可复用资产和尚未完成的现场工作。测试脚本、诊断过程和日志不并入部署主线，统一列在文末。

当前状态是：**严格 FP32 的 FoundationPose 已在 Jetson 上完成 TensorRT 与 ROS 2 部署，`scene_03` 离线首帧注册、后续 tracking、`base_link` 转换和 ROS 2 输出已经跑通，离线稳态 30 Hz 稳定性测试通过。当前 D435 图像已完成首帧注册，并执行一次 9.5 秒 live diagnostic；其实测延迟、输出率和壶身深度一致性均未通过现场验收。**

## 1. 运行环境

- 设备：Jetson AGX Orin Developer Kit。
- 系统：Ubuntu 22.04、ROS 2 Humble、L4T R36.4.4、CUDA 12.6。
- 部署根目录：`/home/nvidia/foundationpose_scene03`。
- 当前容器：`fp_scene03_trt107_isaac_ros32`。
- 当前推理运行时：TensorRT **10.7.0.23**，挂载在容器内 `/opt/tensorrt-10.7.0.23`。
- 当前开发与安装目录：`/home/nvidia/foundationpose_scene03/trt107_eval`。

TensorRT 10.7 只用于隔离部署，不替换宿主机运行环境。部署根目录在容器内以只读方式复用，`trt107_eval` 单独以可写方式挂载。原 TensorRT 10.3 容器、模型和 engine 均保留，不与当前运行时混用。

Isaac ROS 源码固定在以下版本：

```text
isaac_ros_common
fcf4d9e17f8f0a7f47f1d22d6a18421ce3768c01

isaac_ros_pose_estimation
9caca619bcc9d637b3107e17c1a77132c9d7863b
```

以上是上游基线版本；当前部署修改保存在 `trt107_eval/workspace` 中。

## 2. FoundationPose 模型如何部署

Jetson 当前不直接加载 PyTorch `.pth` checkpoint。部署使用官方 NGC FoundationPose `1.0.1_onnx` 模型，并已在 Jetson 上生成 TensorRT engine；正常运行时直接反序列化 `.plan` 文件，不在每次启动时重新构建。

原始 ONNX 模型位于：

```text
models/refine_model.onnx
models/score_model.onnx
```

当前 engine 使用保持外部形状不变的 de-fusion ONNX 构建。该处理只调整 TensorRT 图融合边界，不改变权重、输入输出接口、候选数量或推理精度。已检查原始与处理后 ONNX 的输出一致性。

当前实际加载的 engine 为：

| Engine | 路径 | 输入 profile | 用途 |
| --- | --- | --- | --- |
| Refine | `trt107_eval/engines/refine_trt107_fp32.plan` | batch min/opt/max = 1/1/42 | 首帧注册及 batch=1 tracking |
| Score | `trt107_eval/engines/score_trt107_fp32_workspace4096.plan` | batch min/opt/max = 1/252/252 | 首帧对全部 252 个候选统一评分 |

两个 engine 均为严格 FP32，并使用 `--noTF32` 构建。输入名称为 `input1`、`input2`，每个输入形状为 `[N,160,160,6]`。首帧注册使用 refine 和 score；进入 tracking 后只使用 refine engine 和上一帧位姿，不重复执行完整候选评分。

对象模型使用：

```text
trt107_eval/assets/triangle_mesh/KettleBlack.obj
trt107_eval/assets/triangle_mesh/KettleBlack.jpg
trt107_eval/assets/triangle_mesh/KettleBlack.mtl
```

该隔离 OBJ 保留三角形和材质信息，移除不参与面渲染的 line primitives。原始对象资产仍保留在 `data/model/`。

## 3. ROS 2 链路如何部署

当前链路由 `Selector`、`FoundationPoseNode` 和 `FoundationPoseTrackingNode` 组成：

```text
首帧 RGB + 颜色对齐深度 + 当前 mask + CameraInfo + OBJ
    → Selector
    → FoundationPoseNode
    → refine + score，252 个候选，refine_iterations=5
    → 初始位姿

后续 RGB + 颜色对齐深度 + CameraInfo + 上一帧位姿
    → FoundationPoseTrackingNode
    → batch=1 refine
    → 原始 OBJ 坐标系位姿
    → base_link 转换
    → ROS 2 输出
```

`scene_03` 首帧直接使用已有 mask，当前离线链路不依赖 SAM 2 或 RT-DETR。D435 现场注册不复用该旧 mask：`capture117` 使用同一 RGB 的 GrabCut 候选，经图像复核后仅保留最大 8-connected component，得到 24,534 像素的 `mask121` 并删除 8 个非目标连通域共 114 像素。后续 live tracking 只使用注册位姿和当前 RGB/depth/CameraInfo，不订阅 mask，也不把 `mask121` 套用到新帧。

现场运行继续使用唯一既有 D435 驱动，640×480@30、原 ROS domain 与 DDS 配置不变。当前实测节点是编译后的 C++ `realsense2_camera_node`，没有为 FoundationPose 启动第二个相机驱动。

深度对齐已经在部署链路中实现。它使用标定参数将原生深度像素 footprint 投影到颜色相机，通过像素平面与颜色射线求交及最近正深度 z-buffering 生成颜色对齐深度；不使用直接 resize，也不进行 hole filling。稳态链路使用 GPU alignment 和每帧 GPU image transport。

位姿输出区分两个坐标约定：

- 内部 `TensorList` 保留网络输出的 mesh-AABB-centered 位姿，用于 tracking 反馈。
- 对外 `Detection3D` 使用原始 OBJ/URDF 坐标系，转换为 `T_camera_original = T_camera_centered * Trans(-mesh_center)`。
- 集成输出再通过已签收的固定头部外参转换到 `base_link`，同时保留源时间戳、有效性及失败状态。

当前稳态运行使用独立 component executor、latest-frame 数据策略和应用内 GXF 调度配置。评估可执行文件还包含一个 process-local 的上游 RMW 通知修复；系统 DDS 实现和全局库未替换。

## 4. 已部署并可复用的内容

- ROS 2 workspace：`trt107_eval/workspace`，包含 `isaac_ros_foundationpose`、`gxf_isaac_foundationpose` 和 `fp107_runtime`。
- FoundationPose 参数：`isaac_ros_foundationpose/config/foundationpose_model_config.yaml`。
- Tracking GXF 配置：`isaac_ros_foundationpose/config/nitros_foundationpose_tracking_node.yaml`。
- 离线输入：`trt107_eval/assets/replay/scene_03/`，包括 20 帧 RGB、20 帧原生深度、首帧 mask 和 snapshot。
- 固定头部外参：`trt107_eval/assets/replay/extrinsics_base_link_20261110.json`。
- 原始 OBJ 位姿、`base_link` 位姿及逐帧有效性输出已经接入。
- 部署版本清单：`deploy/runtime_manifest.json`；当前模型、engine、mesh 与外参校验：`deploy/active_assets.sha256`。
- 上游本地修改：`deploy/patches/isaac_ros_pose_estimation.patch`，已在干净的固定 commit checkout 上通过 apply 和逐文件一致性检查。

部署根目录的 `main` 分支已创建初始 commit `03c760a8836a387476f857fd52440ac23f2557ef`。该提交包含 373 个 tracked paths、两个固定 commit 的 submodule gitlinks 和 161 个 Git LFS objects；自定义 ROS 2 源码直接纳入根仓库，上游本地修改由 patch 保存。Build/install、TensorRT distribution、downloads、缓存和逐帧 endurance payload 不纳入版本库。当前尚未配置 remote，也未 push。

一次性脚本、旧实验、被替代的 replay、临时 live build 和中间日志已移动到部署根目录外的 `/home/nvidia/foundationpose_scene03_intermediate_20261117`。本次 move-only 清理保留 591 个路径，共 2.59 GB；`MANIFEST.json` 与 `MOVED_FILES.jsonl` 记录原路径和恢复位置，没有永久删除数据。清理后根 `scripts/` 保留 4 个通用构建、de-fusion 和监控脚本，`trt107_eval/scripts/` 保留 21 个环境、构建、验证、注册、replay 和 endurance 入口。当前 TensorRT distribution 与 ROS build/install 仍在原位置，因为运行组件直接引用其中的二进制和库。

接入新场景时，可以复用当前 TensorRT engines 和 ROS 2 节点结构，但必须提供该场景的 RGB、已标定深度、CameraInfo、当前首帧 mask 和正确对象 mesh。不得把 `scene_03` 的旧 mask 或位姿直接用于当前现场图像，也不需要因更换输入帧而重新构建 engine。

## 5. 已完成的验证与实测结果

### 5.1 TensorRT 与离线 replay

- 两个 TensorRT 10.7 engine 均通过反序列化、execution context、输入输出形状和数值检查。
- `scene_03` 首帧注册已独立重复 5 次，输出为一致且有限的 4×4 位姿。
- 原始 OBJ 坐标系的位姿输出和投影已经检查；投影一致性不等同于独立 6D 位姿精度。
- 首帧注册单独计时，不计入稳态 tracking 的 33.3 ms 帧预算。

离线 registration → tracking → `base_link` → ROS 2 输出链路完成以下独立稳定性测试：

| Run | 有效输出 | 输出率 | p50 / p95 延迟 | 超过 33.3 ms |
| --- | ---: | ---: | ---: | ---: |
| `replay39_postreboot_10m_1` | 18,000 | 30.0 Hz | 26.051 / 27.511 ms | 21 |
| `replay40_postreboot_10m_2` | 18,000 | 30.0 Hz | 26.256 / 27.565 ms | 15 |
| `replay41_postreboot_10m_3` | 18,000 | 30.0 Hz | 26.068 / 27.505 ms | 14 |
| `replay42_postreboot_30m` | 54,000 | 30.0 Hz | 26.185 / 27.695 ms | 69 |

四次测试合计 108,000 个有效 steady 位姿，无 steady source/output loss；合并 p50/p95 为 **26.156/27.620 ms**，p99/max 为 **28.259/64.649 ms**。119 次超时全部保留，占 0.110%。这些延迟从离线 replay 的既定 release 时间计至独立 ROS 2 subscriber receipt，包含当前帧准备、tracking、坐标转换和 ROS 2 delivery，**不包含现场相机 acquisition 延迟**。

### 5.2 当前 D435 帧的首帧注册

当前 `capture117` 包含清晰可见的水壶，RGB/depth acquisition timestamp 相差 17.090 µs。经过图像复核的 [`mask121`](assets/jetson_live/mask121_overlay.jpg) 保留了壶盖、壶身和把手材料及把手孔背景；mask 内 aligned-depth 有效像素为 21,856/24,534，即 89.085%。当前几何的 Python、C++ CPU 和 GPU 对齐结果一致，factory depth→color transform 与既有签名几何差值为 0。Mask 方法与 source stamp 见 [`mask121_metadata.json`](assets/jetson_live/mask121_metadata.json)。

Registration122 保持 strict FP32/noTF32、`refine_iterations=5` 和全部 252 个候选。Input publication→独立 Python ROS Detection receipt 为 **12.632485 s**；这是对已采集帧的延后处理时间，**不是 camera acquisition→first-pose latency**。原始 OBJ 位姿及 frame contract 检查通过，进程 clean exit。

![当前帧 registration122 的 original-mesh 投影](assets/jetson_live/registration122_overlay.png)

投影 IoU 为 0.872341，overlap depth 的 median signed/absolute residual 为 1.334/3.837 mm，但 p95 absolute residual 达 88.863 mm。该投影可支持 diagnostic tracking 初值，不能关闭深度正确性问题或证明 6D accuracy。机器可读数据见 [`registration122_diagnostics.json`](assets/jetson_live/registration122_diagnostics.json)。

### 5.3 一次 9.5 秒 live diagnostic

LiveTracking127 以 registration122 为初值，在 fresh `capture125` 确认未见相机/目标相对运动后运行一次，未重复使用旧 mask。首/中/末 seq 0/114/241 的抽样投影未明显脱离水壶或跳到夹爪；223 组 paired outputs 全部 finite/rigid，submitted/published/independent received 为 **223/223/223**，无 missing、duplicate 或 re-registration。

![Live tracking 首、中、末 original-mesh 投影](assets/jetson_live/tracking127_overlays.jpg)

相对 registration 的最大平移为 2.650 mm、最大转角为 1.263°，这只支持短窗数值与抽样视觉连续性。Body-depth correctness 仍未通过，位姿也未用于机器人控制。

| 实测阶段 | p50 | p95 | max |
| --- | ---: | ---: | ---: |
| **Acquisition→independent receipt** | **67.563 ms** | **83.458 ms** | **239.324 ms** |
| RGB acquisition→C++ callback，242 帧 | 35.121 ms | 37.088 ms | 40.855 ms |
| Acquisition→SDK arrival，267 条 metadata | 31.737 ms | 32.246 ms | 34.179 ms |
| SDK arrival→RGB callback | 3.405 ms | 5.221 ms | 8.284 ms |
| Current-frame preparation | 4.012 ms | 5.080 ms | 7.518 ms |
| RGB callback→model submit，含 pending wait | 4.100 ms | 14.145 ms | 155.501 ms |
| Model submit→paired matrix/Detection | 27.867 ms | 34.916 ms | 176.529 ms |
| Observation publish→independent receipt | 0.294 ms | 0.440 ms | 1.123 ms |

![离线与现场延迟及输出率对比](assets/jetson_live/latency_summary.svg)

固定 9.5 秒窗口的有效输出率为 **23.474 Hz**，低于 29.9 Hz；223/223 输出超过 33.3 ms，p95 也明显超预算。RGB source rate 为 25.437 Hz。242 个 RGB callbacks 中，17 个没有 ≤1 ms 的已到达 depth pair，2 个在提交前被最新帧替换，共 19 个 pre-submission drops，均已逐帧入账；它们与 source frame-counter gaps 分开统计。不同阶段的 quantile 不应直接相加，submit→paired output 也不是纯 TensorRT kernel 时间。完整数据见 [`tracking127_analysis.json`](assets/jetson_live/tracking127_analysis.json)。

### 5.4 尚未解决的壶身深度一致性

Residual 定义为 `rendered color-Z − measured aligned color-Z`。区域统计表明长尾位于壶身宽面，而不是仅由稀疏轮廓误差造成：

| 当前图像 ROI | 有效 overlap pixels | median absolute | p95 absolute | >50 mm pixels |
| --- | ---: | ---: | ---: | ---: |
| Lid core | 3,819 | 3.298 mm | 7.906 mm | 0 |
| Body core | 2,047 | **34.806 mm** | **193.621 mm** | **847** |
| Handle ROI | 1,325 | 3.676 mm | 11.230 mm | 0 |

![壶盖、壶身和把手的深度残差诊断](assets/jetson_live/residual124.png)

盖和把手的毫米级一致性不支持简单的全局深度偏移解释，但现有证据尚不能区分壶身光学 depth 失真、mesh 表面差异或局部 pose 偏差。不得通过删除长尾、填 depth 或调整外参来隐藏该问题。区域与行带统计见 [`residual124_diagnostics.json`](assets/jetson_live/residual124_diagnostics.json)。

## 6. 尚未完成的现场工作

- 9.5 秒 diagnostic 已真实跑通现场数据链，但 **performance FAIL**：p95 83.458 ms、有效输出率 23.474 Hz，未开始 10 分钟×3 或 30 分钟现场稳定性测试。
- RGB acquisition→C++ callback 的 p50/p95 已达 35.121/37.088 ms，输入链路本身已超过 33.3 ms；SDK arrival、source gaps、depth pairing 和 model execution 需要分别优化，不能只改 output transport。
- 当前 D435 节点已经是 C++。若改用更新实现，需要在相同 640×480@30、单驱动和原 DDS 条件下先比较 SDK arrival、ROS ingress、source rate 和 frame-counter gaps，不能预设它能单独实现全链路 30 Hz。
- Body-core depth disagreement 仍是独立的 correctness blocker；有限位姿、稳定 overlay 和完整 paired outputs 都不能替代 surface/depth 与 ground-truth 验证。
- 新的现场优化或回归必须先通过短窗检查，之后才能重新开始 10 分钟×3；全部通过后才允许 30 分钟测试。
- 当前结果不证明 millimeter/degree 级位姿精度；独立精度结论仍需 ground truth。
- `base_link` 结果只适用于当前签收的固定头部外参，不能自动外推到其他相机安装状态。

## 7. 测试、诊断与日志的独立位置

以下内容属于验证和维护资料，不是部署主链路：

```text
trt107_eval/scripts/       测试、复现和维护脚本
trt107_eval/diagnostics/   数值、坐标、runtime 和配置诊断
trt107_eval/logs/          构建、运行及诊断日志
trt107_eval/performance/   原始性能数据与稳定性报告
```

最终离线与现场汇总分别位于：

```text
trt107_eval/performance/STABILITY_REPORT.md
trt107_eval/live/LIVE_RESULT.md
trt107_eval/live/PREFLIGHT_RESULT.md
```

部署版本恢复与校验入口位于：

```text
README.md
deploy/runtime_manifest.json
deploy/active_assets.sha256
deploy/apply_upstream_patch.sh
deploy/verify_active_assets.sh
trt107_eval/scripts/build_engines.sh
trt107_eval/scripts/validate_engines.sh
```

`build_engines.sh` 和 `validate_engines.sh` 分别写入新的 `engines/rebuild_<run-id>/` 与 `diagnostics/engine_validation_<run-id>/`，不会覆盖已验收 engine 或历史数值证据。清理后的入口已通过语法、参数、TensorRT distribution 和组件链接检查；本次整理未重新构建 engine，也未重新执行完整 numerical validation。
