# Jetson FoundationPose 部署现状与下一步

目标是在 Jetson 上使用 **TensorRT FP32 + ROS 2**：首帧执行一次 `register`，后续进入 tracking，并验证 30 Hz 稳态位姿输出。30 Hz 是开发目标，当前尚未达到。

本文只记录 Jetson 现状和可供下一步开发复用的内容，不再展开重复操作说明。

## 1. 当前状态

### 硬件与相机

- 设备：Jetson AGX Orin Developer Kit，Ubuntu 22.04，ROS 2 Humble，TensorRT 10.3。
- SSH：`nvidia@6.6.7.100`，主机名 `vision`，当前连接正常。
- D435 已连接并由现有 ROS 2 驱动发布：
  - `/cameras/d435/color/image_raw`：约 29.97 Hz；
  - `/cameras/d435/depth/image_rect_raw`：约 29.8 Hz。
- 现有 D435、DDS、teleop 和宿主开发环境保持不变。

### 部署环境

直接复用 Jetson 已有目录和容器，不新建平行环境：

```text
/home/nvidia/foundationpose_scene03
容器：fp_scene03_isaac_ros32
镜像：nvcr.io/nvidia/isaac/ros@sha256:dd032d9aa0a4647460ab83dac734a155234a66fabeb80f9c659e7d4542a1ac94
```

固定源码：

```text
workspace/src/isaac_ros_common
commit：fcf4d9e17f8f0a7f47f1d22d6a18421ce3768c01

workspace/src/isaac_ros_pose_estimation
commit：9caca619bcc9d637b3107e17c1a77132c9d7863b
```

容器已挂载整个 `/home/nvidia/foundationpose_scene03`，宿主与容器内路径一致。

### 模型与输入资产

已下载并校验官方 NGC FoundationPose `1.0.1_onnx`：

```text
models/refine_model.onnx
models/score_model.onnx
```

可用于 `scene_03` 的输入已放在：

```text
data/scene_03/       RGB、原生深度、mask、snapshot
container/scene_03/  容器测试输入
data/model/          KettleBlack mesh 与纹理
```

颜色与 mask 为 848×480，原生深度为 640×480。颜色对齐深度尚未完成，不能直接 resize 原生深度代替。

### TensorRT 构建结果

| 项目 | 状态 |
| --- | --- |
| 严格 FP32、refine batch=1 | 成功 |
| 严格 FP32、注册大 batch refine | 失败 |
| TF32、注册大 batch refine | 失败 |
| FP16、动态 batch 1–42 refine | 失败 |
| score engine | 尚未构建 |
| ROS 2 workspace | 尚未完成构建 |
| Jetson `scene_03` 位姿 | 尚未产生 |
| Jetson tracking / 30 Hz | 尚未测试 |

可复用的 batch=1 诊断 engine：

```text
engines/refine_trt_engine_fp32_batch1_diagnostic.plan
SHA256：1641657235449727fc6dec93ac00d75438c2a1fb548c0378c9099b85d6f648aa
```

它可用于反序列化、execution context 和 tracking 结构开发，**不能代替完整首帧注册 engine**。

当前主要错误为：

```text
Could not find any implementation for node ... Conv + ... Relu
Tactic Device request: ... Available: 7–8 MB
```

构建期间 CUDA 实际可用内存超过 54 GiB，因此不是主机物理内存耗尽。当前问题集中在 TensorRT tactic 分配/记账过程；增加 workspace、启用 TF32 或 FP16 均未解决。

## 2. 下一步可直接复用的开发资产

### Engine 与诊断脚本

现有脚本位于 `scripts/`：

```text
build_refine_fp32_batch1_diagnostic.sh
build_refine_fp32_static42.sh
build_refine_fp32_static42_tf32_diagnostic.sh
build_refine_fp16_dynamic_registration.sh
diagnose_refine_fp32_static42_memory.sh
monitor_cuda_mem_get_info.py
monitor_tegrastats_timestamped.py
```

已有命令、原始日志和结果分别保存在：

```text
commands/
logs/
results/
engines/
```

这些文件可用于后续 TensorRT runtime 对照和回归，不需要重新搭建诊断流程。

### ROS 2 节点结构

Isaac ROS 3.2 源码已包含：

- `FoundationPoseNode`：首帧注册，需要 refine 和 score engine；
- `FoundationPoseTrackingNode`：后续跟踪，只使用 refine engine；
- `Selector`：将首帧注册结果作为后续 tracking 的初始位姿。

可参考：

```text
isaac_ros_foundationpose/launch/isaac_ros_foundationpose_core.launch.py
isaac_ros_foundationpose/launch/isaac_ros_foundationpose_tracking_core.launch.py
```

下一步应建立最小 launch，复用上述三个节点，移除 RT-DETR、重复 RealSense 驱动和非必要可视化。首帧继续使用已有 mask，不先部署 SAM 2。

Selector 使用 RGB、depth、segmentation 和 camera_info 的 exact-time 同步。稳态 30 Hz 测试时应避免周期触发重新注册，首帧注册与后续跟踪分别计时。

## 3. 下一步开发顺序

### P0：完成 FP32 engine

1. 在既有容器内解决大 batch refine 的 TensorRT 构建问题；
2. 生成支持 batch 1–42 的严格 FP32 refine engine；
3. 成功后构建完整注册所需的 FP32 score engine；
4. 验证 engine 反序列化以及 batch=1/batch=42 execution context。

这是当前唯一阻塞后续部署的关键路径。已有 batch=1 engine 可以继续支持接口开发，但不能据此运行完整注册。

### P1：完成最小 ROS 2 首帧注册

1. 构建现有 workspace 中的 `isaac_ros_foundationpose`；
2. 生成并验证 848×480 颜色对齐深度；
3. 使用已有 RGB、mask、mesh 和 camera_info 执行 `scene_03` 首帧 `register`；
4. 保存 4×4 位姿、原始节点输出、overlay 和日志；
5. 独立重复至少 5 次，记录注册延迟。

### P2：接入首帧后的 tracking

1. 用 Selector 将首帧位姿传给 `FoundationPoseTrackingNode`；
2. 接入现有 D435 颜色和已验证的对齐深度；
3. 输出相机系位姿，再通过已签收外参转换到 `base_link`；
4. 输出源时间戳、有效性和失败状态。

### P3：验证 30 Hz

首帧 `register` 单独报告耗时。稳态 30 Hz 统计必须包含：

```text
D435 输入 → 深度对齐 → tracking → base_link 转换 → ROS 2 输出
```

记录逐帧端到端 p50/p95、有效输出频率、超时帧、丢帧、内存、功耗和温度。30 Hz 的每帧预算为 **33.3 ms**；只统计 TensorRT kernel 或 track-only 时间不算通过。

先进行 10 分钟连续测试，通过后再进行 30 分钟稳定性测试。若未达到目标，交付实际完整链路频率和分段瓶颈，不把结果写成 30 Hz 成功。
