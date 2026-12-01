# Jetson FoundationPose 使用说明

## Jetson 提供什么

Jetson 运行已知 KettleBlack mesh 的 FoundationPose 服务：输入是既有 D435 的 RGB-D，coordinator 管理 native registration 与 tracking graph。系统不在画面中搜索任意物体，SAM 在 workstation 运行而不在 Jetson，服务也不控制机器人。

服务提供两种调用。一次性 `RecognizeFrame0`：冻结一张 RGB-D、做一次 registration，成功返回前 native graph drain。persistent `Initialize`：完成 registration 后把 seed 交给同 session 的 tracking，持续发布 Observation，直到 StopSession 后 drain。

## 使用前准备

- 既有 D435 驱动与容器 `fp_scene03_trt107_isaac_ros32` 已在运行；本服务在同一个容器内执行，不启动第二个相机驱动。
- 当前 isolated `kettleblack.json` 绑定 **848×480@30 彩色流与完整 CameraInfo 标定**，Depth 为 640×480。启动识别前必须核对实际 CameraInfo 与 pinned calibration 完整匹配，不能只检查分辨率。若相机当前输出 640×480 彩色流，应在明确的维护窗口内仅调整本次 camera 进程，并保持 `publish_tf=false`；标定仍不匹配时停止，不绕过校验。
- 物体米制 mesh、相机标定与 strict FP32/noTF32 TensorRT engines 已在服务端配置中就位。
- Workstation 已加载与 Jetson 一致的 `fp107_interfaces`，两侧使用相同的 DDS domain。
- 相机帧经 shared-memory transport 到达容器，要求进程以 uid/gid 1000 运行，与 host 相机进程同 uid；下面的启动命令已按此执行。

## 启动服务

在同一个既有容器内启动 coordinator：

```bash
FP107_INSTALL=/home/nvidia/foundationpose/results/object-pose-session-20261125T150259Z-executor/install

docker exec -u 1000:1000 fp_scene03_trt107_isaac_ros32 \
  bash --noprofile --norc -c "
    source /opt/ros/humble/setup.bash
    source /home/nvidia/foundationpose/workspace/install/local_setup.bash
    source $FP107_INSTALL/local_setup.bash
    unset NVIDIA_TF32_OVERRIDE
    export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
    exec ros2 launch fp107_object_perception object_perception.launch.py \
      configuration:=$FP107_INSTALL/share/fp107_object_perception/config/kettleblack.json
  "
```

入口是 package 的 launch 文件 `object_perception.launch.py`，它只启动 coordinator，不启动或重配相机；收到 Initialize 请求后才创建 native graph。`FP107_INSTALL` 只需定义一次；当前 persistent 命令使用上述 isolated install。

## Workstation 怎样调用

一次性静态测量：按 [FoundationPose 使用 skill](../../.pi/skills/foundationpose-usage/SKILL.md) 构造 client 与本次 prompt，调用 `recognize_frame0()` 或 CLI；每次测量使用新 snapshot 与新 prompt，成功后服务端已 drain。

```text
新 snapshot → 新 prompt → SAM → registration → drain → position/quaternion
```

rollout 持续位姿：按[sim2real 位姿接口](object_pose.md) 使用 `ObjectPoseAdapter`；结束或 reset 时由 caller 通过 client 停止并清理 session。

```text
initialize_frame0() → registration → seed handoff → first tracking（初始化成功）
      → rollout 每拍 read_object_pose()（本地最新观测，新 sequence）
      → reset / close：停止 session 并 drain
```

## 返回与停止

两种调用返回的位姿约定相同：position 单位 m，quaternion 为 xyzw 顺序，参考点是 original object mesh root（original_mesh_origin），输出坐标系是配置的 `base_link`。persistent `Initialize` 在首条有效 tracking 后初始化成功，之后 read 只接受新 sequence；调用方显式停止 session（reset/close）后，服务端 drain。一次性 `RecognizeFrame0` 成功返回时已完成 drain。

`freshness_verified` 始终为 `False`：返回的位姿不构成 freshness 证明、accuracy 结论或运动授权。

## 失败与恢复

新 session 需要新 snapshot 与新 prompt，旧帧的 prompt 会被拒绝。实际 CameraInfo 与配置中的完整标定不一致时，服务在 snapshot 和 SAM 之前报 `InitializationFailed: current CameraInfo changed (full calibration mismatch)`；应恢复匹配的相机配置后新建 session，不能忽略该错误。异常或 reset 之后重新初始化；旧位姿不能当作新结果继续使用。

## 当前使用限制

真实短测已跑通 persistent 链路，但每拍 30 Hz 的新观测覆盖与完整 latency 尚未满足：一次 300 拍读取中 281 拍拿到新观测、19 拍因无更新被拒绝，RGB header 到同机接收的 p95 为 69.221 ms。动态精度与长期稳定性未验证。
