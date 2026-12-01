---
name: foundationpose-usage
description: 在 robot-perception 中直接使用一次性 robot-recognize-frame0/RecognitionClient.recognize_frame0，或使用 persistent ObjectPoseAdapter.initialize_frame0/read_object_pose 获取 KettleBlack 物体位姿。用户要求 frame0 registration、持续物体位姿或包装现有 FoundationPose 接口时使用。
---

# FoundationPose 两个使用入口

直接调用现有 wrapper，不新增识别、ROS、SE(3) 或 session 适配层。一次性 frame0 与 persistent live session 是两条不同路径。

## 共同前提

Jetson coordinator/native、D435 publisher 和匹配当前 wire schema 的 `fp107_interfaces` 已由部署方启动。当前 KettleBlack 的 D435 publisher、coordinator/native 与 Workstation client 均使用 `ROS_DOMAIN_ID=0`；client 不启动服务或相机，也不控制机器人。

### 相机启动设置

部署方启动或重配 D435 时使用以下 requested profile 和 TF 设置：

```bash
-p publish_tf:=false \
-p rgb_camera.color_profile:=848,480,60 \
-p depth_module.depth_profile:=640,480,60
```

RGB 为 848×480，Depth 为 640×480；60/60 是请求 profile，实际输入率可以波动。两路完整 `CameraInfo` 必须与当前 `kettleblack.json` 的 pinned calibration 匹配，不能只核对分辨率。出现 `full calibration mismatch` 时停止初始化并修正相机配置，不绕过校验。

D435、Jetson coordinator/native 和 Workstation client 使用相同 domain 与 RMW：

```bash
export ROS_DOMAIN_ID=0 ROS_LOCALHOST_ONLY=0
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

Workstation 另外使用本机 Fast DDS profile；不要把该 Workstation 路径套用到 Jetson：

```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/daisy/robot-perception/config/cameras/d435/fastdds_workstation.xml
```

不要修改或停止 domain 0 的 robot/teleop。

在既有容器 `fp_scene03_trt107_isaac_ros32` 内，Jetson coordinator 使用以下 isolated install 和配置，进程以 uid/gid 1000 运行：

```bash
FP107_INSTALL=/home/nvidia/foundationpose/results/object-pose-notf-build-20261126T113142Z-executor/install
source /opt/ros/humble/setup.bash
source /home/nvidia/foundationpose/workspace/install/local_setup.bash
source "$FP107_INSTALL/local_setup.bash"

ros2 launch fp107_object_perception object_perception.launch.py \
  configuration:="$FP107_INSTALL/fp107_object_perception/share/fp107_object_perception/config/kettleblack.json"
```

该配置包含 native `publish_tf=false`。启动上述命令的 shell 同样需要 domain 0 和 Fast DDS 环境；不要启动第二个 D435 或第二个 `/fp107` coordinator。

每次初始化使用新 prompt directory，并根据本次 frozen snapshot 提供 box 或 labelled points。旧 snapshot、prompt、mask 和位姿不能作为新测量。

共享构造代码：

```python
import os
from pathlib import Path
import tempfile

from robot_perception.object_recognition import (
    CurrentSnapshotPrompt, Frame0Limits, RecognitionClient, Sam2Config, Sam2Provider,
)
from robot_perception.object_recognition.ros import RosTransport

limits = Frame0Limits(timeout_s=240.0, mask_timeout_s=120.0, cleanup_timeout_s=15.0)
sam = Sam2Provider(Sam2Config(
    python_executable=os.environ['SAM2_PYTHON'],
    source_dir=os.environ['SAM2_SOURCE'],
    checkpoint=os.environ['SAM2_CHECKPOINT'],
    timeout_s=limits.mask_timeout_s,
))
prompt_dir = Path(tempfile.mkdtemp(prefix='fp107-')) / 'prompt'
provider = CurrentSnapshotPrompt(sam, prompt_dir)
client = RecognitionClient(RosTransport(namespace='/fp107'))
```

`prompt_dir` 在 provider 创建时必须尚不存在。服务冻结图像后，根据该目录中的 `snapshot.ppm` 和 `snapshot.json` 创建匹配的 `prompt.json`。

## 一次性 frame0

用于任务初始化或一次静态测量。它执行 snapshot → SAM → registration → drain，返回 `Frame0Result`，不建立 live session。

```python
try:
    result = client.recognize_frame0('KettleBlack', provider, limits=limits)
    position_xyz_m = result.pose.position
    quaternion_xyzw = result.pose.quaternion_xyzw
finally:
    client.close(timeout=limits.cleanup_timeout_s)
```

不写 Python 时使用 console entry `robot-recognize-frame0`，对应 `robot_perception.object_recognition.frame0.cli:main`：

```bash
robot-recognize-frame0 \
  --namespace /fp107 \
  --prompt-dir "$FP107_PROMPT_DIR" \
  --sam-python "$SAM2_PYTHON" \
  --sam-source "$SAM2_SOURCE" \
  --sam-checkpoint "$SAM2_CHECKPOINT" \
  --timeout 240 --mask-timeout 120 --cleanup-timeout 15
```

不要在 30 Hz rollout 中逐拍调用一次性 registration。

## Persistent live session

用于初始化一次后持续读取当前位姿。`initialize_frame0()` 等 first tracking 到达后返回，session 保持运行；`read_object_pose()` 只读取本地最新 Observation，不触发模型或服务端工作。

```python
from robot_perception.object_recognition import ObjectPoseAdapter, RepeatedObservation

adapter = ObjectPoseAdapter(client, limits=limits)
try:
    first = adapter.initialize_frame0(provider)
    current = adapter.read_object_pose()  # 可再次消费 first tracking 一次
    position_xyz_m = current.position_xyz_m
    quaternion_xyzw = current.quaternion_xyzw
    sequence = current.sequence
    # 后续每拍继续 read_object_pose()；无新 sequence 时捕获 RepeatedObservation。
    client.reset(first.result.session, timeout=limits.cleanup_timeout_s)
finally:
    client.close(timeout=limits.cleanup_timeout_s)
```

首次 read 之后的成功读取必须有更高 sequence；没有更新时抛 `RepeatedObservation`，未初始化或重测失败时抛 `Unavailable`。不得把这些异常当作返回旧位姿的理由。

## 返回与验证边界

两种路径的 position 单位均为 m，quaternion 均为 `xyzw`，坐标约定为 `base_link` / `original_mesh_origin`，`freshness_verified=False`。物体位姿不是 grasp point、精度认证或运动授权。

最小离线检查：

```bash
PYTHONNOUSERSITE=1 PYTHONPATH=src python3 -B -c \
  'from robot_perception.object_recognition import RecognitionClient, ObjectPoseAdapter'
```

若 `tests/` 存在，运行当前 installed-wheel tests；不要恢复已删除测试，不默认执行 300 拍、性能验收、native rebuild 或真实硬件测量。
