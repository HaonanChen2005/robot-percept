---
name: foundationpose-usage
description: 在 robot-perception 中直接使用一次性 robot-recognize-frame0/RecognitionClient.recognize_frame0，或使用 persistent ObjectPoseAdapter.initialize_frame0/read_object_pose 获取 KettleBlack 物体位姿。用户要求 frame0 registration、持续物体位姿或包装现有 FoundationPose 接口时使用。
---

# FoundationPose 两个使用入口

直接调用现有 wrapper，不新增识别、ROS、SE(3) 或 session 适配层。一次性 frame0 与 persistent live session 是两条不同路径。

## 共同前提

Jetson coordinator、D435 和匹配当前 wire schema 的 `fp107_interfaces` 已由部署方启动。当前实验使用 `ROS_DOMAIN_ID=10`；client 不启动服务或相机，也不控制机器人。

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
