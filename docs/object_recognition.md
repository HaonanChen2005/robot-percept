# FoundationPose frame0 当前使用

本文的一次性接口对已知 mesh 的静态物体做单次 6D 位姿测量：物体与相机静止时，调用方查看当前图像并给出目标 box 或 points，系统冻结一张新 RGB-D、由 SAM2.1 生成同图 mask、FoundationPose 做一次 registration，随后返回物体的 position 与 quaternion。它不是目标检测（不在画面中搜索任意物体），不是持续 tracking（结果对应冻结帧的采集时刻），返回点不是 grasp point，也不控制机器人。典型用途是任务初始化或维护性核对；需要 rollout 中持续更新的当前位姿时，改用 persistent wrapper `ObjectPoseAdapter`，见 [sim2real 位姿接口](object_recognition/object_pose.md)。

## 调用前条件

- Jetson 的 FoundationPose 服务已由部署方启动，D435 RGB-D 图像可用（启动方式见 [Jetson 部署](object_recognition/jetson_deploy.md)）。
- Workstation 已加载 ROS 2 Humble、与 Jetson 一致的 `fp107_interfaces`，并安装当前 `robot-perception` package。
- 物体米制 mesh、相机标定和 FoundationPose 配置已在服务端确定。
- Workstation 已有本地 SAM2.1 interpreter、source 和 checkpoint。
- 调用方能为本次 frozen RGB 提供目标 box 或 labelled points。

Client 只发起识别，不启动相机或 Jetson 服务，不控制机器人。

## Python 调用

`RecognitionClient.recognize_frame0()` 执行一次完整测量，在服务端完成本次 native graph 的 drain 后返回 `Frame0Result`。以下示例从环境变量读取 SAM2.1 资产，避免绑定某台机器的目录；`CurrentSnapshotPrompt` 会为本次调用创建一个新的 prompt directory。

```python
import os
from pathlib import Path
import tempfile

from robot_perception.object_recognition import Frame0Limits, RecognitionClient
from robot_perception.object_recognition.no_motion import CurrentSnapshotPrompt
from robot_perception.object_recognition.ros_transport import RosTransport
from robot_perception.object_recognition.sam2_provider import Sam2Config, Sam2Provider

limits = Frame0Limits(timeout_s=240.0, mask_timeout_s=120.0, cleanup_timeout_s=15.0)
sam = Sam2Provider(Sam2Config(
    python_executable=os.environ["SAM2_PYTHON"],
    source_dir=os.environ["SAM2_SOURCE"],
    checkpoint=os.environ["SAM2_CHECKPOINT"],
    timeout_s=limits.mask_timeout_s,
))
prompt_dir = Path(tempfile.mkdtemp(prefix="fp107-frame0-")) / "prompt"
provider = CurrentSnapshotPrompt(sam, prompt_dir)

client = RecognitionClient(RosTransport(namespace="/fp107"))
try:
    result = client.recognize_frame0('KettleBlack', provider, limits=limits)
    position_xyz_m = result.pose.position
    quaternion_xyzw = result.pose.quaternion_xyzw
finally:
    client.close(timeout=limits.cleanup_timeout_s)
```

`recognize_frame0()` 是阻塞调用，执行一次新的 RGB-D 冻结、mask 生成与 registration。registration 是秒级操作，应放在任务初始化或独立 worker 中，不能在 30 Hz 控制循环里逐拍调用。返回的 `Frame0Result` 保留 frozen frame 的完整 provenance。`prompt=` 可选：调用方已有针对当前 frozen snapshot 的 `Sam2Prompt` 时，直接使用 `Sam2Provider` 作为 mask provider 并通过 `prompt=...` 传入，不经文件交换。取消可调用 `client.cancel_initialization()`，或向 `recognize_frame0(..., cancellation=event)` 传入 `threading.Event`；取消是非阻塞 cooperative signal。

## 为当前 snapshot 提供 prompt

prompt 必须与本次冻结的 snapshot 一致。使用 `CurrentSnapshotPrompt` 或 CLI 时，服务冻结图像后，prompt directory 中会出现 `snapshot.ppm` 和 `snapshot.json`；调用方随后提供同目录的 `prompt.json`：

1. 根据本次 `snapshot.ppm` 选择目标 box（xyxy pixel coordinates）或等长的 foreground/background `points` 与 `labels`，label `1` 为 foreground、`0` 为 background。CLI 不自动检测目标；人工看图只是 prompt 的一种来源。
2. 将 `snapshot.json` 中完整的 `frame` 和 `rgb_sha256` 原样复制到新 JSON object。
3. 加入 `prompt`，例如 `{"box": [x0, y0, x1, y1]}`。
4. 先写同目录临时文件，再原子 rename 为 `prompt.json`。

旧 `Frame`、旧 RGB hash 或旧 prompt 不能用于新测量，服务端会拒绝不对应的输入。

## CLI 调用

CLI 是不写 Python 时的可选入口，安装当前 package 后使用 `robot-recognize-frame0`：

```bash
robot-recognize-frame0 \
  --namespace /fp107 \
  --prompt-dir "$FP107_PROMPT_DIR" \
  --sam-python "$SAM2_PYTHON" \
  --sam-source "$SAM2_SOURCE" \
  --sam-checkpoint "$SAM2_CHECKPOINT" \
  --timeout 240 \
  --mask-timeout 120 \
  --cleanup-timeout 15
```

`FP107_PROMPT_DIR` 必须是尚不存在的新目录。CLI 成功并向 stdout 输出 JSON 前，会完成 recognition 和 client cleanup；失败写 stderr 并返回 exit code `2`。

## 输出含义

`recognize_frame0()` 返回的 `Frame0Result` 提供：

```python
position_xyz_m = result.pose.position                # (x, y, z)，单位 m
quaternion_xyzw = result.pose.quaternion_xyzw        # ROS 顺序 (x, y, z, w)
frame_id = result.frame.binding.pose_frame_id        # 'base_link'
convention = result.frame.binding.pose_convention    # 'original_mesh_origin'
source = result.source                               # 原始 RGB/depth acquisition metadata
token = result.frame.frame_token                     # 本次 frozen frame 的 token
count = result.registration.registration_count       # 1
fresh = result.freshness_verified                    # False
```

CLI JSON 的顶层字段为 `event`、`object_id`、`position`、`position_units`、`quaternion_xyzw`、`pose_frame_id`、`pose_convention`、`frame`、`source` 和 `registration`，并显式记录 `freshness_verified=false`、`drained=true`、`live_session=false`。

位姿表示 original object mesh root 在配置的 `base_link` 中的变换，不是物体质心或 grasp point。服务端已经应用相机到 `base_link` 的外参，调用方不重复施加 camera extrinsic。该位姿不代表已经完成机器人 base 标定、目标对齐、IK 或运动授权。

原始 RGB/depth timestamps 用于标识和配对本次输入，不构成 freshness、物理曝光时刻或当前 liveness 证明。`freshness_verified` 始终为 `False`。

## 失败与再次测量

总超时、mask 超时、取消、非法或不匹配的 mask、native fault、迟到故障以及未确认的 drain/cleanup 都会使 `recognize_frame0()` 失败；已经产生 provisional registration 也不能覆盖后续的 cancel 或 fault。

需要更新位姿时，重新调用并为新 frozen snapshot 提供新的 provider 与 prompt directory，移动后没有可复用的旧输入。本文的一次性接口不提供 continuous tracking 或后续 live pose read，持续位姿由 persistent `ObjectPoseAdapter` 提供。
