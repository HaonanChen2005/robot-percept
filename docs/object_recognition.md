# KettleBlack 物体识别与位姿：Python 接入指南

`RecognitionClient` 把一次物体感知分成两步：先用当前 RGB-D snapshot 和显式 mask 做 FoundationPose registration，再从更新的 RGB-D 帧得到 tracking 位姿。本文面向在 workstation 上接入 Python API 的开发者，介绍调用顺序、数据约定、无运动 CLI、两种时钟模式和当前验证范围。

**当前状态**：Python client、SAM2.1 provider、ROS transport、初始化进度查询、无运动 CLI，以及显式 `driver_header_time` 双侧时间窗口均已实现并通过离线 integration。新模式要求 parent 先在 Jetson host 建立受控、有限期的 time-owner lease，再完成真实 source metadata、时钟窗口和 native admission 检查；它不是默认开启的 production 模式。真实 helper/service 生命周期、production cross-host DDS、当前模式的 SAM/FoundationPose 初始化和约 `20 s` tracking 尚未执行，live acceptance 尚未通过。本文中的现场命令是**未执行的操作模板**，不代表已经启动服务或开放机器人运动。

## 系统分工与一次初始化

Jetson 负责 RGB-D 配对、FoundationPose registration/tracking 和 session 生命周期，保持单 session、单 native backend。Workstation 持有 client、后台 ROS cache 与初始化期间的 **SAM2.1 Hiera Large**，只在显式初始化时把分割结果交给 Jetson；后续 tracking 和位姿读取不再运行 SAM。任务对齐、抓取点选择、IK、robot motion 和 policy 状态管理属于上层任务协调模块，不在这套感知 API 内。

未来的任务侧薄 wrapper 可在同一份 client/session 上提供 `initialize_frame0()` 与 `read_object_pose()` 两个入口，并共同放在部署仓库的 `scripts/kettleblack/object_pose.py`；这只是当前建议，文件、`ObjectPoseAdapter` 和 `NEW` enum 均尚未实现，本阶段也没有部署或包改名。现有 Jetson coordinator、native process 与 engines 不因两个任务入口拆成两套，分层验证见[测试计划](object_recognition/testing.md)。

一次调用的数据流如下：

1. `initialize()` 请求一个 immutable session，Jetson 为该 attempt 创建 native process 和私有 ROS endpoints，随后接收 RGB-D。
2. Jetson 冻结一张 RGB snapshot。Workstation 根据这张图提供 box/points，SAM2.1 返回与原图绑定的一致尺寸 mask。
3. Jetson 对这张 RGB-D 做一次 registration，再把结果作为 tracking seed。
4. 第一张满足时序与 freshness 条件的 tracking 帧到达后，`initialize()` 返回；之后由 `get_observation()` 读取后台接收的最新 tracking。

显式 `driver_header_time` 模式在这之前增加 metadata-only clock preparation 和持续 witness sampling；`PrepareHeaderClock` 本身不订阅 images、不创建 model graph。只有 `Initialize` 携带完全一致的 frozen preparation，且 native source/lease/capability admission 仍有效时，才会进入上述 graph/model 流程。

Persistent API 可以常驻，但每次 attempt 都会创建自己的 component-container，并在 stop/cancel 收尾时回收；重新初始化仍包含 graph startup。SAM worker 也按次启动并回收，不是 resident model。客户端和 coordinator 只清理自己拥有的进程与 endpoints，不关闭相机、外部 Docker container 或机器人进程。

## Python API 的核心用法

### 1. 选择时钟模式并配置 freshness

两种时钟模式使用不同的 public types，不能混用：

- 默认 `RecognitionClient(transport)` 保留旧 **affine/MONOTONIC** 路径，使用 `Freshness`、`ClockMapping` 和可选 `ClockLimits`。mapping 必须来自独立验证，旧 `submit_monotonic_ns`、`publish_monotonic_ns` 仍是 Jetson 诊断值。
- 新模式显式构造 `RecognitionClient(transport, header_clock=BoottimeClock())`，使用 `HeaderFreshness`、`HeaderClockLimits` 和 scoped `BoottimeBarrier`。它调用新的 prepare/read/end 服务，不读取 affine clock map，也不把旧 MONOTONIC 整数或 wire fields 当成 BOOTTIME。

`Freshness` 与 `HeaderFreshness` 都包含 `max_age_s`、`max_receipt_age_s` 和 `max_clock_uncertainty_s`：分别限制原始 RGB/depth header 的最坏年龄、本地 latest-cache receipt age，以及每路时间区间的半宽。重复消息不会延长 receipt age。`InitLimits(timeout_s, mask_timeout_s, first_tracking_timeout_s, cleanup_timeout_s, freshness)` 限制初始化总预算、mask、首帧 tracking 和失败清理；`mask_timeout_s` 与 `first_tracking_timeout_s` 不能超过总时限。

下面的完整示例保留 **affine 模式** 的调用顺序。`max_age_s`、`max_receipt_age_s`、`max_clock_uncertainty_s`、`clock_map_path` 和全新的 `prompt_dir` 由接入方提供；没有独立测量依据时应停止，而不是构造假数值 mapping。示例用 `CurrentSnapshotPrompt` 导出本次冻结图并等待绑定它的 `prompt.json`；parent 或自动调用方负责选择并写入 box/points，查看图像和手工标注只是可选交互，因此 `mask_timeout_s` 覆盖 prompt 生成、传输及可选查看时间。

```python
from robot_perception.object_recognition import (
    Freshness, InitLimits, RecognitionClient, RepeatedObservation,
)
from robot_perception.object_recognition.no_motion import (
    CurrentSnapshotPrompt, load_clock_mapping,
)
from robot_perception.object_recognition.ros_transport import RosTransport
from robot_perception.object_recognition.sam2_provider import (
    Sam2Config, Sam2Provider,
)

freshness = Freshness(
    max_age_s=max_age_s,
    max_receipt_age_s=max_receipt_age_s,
    max_clock_uncertainty_s=max_clock_uncertainty_s,
)
limits = InitLimits(
    timeout_s=240.0,
    mask_timeout_s=120.0,
    first_tracking_timeout_s=30.0,
    cleanup_timeout_s=15.0,
    freshness=freshness,
)
sam = Sam2Provider(Sam2Config(
    python_executable="/home/daisy/robot-perception-data/envs/sam3/bin/python",
    source_dir="/home/daisy/robot-perception-data/models/sam2",
    checkpoint="/home/daisy/robot-perception-data/models/sam2/checkpoints/sam2.1_hiera_large.pt",
    timeout_s=120.0,
))
provider = CurrentSnapshotPrompt(sam, prompt_dir)
mapping = load_clock_mapping(clock_map_path)

client = RecognitionClient(RosTransport(namespace="/fp107"))
try:
    client.install_clock_mapping(mapping)
    initialized = client.initialize("KettleBlack", provider, limits=limits)
    try:
        registration = initialized.registration
        first_tracking = initialized.first_tracking
        initial_pose = first_tracking.pose
        sequence = first_tracking.sequence

        # 在调用方自己的调度周期中重复这段读取；timeout=0 不等待新帧。
        try:
            current = client.get_observation(
                initialized.session, sequence,
                freshness=freshness, timeout=0,
            )
        except RepeatedObservation:
            pass  # 本拍没有更新的 sequence；旧位姿尚未经过本次读取的 freshness 复核。
        else:
            sequence = current.sequence
    finally:
        client.stop(initialized.session, timeout=limits.cleanup_timeout_s)
finally:
    client.close(timeout=limits.cleanup_timeout_s)
```

新模式的 API 差异如下。这里的 `existing_lease_id` 必须对应 parent 已建立且仍有效的真实 lease；各 limit 变量来自本次受控试验明确冻结的 acceptance limits，不是示例生成的测量结果。`prepare_header_clock()` 失败、返回身份不符、sampler 未运行或 window 失效时，后续 `initialize()` 会失败关闭，不能用 synthetic identity 或旧 clock map 绕过。

```python
from robot_perception.object_recognition import (
    BoottimeClock, HeaderClockLimits, HeaderFreshness,
    InitLimits, RecognitionClient,
)
from robot_perception.object_recognition.ros_transport import RosTransport

header_clock = BoottimeClock()
client = RecognitionClient(
    RosTransport(namespace="/fp107"), header_clock=header_clock,
)
preparation = client.prepare_header_clock(
    existing_lease_id,
    limits=HeaderClockLimits(
        sample_interval_s=measured_sample_interval_s,
        max_round_trip_s=admitted_rtt_limit_s,
        retention_s=retention_s,
        lifetime_s=client_lifetime_s,
    ),
    timeout=prepare_timeout_s,  # 0 < timeout <= 30 s
)
freshness = HeaderFreshness(
    max_age_s=header_max_age_s,
    max_receipt_age_s=receipt_max_age_s,
    max_clock_uncertainty_s=interval_radius_limit_s,
    acquired_after=header_clock.barrier(),  # 可选的严格 post-preparation 屏障
)
limits = InitLimits(
    timeout_s=init_budget_s,
    mask_timeout_s=mask_budget_s,
    first_tracking_timeout_s=first_tracking_budget_s,
    cleanup_timeout_s=cleanup_budget_s,
    freshness=freshness,
)
client.start_header_clock()
# Parent 在此处完成真实 metadata/window readiness 判定；未达标则不调用 Initialize。
initialized = client.initialize("KettleBlack", provider, limits=limits)
```

`BoottimeClock()` 默认读取 Linux `CLOCK_BOOTTIME` 和 `/proc` boot ID，并创建独立的 provider/run identity。`read_ns=` 与 `identity=` 成对注入只供显式 synthetic tests，不能认证远端时钟。`HeaderClockLimits` 要求显式给出 sample interval 和 RTT 上限；RTT 不超过 `1 s`，retention/lifetime 不超过 `300 s`，`max_witnesses` 为 `[2, 8192]` 内的 exact `int`。每个 preparation 最多 `65536` 个 single-use nonce/exchange ordinal，不回收、不自动续期。

构造 `RosTransport` 前，进程应已加载 ROS 2 Humble 和一致的 `fp107_interfaces` 环境。仅导入 client、SAM provider 或执行 CLI `--help` 不会加载 ROS、CUDA 或模型。新增 wire fields 会改变 generated schema，所有 ROS consumers 必须使用同一套重建后的 interfaces；保留 affine API 不等于可以混用新旧 generated messages。

### 2. 分开使用 registration 与 first_tracking

`initialize()` 是阻塞式 setup，应放在调用方自己的初始化线程中，离开 30 Hz policy tick。成功时返回 `Initialization(session, registration, first_tracking)`；新模式还填入 `registration_coverage` 和 `first_tracking_coverage`，分别冻结两次输入的闭合时间证据：

- `registration` 对应被冻结并提交 mask 的那张 RGB-D，保留它的 `SourceTime` 和 `frame_token`。
- `first_tracking` 来自更新的 RGB-D：sequence 更大，RGB/depth 原始 stamps 都更晚，frame token 不同，并通过 freshness 检查。
- 需要初始化后的物体位姿时，读取 `initialized.first_tracking.pose`。Registration 位姿可用于检查首帧配准结果，但不能替代这张 fresh tracking。

为避免 registration 期间到达的新帧被闲置，native bridge 可以保留一张 latest-pending 帧，并在 seed 就绪后处理它。因此 `first_tracking` 的采集可以发生在 registration 计算期间，不必等到 registration 完成后再采集；“更新的 RGB-D”是相对于 registration 输入，而不是相对于 registration 完成时刻。

如果应用已经在服务端本次 frozen snapshot 上确定了坐标，也可以直接使用 `Sam2Provider`，把 `Sam2Prompt` 作为 `prompt=` 传给 `initialize()`。使用 `CurrentSnapshotPrompt` 或无运动 CLI 时，调用方通过 file exchange 提交同一冻结图的 prompt；需要目视核对时可以查看该图再标注，但人工确认不是测量链路的必经条件。无论采用哪种输入方式，都不能把旧图坐标套到新帧。

### 3. 查询初始化进度与取消

`get_initialization_progress()` 读取 client 本地保存的不可变 latest 值，不访问 ROS、模型、图像、时钟或历史队列，也不执行用户 callback。它返回 `InitializationProgress(attempt_id, object_id, session, stage, reason)`，其中 `reason` 最长 512 个字符。

```python
progress = client.get_initialization_progress()
if progress is not None:
    stage = progress.stage.name if progress.stage is not None else "等待首条反馈"
    print(progress.attempt_id, progress.object_id, stage, progress.reason)
```

调用尚未进入初始化，或者 `initialize()` 已因成功、失败、取消、超时或 cleanup failure 退出时，返回 `None`。调用进入后，本地先提供 `attempt_id` 和 `object_id`；首条 feedback 到达前，`session` 与 `stage` 为 `None`。正常阶段依次可能经过 `WAITING_FRAME`、`WAITING_MASK`、`REGISTERING`、`WAITING_TRACKING`，取消或异常清理时显示 `DRAINING`。这里只保留最新状态，短阶段可能被轮询跳过。

进度值不是最终凭据：`None` 不表示成功，`DRAINING` 也不表示进程已经隔离。调用方应以 `initialize()` 的返回值或异常为准。`cancel_initialization()` 只发出非阻塞取消信号，由执行 `initialize()` 的 owner 完成有界 remote cancel、drain 和 provider cleanup；已建立 session 的 `stop/reset` 不属于初始化进度。

### 4. 按 sequence 读取最新 tracking

`get_observation(expected_session, after_sequence, freshness=..., timeout=0)` 读的是后台 ROS callback 更新的单个 latest cache，不是历史队列。默认 `timeout=0` 只检查本地 cache、clock 和已冻结证据，不等待、不主动驱动 ROS，也不调用 service 或模型。即使调用方以 30 Hz 轮询，新 observation 仍由真实上游帧决定，读取频率本身不会产生 30 Hz 新位姿。

`after_sequence` 必须是 `[0, 2**64-1]` 内的 exact Python `int`，`bool`、int subclass、`float`、NaN 和字符串都会在 read/wait 前被拒绝。消费 `first_tracking` 后，从它的 `sequence` 开始设置水位；只有成功拿到更新的 observation 后才推进水位。当前 `LatestCache` 对 `sequence <= after_sequence` 会在 receipt/header/window 年龄检查之前抛出 `RepeatedObservation`，所以捕获它只表示没有更新的 sequence，**不表示旧位姿仍有效，也不授权继续使用旧位姿**。常见结果如下：

| 结果 | 含义与处理方式 |
| --- | --- |
| 返回 `Observation` | sequence 大于 `after_sequence`，且 session、数据布局、receipt age 和时钟检查均通过；随后把水位推进到该 sequence。 |
| `RepeatedObservation` | latest slot 仍是已消费的 sequence；保留水位，等待后续真实帧。 |
| `Unavailable` | 当前 session 尚无可读 tracking。 |
| `CoveragePending` | 新模式尚缺当前原始 header 的严格左/右 witness，或所需证据已被 retention 淘汰；不外推，也不复用旧帧 coverage。 |
| `ObservationTimeout` | 使用正 `timeout` 等待 missing/repeated data，但到期仍没有更新。 |
| `StaleObservation` / `FutureObservation` / `BeforeBarrier` | 数据未通过 receipt、header 年龄、未来时间或一次性先后屏障检查。 |
| `ClockUnavailable` / `ClockJump` | mapping/window 不可用、过期、identity/epoch 不符或检测到时钟不连续；先解决对应时钟问题。 |
| `WrongSession` / `SessionStopped` / `Closed` / `InvalidObservation` | session 身份、生命周期或数据契约不允许继续沿用该结果。 |

正 `timeout` 只在 `Unavailable`（包括 `CoveragePending`）和 `RepeatedObservation` 时等待本地 condition，并用同一 BOOTTIME provider 检查新模式的 deadline。Fault、stale、wrong-clock 或 closed-session 会立即抛出；接口不会返回较早的成功位姿冒充新测量。

新模式的 latest slot 会冻结该帧独立的 `HeaderCoverage(source, rgb, depth)`；后续 witness retention eviction 不破坏这份已闭合的历史证据。较新的 fault 和 terminal session 事件仍优先于旧 success。冻结的历史 coverage 不是当前 lease 证书，本地零 RPC 读取也不能保证即时得知尚未收到的远端 revocation。

建议中的未来 `read_object_pose()` 可改用 `after_sequence=0` 先让现有 client 对 latest 做完整校验，再由 adapter 自己的 consumer watermark 区分新结果与重复结果；现有 CPU/fake 用例已经覆盖同一对象重读不刷新时间、原始 header/receipt/window 失效以及 pending/terminal 优先等前提。这个组合仍是 proposed task adapter，不是已实现的 `ObjectPoseAdapter` 或 `NEW` policy，具体验证与未决 hold 策略见[测试计划](object_recognition/testing.md)。

### 5. 停止、故障恢复与资源回收

同一 client 同时只处理一个 initialization/session，冲突会报 `Busy`。`stop(expected_session, reset=False, timeout=...)` 要求 server 确认 drained；`reset(expected_session, timeout=...)` 等价于 `stop(..., reset=True)`。需要再次初始化时，先显式 stop/reset，再调用 `initialize()` 创建新的 session，系统不会自动 re-register。新模式允许在仍有效的同一 preparation 下显式建立全新 session，但 preparation 本身在 client 中是 single-use，故障后不能复活或自动续期。

新模式的正常收尾顺序是：

1. `stop()` 或 `reset()` 当前 session，确认 native graph drained。
2. `stop_header_clock(timeout=...)` 先使本地 window 失效，停止并 join sampler，再调用 `EndHeaderClock`，确认 metadata invalidated/drained。
3. `close(timeout=...)` 回收 client 自有 cache、provider 和 transport；若前一步尚未执行，`close()` 也会尝试有界 clock cleanup。
4. Parent 随后在 Jetson host 对同一 lease 执行 helper `end`，核验时间服务恢复。`EndHeaderClock` 和 `client.close()` 都不恢复 host 时间服务。

`State.ERROR` 在同一 immutable session 中锁存首个终止原因。迟到的 `RUNNING` 或旧 success 不会清除它，`STOPPED` 和 `CANCELED` 同样不会被旧 callback 复活。若 remote cancel、process reap、metadata drain 或 endpoint teardown 未在期限内确认，调用会抛出 `CleanupFailed`；这种情况不能按已经 drained 处理。

Prepare 响应缺失/身份不符或 End 成功响应丢失时，远端归属可能仍未确认。Client 保留相应 lease/preparation identity 并报 `CleanupFailed`，不会向 foreign identity 发 End，也不会把本地 dispose 当作 remote drain；parent 必须接管本次 owned graph、metadata owner、coordinator/worker 的核验与回收。BOOTTIME 读取永久失败或回退时没有 MONOTONIC fallback：clockless close 只发送取消/停止信号，并在本地 owner 已退出时做 zero-wait disposal，未确认的远端归属继续保留。

## 输入图像、SAM2.1 与位姿约定

### 当前 snapshot 上的显式 prompt

`Sam2Provider` 复用本地已有 source、checkpoint 和独立 Python interpreter。示例中的环境目录名为 `sam3`，其中实际运行的是 SAM2.1 Hiera Large；provider 不下载模型，调用方进程也无需安装 Torch、NumPy、CUDA 或 SAM Python packages。

`CurrentSnapshotPrompt` 是 file-exchange adapter：自动调用方可以针对服务端冻结的 exact `Frame` 选择 box/points，并直接写入身份一致的 `prompt.json`；操作者查看 `snapshot.ppm` 和手工标注均为可选，不是额外的 authority bit。现有 CLI 只导出 snapshot 并等待该文件，不会自行生成 prompt，也没有把取消人工确认变成通用自动目标检测器。

`Sam2Prompt` 使用原图像素坐标：box 为 `(x0, y0, x1, y1)`，右/下边可以等于 width/height；point 为 `(x, y)`，`labels` 中 `1` 表示 foreground、`0` 表示 background。Box 与 labelled points 可以组合，至少要有一个 box 或 foreground point；坐标值必须有限，points/labels 使用等长 tuple。

```python
from robot_perception.object_recognition.sam2_provider import Sam2Prompt

box_prompt = Sam2Prompt(box=(x0, y0, x1, y1))
point_prompt = Sam2Prompt(
    points=((x_foreground, y_foreground), (x_background, y_background)),
    labels=(1, 0),
)
```

`Sam2Provider` 只接受 `Sam2Prompt`，不接受 dictionary，也不把坐标解释为 normalized/model pixels。每次调用只请求一个 mask，不做自动目标检测、largest-area/score 选择、填孔、mask pruning，也不为了得到更有利的结果自动重试。返回值必须绑定完全相同的 frozen `Frame`，是与原图同宽高的 tightly-packed `mono8` 0/255 bytes，且至少有一个前景像素；孔洞按模型输出保留。

`Frame` 与 RGB SHA256 校验能确认 mask 对应哪张图，但目标是否标对仍需由调用方或操作者判断。新模式的 caller 还应在导出和提交前核对同一 frozen snapshot 的 coverage、identity 与剩余 window/lease budget；等待 prompt 不会把 registration 的历史帧变成刚采集的帧。模型分数和有效 mask 也不等于目标识别准确率。`Sam2Config.timeout_s` 默认 `120 s`，包含 process-cold model load；已有 recorded 调用耗时不是 latency SLA。

SAM worker 使用 strict FP32，关闭 autocast 和 CUDA/cuDNN TF32。Jetson native engines 同样保持 FP32/noTF32；启动环境中 `NVIDIA_TF32_OVERRIDE` 必须不存在，设为 `0` 或空字符串也不符合要求。

### Public Pose 的几何含义

`Pose` 表示 **original KettleBlack OBJ root 在 `base_link` 中的位姿**：position 单位为 metres，quaternion 顺序为 ROS `xyzw`。它不是 mesh 的质心、AABB 中心或 grasp point。

Native 内部先按 `T_camera_original = T_camera_centered * Trans(-mesh_AABB_center)` 把 centered result 还原到 original OBJ root，再乘一次配置中的 `T_base_from_color`。调用方直接使用 public pose，不重复施加 depth-to-color alignment 或 camera extrinsic。

`Binding.calibration_sha256` 绑定完整 calibration；当前 RGB/depth CameraInfo 必须逐字段匹配，包括 distortion、R/P、binning、ROI 和 frame ID。配置中的 CameraInfo 来自保存的 `current_base_20261120T031310Z`，并非启动时自动生成的新标定；相机安装位置或 profile 改变后，需要重新核定配置。

这里的 `base_link` 是既有外参链的目标坐标系名称，不应默认等同于 arm-native base。当前 sim2real implementation plan 已声明 original mesh root 到训练 `object0/O` 为恒等关系，而 `base_link` 到 native IK base 是由厂商 URDF 与 MDH 推导的非恒等变换；任务侧负责应用这些已声明变换、robot feedback 对时以及 history/action processing，不重复施加 camera extrinsic。位姿通过有限数值、单位四元数和 frame-contract 检查，只说明数据满足接口约定；可见性、目标置信度和真实空间精度需要各自验收。在这些检查完成前，上层不应把它直接解释为已完成 robot alignment、IK 或 motion approval。

## 时间戳与 freshness

### 本次采用的时间含义

本次无运动功能采用 **original driver/SDK header-time**：`max_age_s` 和 after-barrier 只约束原始 RGB/depth header 时间戳的年龄与先后关系。当前已加载 SDK/driver 的调查把 RealSense `GLOBAL_TIME` 对应到 Jetson `CLOCK_REALTIME`，再形成原始 header nanoseconds；该结论与 source process、boot、library、配置和 lease identity 绑定，不是对其他相机或未来安装的普遍认证。

`SourceTime` 保留原始 `rgb_stamp_ns`、`depth_stamp_ns`、`clock_id` 和 `clock_epoch`，RGB/depth stamp 差必须在 `1 ms` 内。新模式还显式携带 `freshness_basis="driver_header_time"` 和完整 `HeaderClockIdentity`。`submit_monotonic_ns` 与 `publish_monotonic_ns` 是 Jetson 本机诊断值，不能与 workstation 的 monotonic/boottime clock 直接相减，也不能用消息到达时间替代原始 header。

SDK timestamp 到实际曝光事件的误差尚未校准，因此这里不声称获得 physical exposure-age、physical-after-barrier 或物理曝光精度，也不据此开放机器人运行。SDK 内部 fit/estimator generation 的变化本身不是这套 header-time 证明的独立失效条件；可观察的 source restart/reconnect、clock domain、counter、identity 或 provenance 违约仍会使 session 失败关闭。

### 显式 driver_header_time 双侧窗口

新服务链是 `/fp107/prepare_header_clock`、`/fp107/read_header_clock` 和 `/fp107/end_header_clock`。Preparation 冻结 source manifest、完整 server/lease/client identity、两路原始 header/frame-counter floors；每次 Read 在匹配 lease/provenance guards 之间实际读取一次 source `CLOCK_REALTIME`。Initialize goal 必须携带完全一致的 preparation。Coordinator 在创建 graph 前验证 exact active preparation 和所选 library capability；native bridge 随后在 source admission、snapshot/dispatch、publication 和 seed/result commit 等节点复核 lease 与 provenance。

第 `i` 次 witness 记录 workstation 同一 `BoottimeClock` 的 send `a_i`、receive `b_i`，以及 Jetson source read `q_i`。对某一路原始 header `h`，只使用严格位于两侧的样本：

```text
L = max(a_i | q_i < h)
U = min(b_j | q_j > h)
```

`q == h` 对两侧都不贡献。RGB 和 depth 分别计算 `[L, U]`；缺任一侧、identity/epoch/type/RTT 不合法或区间为空时都不可用。Retention eviction 也不会触发外推、RTT symmetry、affine fit 或猜测 ppm。

Freshness 使用 `now - min(L_rgb, L_depth)` 作为最坏 header age；after-barrier 要求 `min(L_rgb, L_depth) > barrier.value_ns`；每路 uncertainty 为整数 `ceil((U-L)/2)`，即 `(U-L+1)//2`。秒数 bounds 先精确向下转换为 nanoseconds。这里的 uncertainty 只来自已测闭合区间宽度，不包含未校准的物理曝光误差。

`HeaderFreshness.acquired_after` 只接受 `BoottimeBarrier`，其 boot/provider/run identity 必须与当前 `BoottimeClock` 完全一致。应通过同一个 `header_clock.barrier()` 创建一次性屏障；裸整数、旧 `Freshness.acquired_after_ns`、其他 provider/run/boot 或 MONOTONIC barrier 都会被拒绝。新模式的 witness、receipt age、freshness、初始化/mask/tracking budgets、service/Action waits 和正常 cleanup 都使用这一 provider。

`prepare_header_clock()` 在 `initialize()` 前完成 metadata-only 准备并取得一个 correlated witness；`start_header_clock()` 随后启动一个 owned serial sampler。Witnesses 必须持续贯穿 prompt 准备、mask、registration、first_tracking 和后续 tracking，而不是只在初始化前后各取一次。`stop_header_clock()` 结束后不能恢复同一 window 的 eligibility。

### 受控 lease 是新模式的前提

当前 driver-header window 依赖一个明确受限的运行合同：parent/operator 在 Jetson **host** 建立最长 `300 s` 的 time-owner lease，只暂停并随后恢复 `systemd-timesyncd`，同时排除其他 privileged clock setters、时间服务重启和 suspend/resume。Task-owned sleep inhibitor、transient unit 的 `RuntimeMaxSec` 与独立 `ExecStopPost` cleanup 用于落实 bounded/no-suspend 和超时恢复；holder 的 `finally` 或 SIGTERM handler 不是唯一保障。

Helper 在暂停服务前后检查 boot/time namespace、camera process/start/libraries、pending leap flags、deadline 和 suspend counter，并用 `timerfd CANCEL_ON_SET` 检测 REALTIME step。`timerfd` 读到 `EAGAIN` 只表示这次 veto 未触发，**不能证明没有跳时**；暂停 NTP/timesyncd 也只是一项控制条件，**本身不是测得的 offset 或误差界**。真正的 freshness 证据仍来自上述双侧 witness 区间和 operator 的 no-step/no-suspend/time-owner 条件。

Root state 位于 `/run/fp107-header-clock`，lease UUID 在 boot-owned ledger 中 single-use；Jetson container 内的 native admission 通过 authenticated status-only Unix socket 核对 root peer 和同一状态。Jetson 的 `lease_deadline_boottime_ns` 对 workstation 只是诊断值，两个机器的 BOOTTIME 数值不能直接相减。Client lifetime 也不延长 host lease，parent 必须根据 Jetson 自己的 status 判断剩余 eligibility。

`300 s` 是 eligibility 上限，不保证所有恢复工作恰在第 300 秒完成；transient unit 另有 `15 s` stop timeout。正常结束和独立 timeout 路径都必须先原子写入 `eligible=false`/invalidation，再恢复记录的初始 service state。恢复失败、ledger 写入失败、跨 boot、PID1/host 故障都需要 operator 接管，不能盲目重启时间服务或开始另一次初始化。

以下命令仅供已认证的 **Jetson host root parent shell** 在未来受控试验中使用，本轮没有执行。Helper 应先复制到显式选择的临时 root-owned 路径并核对 bytes；`plan --installed-script` 必须指向该路径，不能把默认 `/usr/local/libexec/...` 当作永久安装许可。`CAMERA_PID` 必须来自当时重新核验的现有相机进程，命令不包含认证口令。

```bash
install -d -o root -g root -m 0700 /run/fp107-header-clock
install -o root -g root -m 0500 \
  /home/nvidia/foundationpose/workspace/src/fp107_object_perception/scripts/header_clock_lease.py \
  /run/fp107-header-clock/lease.py
printf '%s  %s\n' 1fe097a4c15a021519c7be65a4247c9a0ef50ca8a49bbdb9d826f4ed08593c78 \
  /run/fp107-header-clock/lease.py | sha256sum -c -
LEASE_ID=$(/usr/bin/python3 -I -c 'import uuid; print(uuid.uuid4())')
/usr/bin/python3 -I /run/fp107-header-clock/lease.py plan \
  --installed-script /run/fp107-header-clock/lease.py \
  --lease-id "$LEASE_ID" --seconds 300 --camera-pid "$CAMERA_PID" \
  > /run/fp107-header-clock/plan.json
cat /run/fp107-header-clock/plan.json
# Parent 审核实际 argv 后才执行 JSON argv；不使用 shell eval。
/usr/bin/python3 -I -c 'import json,subprocess; subprocess.run(json.load(open("/run/fp107-header-clock/plan.json")),check=True)'
/usr/bin/python3 -I /run/fp107-header-clock/lease.py status --lease-id "$LEASE_ID"
/usr/bin/systemctl show "fp107-clock-$LEASE_ID.service" \
  -p ActiveState -p SubState -p InvocationID -p MainPID -p RuntimeMaxUSec \
  -p TimeoutStopUSec -p KillMode -p ExecStopPost
/usr/bin/systemd-inhibit --list
```

Parent 核对 `eligible=true/restored=false`、有限 deadline、原始 service state、实际 inhibitor、unit invocation/owner 和 source identity 后，才进行真实 metadata/clock readiness。实际 status 查询成本、witness cadence、RTT 和区间宽度必须用本次测量判定；fake-control tests 和配置中的 sample interval 不证明可行频率。未满足 caller limits 时，在 Initialize 前结束，不在试验中放宽或自动重试。

正常完成 client/session/metadata cleanup 后，parent 结束 lease 并保存恢复证据：

```bash
/usr/bin/python3 -I /run/fp107-header-clock/lease.py end --lease-id "$LEASE_ID"
/usr/bin/python3 -I /run/fp107-header-clock/lease.py status --lease-id "$LEASE_ID"
/usr/bin/systemctl show systemd-timesyncd.service -p ActiveState -p SubState -p MainPID
/usr/bin/systemctl show "fp107-clock-$LEASE_ID.service" -p ActiveState -p SubState -p Result
/usr/bin/systemd-inhibit --list
```

完成条件是 `eligible=false/restored=true`、invalidation 不晚于 restoration、timesyncd 回到记录的初始状态、owned unit/inhibitor 退出，且本次 graph/coordinator/worker 均已回收。查询失败或命令返回成功本身不能替代这些核验；若正常 end 未完成，parent 在核对同一 lease/state/boot 后可显式运行 `cleanup --lease-id "$LEASE_ID"`，仍按先 invalidate 后 restore 的顺序处理。

### 保留的 affine ClockMapping

旧 `ClockMapping` 是独立存在的 affine API：用 source/local anchors 把原始 header 数值对应到 caller MONOTONIC 域，再按 `uncertainty_ns` 与 `max_drift_ppm` 扩张不确定区间，并用 `created_local_ns`、`expires_local_ns` 限制有效期。Mapping 过期、server/clock/epoch 改变、时钟回退或超出误差/年龄限制都会使读取失败，而不是退回旧位姿。

Clock-map JSON 顶层包含非空的 `evidence` 字符串和完整的 `mapping` 对象。`mapping` 只能包含 `server_instance_id`、`clock_id`、`clock_epoch`、`source_anchor_ns`、`local_anchor_ns`、`uncertainty_ns`、`max_drift_ppm`、`created_local_ns`、`expires_local_ns`；时间戳使用 exact integer nanoseconds，`uncertainty_ns` 与 `max_drift_ppm` 必须有独立依据且为正，有效期必须覆盖当前 caller MONOTONIC 时间。CLI 会先检查文件和有效期，再构造 ROS；没有测量依据时应停止，而不是填零误差、NaN、infinity 或猜测值。

`RecognitionClient.install_clock_mapping()`、`refresh_clock()` 和 `initialize(..., clock_limits=...)` 只属于这一模式。旧 `ClockExchange` wire definition 保持不变，但对 live `unvalidated_acquisition_headers` adapter 仍不能生成有效 mapping；因此 affine API 的存在不等于当前真实 source 已完成 affine 验证。新模式禁止调用这些 affine 入口，旧模式也不能验证带 `driver_header_time` identity 的 `SourceTime`。

## 准备 workstation 与本地模型

### Portable ROS interfaces 与 Python 安装

Jetson 的 `/home/nvidia/foundationpose/workspace/src/fp107_interfaces` 是唯一 canonical schema 来源。Workstation 构建它的原样副本；`fp107_object_perception` 以 `FP107_BUILD_NATIVE_GRAPH=OFF` 提供 portable Python coordinator 和 contract test，不构建 CUDA/NITROS native graph。新模式还使用与 Jetson 安装版本一致的 `realsense2_camera_msgs/msg/Metadata`；若 workstation 的 Humble 没有该 package，部署负责人需在新的临时 staging 中从 Jetson 已安装的 Metadata definitions 准备一致接口，不能替换 wire typename 或混用旧 generated schema。

以下是已有匹配 Metadata package 时的隔离构建示例。执行前需要已有 ROS 2 Humble、`colcon` 和对上述 Jetson 目录的 SSH 读权限；命令使用新的临时目录，不覆盖 accepted install。本次文档更新没有执行这些构建或现场命令。

```bash
FP107_SRC="$(mktemp -d /tmp/fp107-perception-src.XXXXXX)"
FP107_PORTABLE="$(mktemp -d /tmp/fp107-perception-portable.XXXXXX)"
scp -r nvidia@6.6.7.100:/home/nvidia/foundationpose/workspace/src/fp107_interfaces "$FP107_SRC/"
scp -r nvidia@6.6.7.100:/home/nvidia/foundationpose/workspace/src/fp107_object_perception "$FP107_SRC/"

source /opt/ros/humble/setup.bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
colcon --log-base "$FP107_PORTABLE/log" build \
  --base-paths "$FP107_SRC/fp107_interfaces" "$FP107_SRC/fp107_object_perception" \
  --build-base "$FP107_PORTABLE/build" \
  --install-base "$FP107_PORTABLE/install" \
  --cmake-args -DFP107_BUILD_NATIVE_GRAPH=OFF -DBUILD_TESTING=ON \
    -DPython3_EXECUTABLE=/usr/bin/python3
ctest --test-dir "$FP107_PORTABLE/build/fp107_object_perception" --output-on-failure
source "$FP107_PORTABLE/install/setup.bash"
```

按 [README 的离线安装](../README.md#离线安装)构建并安装本仓库 wheel 后，`robot-recognize-no-motion` 和 Python API 来自安装环境，而不是 checkout 的 `src/`。每个新 shell 先 source Humble 与 portable install，再构造 `RosTransport`。

### 固定的 SAM2.1 资产

| 配置项 | 当前值 |
| --- | --- |
| `config_name` | `configs/sam2.1/sam2.1_hiera_l.yaml` |
| source revision | `2b90b9f5ceec907a1c18123530e92e794ad901a4` |
| config SHA256 | `1dbd6cb6dfebeaf588c7006ee222c6efbfa9049a7ad472a3cdfb2f5d919e8107` |
| checkpoint SHA256 | `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318` |

Worker 会核对 source revision、config 和 checkpoint hash，并确认导入的 `sam2` 来自显式 `source_dir`。这些固定值用于保证本次接入使用同一套本地资产，不代表其他 revision 或 checkpoint 可以不经修改直接替换。

## 无运动 CLI

`robot-recognize-no-motion` 调用同一套真实 API，依次输出 `registration`、`first_tracking`、后续 `tracking`/`no_new_observation` 和 `stopped` 事件；新模式还输出 `header_clock_prepared`、`header_coverage` 和必要时的 `header_coverage_pending`。它不启动 perception service 或 host lease，不连接机器人。CLI 要求 `--clock-map` 与 `--header-clock-lease` 二选一，两种参数组不能混用。

### Jetson API 启动形式

未来获准启动 Jetson API 时，parent 在现有 TRT10.7 container 中加载 Humble 和选定的 isolated install，冻结配置及 library hashes，并先确认 `NVIDIA_TF32_OVERRIDE` 真正不存在。若变量已设置，即使值为空或 `0`，也应退出该 shell 并找出环境来源，而不是用 `env -u` 隐藏问题。

```bash
if [[ -v NVIDIA_TF32_OVERRIDE ]]; then
  echo "NVIDIA_TF32_OVERRIDE must be absent" >&2
  exit 1
fi
ros2 launch fp107_object_perception object_perception.launch.py \
  configuration:="$FP107_CONFIG"
```

Launch 只启动 persistent API；Initialize 才创建 native graph 和 image source subscriptions。启动前还要运行安装包中的 `header_clock_capability --library "$FP107_OBJECT_BRIDGE_LIBRARY"`，核对所选实际 library 与 frozen preparation 的 binding。Capability marker 是受控 build 的兼容性检查，不是正确性签名或 production 认证。两个既有 engine 保持 strict FP32/noTF32，无需为本次客户端改动重建模型。

### Workstation 调用与当前图 prompt

Affine 模式继续使用独立验证的 clock map：

```bash
PROMPT_ROOT="$(mktemp -d /tmp/fp107-prompt.XXXXXX)"
robot-recognize-no-motion \
  --namespace /fp107 \
  --clock-map /path/to/independently-validated-clock-map.json \
  --prompt-dir "$PROMPT_ROOT/current" \
  --sam-python /home/daisy/robot-perception-data/envs/sam3/bin/python \
  --sam-source /home/daisy/robot-perception-data/models/sam2 \
  --sam-checkpoint /home/daisy/robot-perception-data/models/sam2/checkpoints/sam2.1_hiera_large.pt \
  --max-age "$MAX_AGE_S" \
  --max-receipt-age "$MAX_RECEIPT_AGE_S" \
  --max-clock-uncertainty "$MAX_CLOCK_UNCERTAINTY_S" \
  --timeout 240 --mask-timeout 120 --first-tracking-timeout 30 --cleanup-timeout 15
```

显式 header-window 模式使用 parent 已建立的真实 lease。当前 CLI 在 prepare 成功、sampler 启动后会直接调用 Initialize，尚无供 parent 插入额外 metadata/window readiness 检查的等待步骤。因此，**本次受控试验使用同一 Python process、BoottimeClock 和 RecognitionClient 完成 readiness 后再调用 initialize，不直接使用下面的 CLI 命令作为完整试验入口**。

下面仅展示现有参数接口，命令未执行，参数组合也未获现场验证。`--header-sample-interval` 与 `--header-max-rtt` 在该模式下必填，其他 header 参数的默认值分别为 retention `300 s`、lifetime `300 s`、max witnesses `8192`、prepare timeout `10 s`。`--header-after-prepare` 是可选的严格同-provider BOOTTIME 屏障。

```bash
PROMPT_ROOT="$(mktemp -d /tmp/fp107-prompt-header.XXXXXX)"
robot-recognize-no-motion \
  --namespace /fp107 \
  --header-clock-lease "$EXISTING_LEASE_UUID" \
  --header-sample-interval "$MEASURED_SAMPLE_INTERVAL_S" \
  --header-max-rtt "$ADMITTED_RTT_LIMIT_S" \
  --header-retention "$RETENTION_S" \
  --header-lifetime "$CLIENT_LIFETIME_S" \
  --header-max-witnesses "$MAX_WITNESSES" \
  --prepare-timeout "$PREPARE_BUDGET_S" \
  --header-after-prepare \
  --prompt-dir "$PROMPT_ROOT/current" \
  --sam-python /home/daisy/robot-perception-data/envs/sam3/bin/python \
  --sam-source /home/daisy/robot-perception-data/models/sam2 \
  --sam-checkpoint /home/daisy/robot-perception-data/models/sam2/checkpoints/sam2.1_hiera_large.pt \
  --max-age "$HEADER_MAX_AGE_S" \
  --max-receipt-age "$RECEIPT_MAX_AGE_S" \
  --max-clock-uncertainty "$INTERVAL_RADIUS_LIMIT_S" \
  --timeout "$INIT_BUDGET_S" --mask-timeout "$MASK_BUDGET_S" \
  --first-tracking-timeout "$FIRST_TRACKING_BUDGET_S" \
  --cleanup-timeout "$CLEANUP_BUDGET_S" --ticks "$TICKS"
```

CLI 在真实 `PrepareHeaderClock` 成功后才启动连续 sampler，并在 sampler/window 失效时拒绝 Initialize；它不会创建 lease 或恢复 host 时间服务。这些检查不代替额外的真实 metadata 配对、双侧 coverage/freshness 可行性与剩余 host lease budget 验收。Integration 中的 `metadata_readiness.py` 是供同一 Python 调用流程使用的 synthetic-tested parent 诊断 harness，不是新的 public production API 或 lease authority，也没有接入当前 CLI。

`--prompt-dir` 必须是新目录。CLI 收到服务端 frozen snapshot 后，会在其中写出 `snapshot.ppm` 和 `snapshot.json`，然后等待 `prompt.json`：

1. Parent 或自动调用方针对本次 `snapshot.ppm` 对应的 frozen `Frame` 确定目标 box 或 foreground/background points；需要目视核准时可查看这张图，但人工确认不是必需步骤。
2. 新建一个 JSON 对象，原样复制 `snapshot.json` 的完整 `frame` 对象和 `rgb_sha256`，再加入 `"prompt": {"box": [x0, y0, x1, y1]}`；也可以改用 `points: [[x, y], ...]` 与等长的 `labels: [1, 0, ...]`，或与 box 组合。
3. 先把完整内容写到同目录临时文件，再原子 rename 为 `prompt.json`。CLI 校验通过后才运行 SAM；旧 `Frame` 或旧 RGB hash 会被拒绝。

Prompt 必须针对**本次 exact current image**，CLI 本身不会生成坐标。PPM 只用于显示，原始 RGB/BGR bytes 的 SHA256 才是绑定值；不能换一张更有利的新 frame/token，也不能复制历史 prompt。`--ticks` 只决定 latest-cache 的读取次数，不是 fresh-pose 数量或已证实 tracking 时长。`no_new_observation` 表示两次读取之间没有更新的 sequence；registration 与 first_tracking 分行输出，stop 在 `finally` 中执行。

## 当前验证结果与后续工作

### 当前本地 CPU 检查

2026-11-24 重新构建、安装并复跑的隔离 installed-wheel suite：`228` run / `206` passed / `22` skipped / `0` failure / `0` error，另有 `713` 个 successful subtests。22 个 skip 分别为 7 个 header ROS、12 个 integration 和 3 个 ROS 用例；它们因未显式开启 localhost ROS/generated bindings 而保留，不计入通过数。source copy、wheel 与安装结果的 28 个 package source/resource files 一致，且没有 checkout shadowing。

新增 `test_zero_cursor_revalidates_same_sample_without_refreshing_time`、`test_zero_cursor_revalidates_frozen_headers_receipt_and_window` 和 `test_zero_cursor_client_rejects_uncovered_latest_and_late_terminal_callbacks` 覆盖 proposed adapter 的读取前提；它们使用 fake clock/transport，不验证物理时钟、真实 30 Hz、GPU、live camera 或跨主机行为。完整分层与文件映射见[测试计划](object_recognition/testing.md)。

### 历史 offline integration 记录

下表保留 2026-11-24 本次 cleanup 之前完整 source/native/client 组装检查的 denominators 和范围。它们与上方 installed-wheel suite 重叠，不能相加，也不是当前 live 结果：

| 范围 | 实际结果 | 适用范围 |
| --- | --- | --- |
| Source Python suite | `225` run / `222` passed / `3` skipped / `0` failure / `0` error | 保留原 `181` 个 test IDs，新增 `44` 个；3 个 skip 均为既有外部 fixture 缺失 |
| 新隔离 installed wheel suite | `225` run / `222` passed / `3` skipped / `0` failure / `0` error | `--no-index --no-deps` 安装；27 个 Python source 与 installed bytes 一致，无 checkout shadowing |
| Workstation protocol / coordinator | protocol `42/42`；coordinator `20/20` | 独立运行；coordinator 使用 localhost ROS 与 synthetic backend |
| Jetson native ROS / protocol / coordinator | native `47/47`；protocol `42/42`；coordinator `20` run / `19` passed / `1` explicit skip | actual C++ 与 Python fixtures；唯一 skip 是未选择 workstation client source，不表示 native live 通过 |
| Cross-component integration | `4/4` | installed client + actual MetadataOwner/Coordinator + localhost ROS；metadata/clocks、lease/capability/model graph 均为 synthetic/FAKE |
| Future-lifetime probe | `7/7`；73 次 post-RPC pending-map 检查均为 0 | 验证 local ownership/disposal，不证明远端失联后的 drain |
| CTest | portable `1/1`，26 assertions；Jetson `2/2`，29+26 assertions | native contract/admission 与 CPU fake fixtures，不是 GPU/live 验收 |

Workstation 当时的 3 个 skips 分别是厂商 arm meshes/URDF 需要 `ROBOT_PERCEPTION_TIANJI_URDF`，以及真实 diagnostic preview 需要 `ROBOT_PERCEPTION_FIXTURE_DIR`；它们不计入通过数。该历史 integration 还完成 39 个 installed signatures、23 个 CLI actions、4 组 wire field lists 和 CLI lazy-import/help 检查；这些检查验证接口与安装一致性，不证明现场时序或精度。

### 最新 recorded 静态证据与历史边界

2026-11-24 最新一次受控 static run 使用一张采集于 `2026-11-24 17:12:55 UTC+8` 的 RGB-D，各执行一次真实 SAM2.1 和 native registration，随后在 tracking 前 cancel/drain。Native registration 耗时 `11.620219296 s`，这不是完整 live `Initialize()` latency；该次没有 first_tracking、header freshness、独立位姿精度、连续 tracking 或 motion acceptance。证据保存在 `/home/daisy/robot-perception-data/results/registrations/current_20261124T091158Z_5cf709fb/` 下的 `parent-acceptance.json`、`native/result.json`、`postcheck.json` 和 `entry-change.json`，只证明上述单帧静态范围。

较早一次真实 SAM2.1 exact `Frame`/mask recorded registration 观测约 `11.87 s`，保留为历史结果。两次 recorded registration 都验证了各自 asset/mask 绑定、单次 registration 与清理，都不是当前 `driver_header_time` 模式的完整 fresh `Initialize()`、连续 tracking 或 `10 s` 初始化承诺。

Canonical Jetson `test/recorded_registration.py` 现有 `register` 与 workstation `sam` 两种模式。旧默认 `OUTPUT_DIR` 仍只走 legacy manual fixture，旧默认加 `--sam-exchange` 会拒绝；现代 SAM 流程必须在 `register` 中显式提供 `--fixture`、`--config`、`--prompt` 和 `--sam-exchange`，再把 exact manifest/`Frame` 交换给 `sam` 模式。File/process transport 只绑定 exact `Frame`、RGB hash 和 mask，不代表 cross-host DDS 或完整 live workstation client 已通过。该 helper 在 registration 后取消，单帧输入不能产生 first/subsequent tracking 证据；命令形状与验收边界见[测试计划](object_recognition/testing.md#3-recorded-gpu-单次-registration)。

`recorded_fixture_reliable_sources=true` 只供这个隔离 fixture 使用：必须同时设置 `FP107_RUN_RECORDED=1`、`ROS_LOCALHOST_ONLY=1`、`ROS_DOMAIN_ID=175`，两端使用一致的 UUID `/fp107_recorded_*` private topics，并通过 Python/C++ 双层 guard。它只改变 recorded source 的 reliability，以绕开该 fixture 已观察到的大图 BEST_EFFORT 交付问题。Production 仍使用原 `SensorDataQoS`/BEST_EFFORT、queue depth/retention 和 `2 s` source silence；fixture 通过不表示 production transport 已修复。

相关实现和离线用例可直接查阅 [client.py](../src/robot_perception/object_recognition/client.py)、[header_clock.py](../src/robot_perception/object_recognition/header_clock.py)、[clock.py](../src/robot_perception/object_recognition/clock.py)、[cache.py](../src/robot_perception/object_recognition/cache.py)、[无运动 CLI](../src/robot_perception/object_recognition/no_motion.py)、[SAM2 provider](../src/robot_perception/object_recognition/sam2_provider.py) 及 [object-recognition tests](../tests/test_object_recognition.py)。

### 仍需 parent 完成的 live 验收节点

当前 READY 只表示 offline integrated candidate。Parent 仍需依次完成：

1. 在实际 host 上审核并运行受控 helper，验证 transient unit、inhibitor、独立 timeout/ExecStopPost、invalidation-before-restore 和初始 service-state restoration；fake controls 不能替代 PID1/service 行为。
2. 在不改变相机/profile/exposure/sync/DDS 的条件下，核对真实 source process/boot/libraries/config/publishers 和 native per-image Metadata admission，并测量 witness RTT、cadence、双侧 coverage 与 freshness 是否满足明确 limits。
3. 验证 production BEST_EFFORT 的 workstation↔Jetson cross-host DDS 和完整 RGB-D 交付；localhost synthetic/recorded RELIABLE 证据不能替代这一项。
4. 在 lease、clock、source 和 native readiness 全部有效后，由 parent 或自动调用方在 exact frozen `Frame` 上选择并提交显式 prompt，至多执行一次真实 SAM2.1 + FoundationPose initialization 和约 `20 s` tracking，不自动 retry/reinit；同时核对 first_tracking、latest-cache、cancel/stop/drain 与最终恢复证据。约 `20 s` 是首轮功能观察窗，不是产品 endurance 指标。
5. 短窗功能通过后，再分别测量 ground-truth pose accuracy、segmentation 质量、latency/output-rate 和 endurance，并由任务协调层应用已声明的 `base_link` 到机器人坐标系变换后再接入后续任务。

在这些检查完成前，当前实现不能被描述为 generally production-certified，也不能把 closed historical header interval 解释为物理曝光精度、当前远端 liveness、瞬时 cache revocation 或 robot motion approval。
