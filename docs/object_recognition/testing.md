# 物体识别与 FoundationPose wrapper 测试计划

本文把 developer regression、localhost developer integration、recorded model check 和真实 public-interface deployment acceptance 分开。前两层验证软件契约，recorded 层只验证一次静态模型调用，最后一层才可能接受真实部署；任何一层的计数都不能替代另一层。API 与当前证据边界见[物体识别与位姿 API](../object_recognition.md)。

## 已实现契约与未来 wrapper

当前已实现的是 `RecognitionClient.initialize()/get_observation()/stop()`、SAM2 provider、ROS transport、HeaderClock、`CurrentSnapshotPrompt` 和无运动 CLI。Jetson 保持单 session/native backend，workstation 持有 client、后台 cache 与初始化用 SAM。未来任务侧可在同一个 `scripts/kettleblack/object_pose.py` 提供 `initialize_frame0()` 和 `read_object_pose()`，共享一份 client/session；该文件、`ObjectPoseAdapter`、`NEW` enum 和部署实现目前均不存在，现有 package 名称保持不变。

现有 `LatestCache` 会在 freshness 之前对已消费 sequence 抛 `RepeatedObservation`。因此当前调用方捕获它后只能得出“没有更新 sequence”，不能据此复用旧 pose。建议中的 `read_object_pose()` 使用 `get_observation(session, after_sequence=0, freshness=..., timeout=0)` 先重验 latest，再由 adapter 自有 consumer watermark 分类新旧；只有成功取得通过校验的新结果才推进 watermark。这个组合已有 CPU/fake 前提测试，但仍不是已实现的 task adapter，也不决定 REPEATED 时 policy 是否可以持有旧值。

保留现有 flat test files 及各自的独特 regression，不为减少文件数合并或删除用例。下面相同契约在不同层出现时，覆盖的是 fake、real ROS wire、recorded model 或 public deployment 的不同机制，不把重叠套件数量相加为独立覆盖率。

## 1. Installed CPU/fake developer regression

按 [README 的离线安装与测试入口](../../README.md#离线安装)从仓库外 source copy 构建并安装 wheel，在仓库外 cwd 发现现有 `tests/test_*.py`。默认清除 `FP107_RUN_*` opt-ins；fixture 变量只指向已保存输入，缺失或损坏时按各自契约显式 skip 或 fail。

| 契约 | 现有测试文件与重点 |
| --- | --- |
| Package、console entry 与 lazy import | [test_packaging.py](../../tests/test_packaging.py) 检查 installed imports、entry points、help 和 optional dependencies；[test_object_recognition_example.py](../../tests/test_object_recognition_example.py) 与 [test_object_recognition_sam2.py](../../tests/test_object_recognition_sam2.py) 覆盖 object-recognition/SAM help 不加载 ROS、CUDA 或模型。 |
| Immutable `Frame`/session、RGB、mask 与 prompt identity | [test_object_recognition.py](../../tests/test_object_recognition.py) 的 `ValueTests`；example 的 exact-current-snapshot/cancel 用例；SAM2 的 `PromptTests`、`PredictorTests`、`ProcessTests` 检查原始尺寸、RGB/BGR、binary nonempty mono8、孔洞、hash 和完整 frame identity。 |
| Initialize 返回 registration 与更新的 first_tracking | [test_object_recognition.py](../../tests/test_object_recognition.py) 的 `ClientTests.test_initialize_preserves_registration_and_first_tracking` 及 source-stamp 用例；[test_object_recognition_header_clock.py](../../tests/test_object_recognition_header_clock.py) 的 `HeaderClientTests` 同时检查两份 coverage。 |
| `timeout=0` 本地读取与 cursor | 主测试的 `CacheTests`、`ClientTests` 和 example cursor 用例；header-clock 的 `WindowTests.test_zero_timeout_and_cursor_never_wait_or_transport`。这些路径不等待 condition、不 spin ROS、不调用 transport/service/model。 |
| Repeated、stale、pending、fault/terminal dominance | 主测试的 `CacheTests` 与 `ClientTests` 覆盖 repeated、receipt/source age、wrong session、invalid frame、ERROR/STOPPED/CANCELED 和 late callback；header-clock 的 `WindowTests` 与 `HeaderClientTests` 增加双侧 witness、retention、`CoveragePending`、已知 revocation 和 terminal 优先。 |
| Cancellation、drain 与 failed reap | 主测试的 progress/cancel、provider timeout、stop failure 和 uncooperative-worker 用例；SAM2 的 cancel/deadline/unreaped-worker 用例；header-clock 的 sampler cancel、`PreparationLifecycleTests` 与 clockless close/cleanup ownership。 |

本次新增的三项 regression 是：

- `ClientTests.test_zero_cursor_revalidates_same_sample_without_refreshing_time`：`after_sequence=0` 重读同一对象，不刷新原始时间或 receipt；只推进 fake clock 跨越 receipt/acquisition limits 后必须 stale。
- `WindowTests.test_zero_cursor_revalidates_frozen_headers_receipt_and_window`：同一 frozen coverage 可重读，但 receipt、原始 header 和 window lifetime 各自独立失效。
- `WindowTests.test_zero_cursor_client_rejects_uncovered_latest_and_late_terminal_callbacks`：较新但未闭合 coverage 的样本不能回退为旧成功，late valid callback 也不能清除 terminal。

2026-11-24 按上述隔离安装流程复跑的基线为 `228` run / `206` passed / `22` skipped / `0` failure / `0` error，`713` 个 successful subtests。所有 ROS skips 单独计数，原因见下一节；CPU/fake 通过不证明物理时钟、30 Hz tick、真实模型或 deployment readiness。

## 2. Localhost real ROS + synthetic model/clock

这一层使用真实 ROS 2 Humble transport 和 matching generated schemas，但 source、backend、model、lease 与 clock 仍是 synthetic/fake。先 source 两侧一致的 portable `fp107_interfaces`、`fp107_object_perception` 和所需 `realsense2_camera_msgs/msg/Metadata`；新增 wire fields 后必须重建一致 schema，不能混用新旧 generated messages。

- [test_object_recognition_ros.py](../../tests/test_object_recognition_ros.py) 与 [test_object_recognition_header_ros.py](../../tests/test_object_recognition_header_ros.py)：同时设置 `FP107_RUN_ROS_TESTS=1`、`ROS_LOCALHOST_ONLY=1`、`ROS_DOMAIN_ID=173`，检查 generated-binding roundtrip、Action/cancel、HeaderClock services 和 CLI wire 路径；不订阅 camera images/Metadata，不运行 live inference。
- [test_object_recognition_integration.py](../../tests/test_object_recognition_integration.py)：设置 `FP107_RUN_INTEGRATION_TESTS=1`、`ROS_LOCALHOST_ONLY=1`、`ROS_DOMAIN_ID=173`，以 actual Coordinator + RecognitionClient ROS API 对接 `SyntheticGraph`，覆盖 progress、registration/first_tracking、cache、mask identity、terminal fault、source silence、cancel/drain 和 no-motion orchestration。

当前 cleanup 的 CPU-only 运行中，这三组共 22 个 skips 是显式且预期的：3 个 baseline ROS、7 个 header ROS、12 个 integration。启用后应分别报告 pass/fail/skip，缺少 generated bindings 或环境不满足时不得静默记为通过。这一层是 developer integration，不是 cross-host DDS、physical clock、real source、GPU 或 robot acceptance。

## 3. Recorded GPU 单次 registration

Recorded check 只在单独批准的隔离运行中执行，使用 canonical Jetson `workspace/src/fp107_object_perception/test/recorded_registration.py`。环境同时满足 `FP107_RUN_RECORDED=1`、`ROS_LOCALHOST_ONLY=1`、`ROS_DOMAIN_ID=175`，使用两端一致的 UUID `/fp107_recorded_*` private topics；fixture-only RELIABLE 不改变 production SensorDataQoS/BEST_EFFORT。SAM/native 保持 strict FP32/noTF32，`NVIDIA_TF32_OVERRIDE` 必须完全不存在，包括空字符串和 `0`。

旧默认 `python3 -B ENTRY OUTPUT` 仅保留 legacy manual fixture，旧默认加 `--sam-exchange` 会拒绝。现代流程显式选择当前 fixture/config/prompt，命令形状如下；它们是未来受控运行模板，本次 cleanup 没有执行：

```bash
python3 -B "$ENTRY" register "$NATIVE_OUTPUT" \
  --fixture "$CURRENT_SNAPSHOT" --config "$CONFIG" \
  --prompt "$CURRENT_PROMPT_JSON" --sam-exchange
"$WORKSTATION_PYTHON" -B "$ENTRY" sam \
  --fixture "$CURRENT_SNAPSHOT" --config "$CONFIG" \
  --prompt "$CURRENT_PROMPT_JSON" --exchange "$WORKSTATION_EXCHANGE" \
  --sam-python "$EXISTING_SAM_PYTHON" --sam-source "$EXISTING_SAM_SOURCE" \
  --sam-checkpoint "$EXISTING_SAM_CHECKPOINT"
```

Native 先创建全新 output 和 manifest/exact `sam-snapshot.json`；workstation 校验相同 capture/config/prompt bytes，只调用 SAM 一次，再返回 binary mask 与原子 response commit。验收记录必须证明原始 RGB/depth stamps 未 restamp、完整 `Frame`/RGB hash/session/binding/mask identity 一致、一次 paired registration、registration 后 cancel/drain/reap 和 owned-resource cleanup。该入口预期 `has_registration=true`、`has_first_tracking=false`，不形成 first_tracking、freshness、完整 Initialize latency、连续 tracking 或跨主机 acceptance 结论，也不做有利重试。

## 4. 真实 public-interface deployment acceptance

真实验收调用 public `RecognitionClient`/ROS API，不直接驱动 Coordinator internals。建议唯一验收源文件为 Jetson `workspace/src/isaac_ros_pose_estimation/test/test_object_perception.py`，但该文件 **NOT created**。它位于 upstream `ignore=dirty` submodule，移动或新增代码前仍需明确可复现的 version-management/patch 方案；源文件放在 Jetson workspace 不意味着 client-side checks 必须在 Jetson 运行，x86 仍可通过 public wire API 执行消费端检查。现有 no-motion CLI 与 recorded helper 保留为独立可复用组件，都不是这项验收已经成功的证据。

按以下顺序执行一次受控验收，每一步失败即停止并保存所有权/清理证据：

1. 从 stable declared installs 核对两侧 matching schema、library/config/model hashes、strict FP32/noTF32、单 Jetson session/backend 与 workstation client/cache/SAM，不使用临时未声明 overlay 冒充安装完成。
2. 被动核对真实 source process/boot/library/config/publisher、原始 RGB/depth/Metadata 和 workstation↔Jetson cross-host 交付，区分 source 故障与跨主机传输故障，不改变 camera/profile/exposure/sync/DDS 来制造通过条件。
3. 经单独批准建立 bounded HeaderClock lease，检查 host owner、deadline、inhibitor、timeout/restore，再测量真实 witness RTT/cadence、双侧 coverage、header age 与剩余 lease budget。当前 no-motion CLI 在 prepare/sampler 后直接进入 Initialize，没有 readiness pause；需要 parent readiness 判定时使用同一 Python process/clock/client 或未来验收入口，不假称 CLI 已有该步骤。
4. Readiness 全部合格后，调用一次 public `initialize()`；收到这次调用产生的 exact frozen `Frame` 后，由 parent 或自动调用方选择并提交显式 box/points。等待 registration 与合格的 first_tracking 后再判定初始化成功，分别记录两次观测并核对 original RGB/depth stamps、sequence、frame token、session/binding、freshness/coverage 和完整初始化耗时；人工查看是可选核对，不是自动检测器或额外 authority bit。
5. 做 bounded no-motion tracking + stop。首轮功能观察窗可约 `20 s`，但它不是产品 requirement 或 endurance proof；记录读取结果并确认 session stop/drain、SAM/native reap、HeaderClock End、host lease invalidation-before-restore 和初始 time-service state 恢复。一次 live trial 不承担重放全部 fault cases 的隐式模型预算。

## 5. 指标、fault matrix 与未决产品策略

`30 Hz` 只是 consumption cadence，不是 guaranteed fresh-frame rate。验收分别测量：tick spacing 与 `timeout=0` read duration、有效新 observation rate、repeated/stale/unavailable/pending counts，以及使用 original driver header 计算的 acquisition-to-use age。Original RGB/depth stamps 始终保留，不用 receipt/publish time restamp；`timeout=0` 的本地锁和 coverage 计算成本也计入 read duration，不能仅凭 API 名称宣称硬实时。

Fault matrix 先用上述 CPU/fake 层覆盖 repeated/stale/pending、wrong session/binding/schema、source age、ERROR/STOPPED/CANCELED、late callback、cancel/drain 和 failed reap。真实 network/source/lease disruption 需要分别 bounded approval、明确 owned resources 和清理证据；不 kill foreign processes、不改变时钟、不静默忽略 skips、不做 favorable retry。此任务不安排 forced robot stop experiment，也不自动 reuse pose 或 auto-reinitialize。

REPEATED 的 policy hold tolerance、各类 age limits，以及是否需要不重新取得 lease 的连续 `>300 s` 运行，均保留为用户决定，测试计划不发明阈值。Short-window function、ground-truth pose accuracy、segmentation quality、output rate 和 endurance 分别报告；任何单项通过都不升级为 robot alignment、motion approval 或 generally production-certified。
