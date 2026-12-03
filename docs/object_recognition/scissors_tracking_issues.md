# 剪刀 tracking 已知问题

本文记录剪刀视频 tracking 测试中发现的问题、诊断结论和未解决的事项。单帧 registration 与开合角标定的结果见[剪刀 AprilTag 开合角标定](scissors_tag_calibration.md)；本文只讨论 registration 之后的连续 tracking。

## 结论

1. **top 部件在手操作时会翻到镜像状态，之后不能恢复。** 两个打印件、两段视频都出现同样的失败。
2. **原因不是运动速度，而是 top 部件绕自身长轴的滚转约束很弱。** 薄而平的部件在深度和轮廓上几乎看不出滚转；手指在手柄环中时，滚转逐渐漂移，经过侧立（与桌面成 90°）后落到 180° 翻转的镜像解。
3. **tracking 节点没有丢失检测。** native graph 每帧都报告 valid，所以下游无法知道结果已经错误。
4. **hinge 约束能消除桌面上的翻转**（canonical 1x take1，桌面段开合角 RMS 25.5° → 3.0°），但剪刀被拿起时 bottom 部件沿刀刃方向滑移，top 跟着错。
5. 当前状态：**tracking 不能用于 policy。** 静止或慢速开合时可以跟随；手持操作时不可靠。

## 测试条件

| 项目 | canonical 1x（2026-12-02） | XY scaled（2026-12-03） |
|---|---|---|
| 录像 | take1，22 s，rosbag（mcap，2.3 GB） | take3，25 s |
| 内容 | 0–1 s 静止，1–10 s 桌面开合，10–15 s 拿起倾斜并开合，16 s 放下，17–22 s 静止 | 0–2 s 静止，2–13 s 桌面开合，13–19 s 拿起，19–23 s 桌面，23–25 s 静止 |
| FP mesh | canonical 1x（URDF mesh） | 打印件 STL（米制 OBJ） |
| 初始化 | 第一帧 SAM2 mask，coordinator Initialize action（registration + tracking） | 同左 |
| 输入 | 30 Hz lockstep（每 2 帧取 1 帧） | 同左 |
| 参照 | 逐帧 tag 角（[`scripts/scissors_video_tags.py`](../../scripts/scissors_video_tags.py)） | 同左 |

回放用 [`scripts/jetson_scissors_track_replay.py`](../../scripts/jetson_scissors_track_replay.py)，在隔离的 domain 175 中运行，没有改动 domain 0 的正式服务。

## 现象

**canonical 1x，take1**：registration 正常（12.7 s）。tracking 跟随慢速张开到约 28°；约 2.4 s 时，手指在手柄环中快速大幅开合，top 部件丢失，翻转后叠到 bottom 上（离轴约 165°），之后一直没有恢复。结尾 bottom 也错。

**XY scaled，take3**：0–6.3 s 内 FP − tag RMS 2.1°，张开到 53° 也能跟随。约 6.8 s 手握手柄再次张开时，top 不跟随，滚转到镜像状态（离轴约 160°），一直到约 18.5 s。结尾静止时误差 0.93°。

两次都是 top 部件出错；bottom 部件较稳定（倾斜 ≤ 约 18°）。

## 诊断

### 不是速度问题

- tag 测得的运动每帧 ≤ 2°，在 tracking 的收敛范围内。
- take1 在 2.2–2.9 s 剪刀静止时，滚转角仍然持续增大。

### 滚转约束弱

剪刀放平时，部件 z 轴相对 `base_link` z 轴的倾斜可以作为绝对检查（真实值接近 0）。

- **镜像状态**：top 绕自身 mesh x 轴（长轴）滚转 180° 后，轮廓与深度几乎相同，但开合角读成约 −真实值；如果落在 bottom 上，则读成约 −3°。
- **静止重复测试**（`track_replay.py --repeat-first N`，同一帧反复输入）：没有手的标定帧，倾斜稳定在 2–4°；take1 第 0 帧（手在附近）稳定在 15°。手的深度会把部件拉离桌面。
- **去除手的深度**（[`scripts/jetson_scissors_depth_handcut.py`](../../scripts/jetson_scissors_depth_handcut.py)，删除桌面以上 30 mm 的深度）：registration 时 top 倾斜从 42° 降到 3°，2.4 s 的失败也避免了；但手指在环中时滚转仍然漂移，4.6 s 时翻转。

### tracking 节点的限制

正式 tracking 节点是 `FoundationPoseTrackingNode`：

- 每帧只做 1 次 refine；
- 不使用 mask；
- 不计算 score；
- 没有有效性检查。

因此滚转一旦漂移，没有机制把它拉回，也没有信号报告失败。

### 延迟

tracking native 延迟中位约 38 ms，大于 30 Hz 的 33 ms 周期。Jetson 同时运行 gmsl_camera 等进程，负载较高。

## hinge 约束测试（canonical 1x，take1）

方法：每帧用 bottom 的姿态和当前开合角 θ 构造 top 的 tracking 种子，

```text
R_top_seed = R_bottom · Rz(−θ)
t_top_seed = t_bottom
```

这需要在 tracking 节点上加一个 `seed_override` 输入（PoseStamped，替换下一帧的种子）。测试用的是 Jetson 上的诊断 overlay `~/foundationpose/results/scissors-hinge-build-20261202/`（`seed_override.diff`、`build.sh`），用 `scissors-video-20261202/run_hinge.sh` 运行。正式部署没有改动。

| 时间段 | 原始 tracking | hinge 约束 |
|---|---|---|
| 0–10 s（桌面） | top 丢失，开合角 RMS 25.5° | top 不丢失，RMS 3.0°，每帧修正 2–4° |
| 10–16 s（拿起） | 错 | bottom 沿刀刃方向滑移，top 跟着错 |
| 17.5 s 以后（放下） | 错 | 开合角约 2°，但两个轮廓都向刀尖偏移 |

hinge 约束解决了 top 的滚转问题，但把误差转移到 bottom：bottom 一旦滑移，top 跟着滑移。

## 未解决的问题

1. **丢失检测**：需要每帧的有效性信号。候选：放平时的部件倾斜（相对 `base_link` z）、`fp_hinge_residual_deg`、mask 与投影轮廓的 IoU、定期 score。
2. **重新初始化**：检测到丢失后，需要用新的 mask 重新 registration。目前没有这个流程。
3. **bottom 滑移**：薄部件沿刀刃方向的平移约束也弱。可能需要对两个部件联合优化，而不是只约束 top。
4. **正式化 hinge 约束**：`seed_override` 只是诊断 overlay。如果采用，需要正式改动 `fp107_object_perception` 并重新部署。
5. **手的遮挡**：去除桌面以上深度只在剪刀放平时有效；拿起后不能用这个方法。
6. **XY scaled 打印件还没有做 hinge 约束测试。**
7. **延迟**：38 ms > 33 ms，30 Hz 时会积压。需要降低 Jetson 负载，或降低 tracking 频率。

## 数据位置（未纳入版本库）

| 内容 | 位置 |
|---|---|
| canonical 1x 录像与回放 | Jetson `~/foundationpose/results/scissors-video-20261202/`（take1、runs/、eval_take1_30hz/） |
| canonical 1x 诊断与 hinge 结果 | Mac `results/scissors_tags/video_take1_20261202/diag/`（handcut_vs_original.png、hinge_vs_original.png、eval_hinge_30hz/overlay.mp4） |
| hinge 诊断 overlay | Jetson `~/foundationpose/results/scissors-hinge-build-20261202/` |
| XY scaled 录像 | Jetson `~/foundationpose/results/scissors-video-newprint-20261203/`（take1/2/3） |
| XY scaled 回放结果 | Mac `results/scissors_tags/video_newprint_20261203/eval_take3_30hz/`（joint.csv、tags.csv、opening_vs_tag.png、sheet_overlay.jpg） |
| XY scaled 第一帧 mask | lab `~/Workspace/scissors_newprint/video/` |
