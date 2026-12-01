# 剪刀识别实施方案

本文说明如何用固定头部 D435 估计实体剪刀的 bottom root 6D pose 和 `scissors_joint` 开合角。内容先解释识别机制，再列出剪刀专用资产与现有可复用基础，最后给出实施顺序。物体观测进入 actor 的输入契约见 [剪刀 sim2real 接入说明](scissors_sim2real.md)，本文不展开该部分，也不控制机器人。

## 1. Mental map：从两个刚体位姿得到剪刀状态

剪刀不是单一刚体。对当前任务，剪刀状态可以表示为 **bottom link 的整体 6D pose，加上 top link 相对 bottom link 的一个铰链角**。因此，主路线先分别估计 bottom 和 top 的刚体位姿，再利用 hinge 约束计算关节角，而不是让一个网络直接从图像回归全部状态。

```text
离线准备：实物与 mesh 对齐 + root/hinge 约定 + D435 标定
                              │
                              ▼
                     同一帧 RGB-D + 相机内参
                              │
          RGB + prompt ──► SAM2.1 ──► bottom/top mask
                              │
          ┌───────────────────┴───────────────────┐
          ▼                                       ▼
RGB-D + bottom mask + bottom mesh        RGB-D + top mask + top mesh
          │                                       │
          └──────────► FoundationPose ◄───────────┘
                              │
                bottom/top 6D pose（camera frame）
                              │
                    相机外参变换到 base_link
                              │
              ┌───────────────┴────────────────┐
              ▼                                ▼
       bottom root 6D pose             两个 part 的相对旋转
                                              │
                                       hinge 约束与实物标定
                                              │
                                     scissors_joint（raw rad）
```

这里的“识别”是目标部件分割和位姿估计，不是任意场景中的剪刀类别检测。SAM2.1 根据 box 或 points prompt 输出 2D mask，解决哪些像素属于 bottom 或 top；它不知道三维位置、mesh 或关节角。整剪 mask 不能替代 part mask，因为两个部件会发生相对运动。

FoundationPose 接收 RGB-D、相机内参、part mask 和已知米制 mesh，把刚体模型对齐到当前观测。初始化时通过 registration 建立全局位姿，后续通过 tracking 利用前序位姿持续更新。现有 persistent 接口遵循同一分工：`initialize_frame0()` 完成初始化并建立 session，`read_object_pose()` 只读取最新 tracking 结果，不会在控制循环中重新 registration。

相机坐标系中的 part 位姿通过已标定外参进入 `base_link`：

\[
{}^{base}T_{part} = {}^{base}T_{camera}\,{}^{camera}T_{part}.
\]

令 bottom 和 top 在同一坐标系中的旋转分别为 \(R_b\) 和 \(R_t\)，则 top 相对 bottom 的旋转为：

\[
R_{rel}=R_b^T R_t.
\]

整体旋转在这一步被消去，剩余相对旋转用于计算开合角。在 hinge axis 为 `[0,0,-1]`、零位时两个 link frame 重合的理想条件下，\(R_{rel}=R_z(-\theta)\)，因此：

\[
\theta=\operatorname{atan2}(R_{rel}[0,1],R_{rel}[0,0]).
\]

该公式说明了几何机制，但实机还需标定 link frame 的固定偏移、zero 和正方向，并把测得的相对旋转映射为 simulator 的 `joint_pos`。如果相对运动明显偏离 hinge axis，应检查 part pose、mesh 和标定，而不是直接输出角度。

最终交给部署侧的是 bottom position、bottom Rot6D 和 joint angle 组成的 10 维物体观测。bottom pose 与 joint angle 必须来自同一观测时刻；没有新观测或任一部件估计失效时，本拍观测无效，不能用旧值冒充当前状态。

## 2. 资产与可复用基础

### 2.1 识别资产：canonical 1x 实测与 XY scaled 后续目标

当前真实 D435 实测使用 canonical 1x 原版剪刀，bottom/top OBJ、USD 和材质位于 [data/scissors/canonical_1x/](../../data/scissors/canonical_1x/)。bottom frame0、top frame0 与同帧双 part registration 均使用这套米制网格，结果见[剪刀识别当前状态](scissors_status.md)。

XY scaled 版本 `scissors_xy144224957` 正在打印，留作后续识别目标，本地副本位于 [data/scissors/model/](../../data/scissors/model/)，包含 bottom/top OBJ、对应的 articulated USD 和 object-local 缩放记录。它不与本次 canonical 1x 实测混写。

这份后续资产采用 object-local scale `(s, s, 1)`，其中 `s = 1.4422495703074083`。缩放已经写入米制 OBJ 顶点，识别时直接加载 bottom/top 文件，不再乘缩放系数，也不做 recenter。评价打印版本时应按缩放后 bottom 的 x 方向跨度约 294.92 mm 核对实物，不再按 canonical 1x 的约 205 mm 判断。源 candidate 的 URDF 保留 joint origin `0` 和 axis `[0,0,-1]`；实物的 zero、正方向以及 mesh 到 training root 的对齐仍需标定。选择 XY scaled 资产也不等于 `model_14900` 已使用该尺度训练或已完成实机动力学验收，policy 兼容性仍按 sim2real 文档单独评估。

### 2.2 现有可复用基础

固定头部 D435 的内参和 `base_link` 外参已经核对，可直接复用，前提是相机和支架保持固定，见 [头部 D435 相机标定](../calibration/d435_head.md)。Workstation 已有 SAM2.1 `Sam2Provider`、`RecognitionClient`、`ObjectPoseAdapter` 以及 ROS2/`fp107_interfaces`，接口语义见 [物体位姿接口](object_pose.md)。

Jetson 已有 TensorRT engines 和 single-rigid FoundationPose registration/tracking service，当前配置绑定 KettleBlack mesh。剪刀 bottom 基线可以新增独立的 object binding 和配置，复用现有服务实现，不改变 KettleBlack 配置。现有 `Observation` 只有单个刚体位姿，没有 joint 字段，所以完整 articulated 输出仍需在离线方法成立后扩展。

CAPTRA 权重和官方 README 已归档在 `/home/daisy/robot-perception-data/models/captra/`，可作为后续角度估计对照；运行环境和真实 D435 效果尚未确认，不是首轮实施的依赖。

## 3. 实施步骤

### 3.1 先采集真实 RGB-D，确认几何是否可观测

用固定 D435 记录若干开合角、位置和朝向下的剪刀 RGB-D，再补充典型手部遮挡。先检查 bottom、top 和金属刃面的有效 depth，确认缺失主要出现在哪些部件和视角，同时保留对应 RGB 供 mask 检查。

如果 bottom 的手柄和连杆几何足以支持位姿估计，可以先建立 root 基线；如果关键部件深度持续缺失，难以区分 mesh 对齐和 registration 误差，则改用单目 RGB render-and-compare 或增加视角，不继续堆叠 RGB-D 模块。

### 3.2 用人工 mask 建立 bottom root 基线

为当前选用的 bottom OBJ 新建独立服务配置，在回放数据上使用人工确认的 bottom mask 做 frame0 registration；已完成的 canonical 1x 实验使用 `data/scissors/canonical_1x/bottom.obj`，后续打印版本再使用 `data/scissors/model/bottom.obj`。这样可以先验证 mesh、depth、内参和位姿链路，避免把 SAM2.1 的分割问题误记为位姿误差。AprilTag 或其他独立测量只提供离线 root 参照，不进入正式控制输入。

静态 registration 可评价后，再通过 `ObjectPoseAdapter.initialize_frame0()` 建立 bottom persistent session，用 `read_object_pose()` 检查持续 tracking 和丢失情况。需要重新初始化时使用当前 snapshot 和当前 prompt，旧位姿不能替代重新测量。

### 3.3 在同一批数据上估计 joint angle

离线回放时向 bottom 和 top 两路识别输入同一帧，分别取得 part pose，再计算相对旋转并投影到已知 hinge axis。通过实物测量确定 zero、sign 和固定 frame 关系，用 AprilTag 或数字量角器提供独立角度参照，比较不同姿态和开合角下的误差。

双 part FoundationPose 是首选基线，因为它复用同一位姿链路。CAPTRA 只在恢复运行环境后作为对照；只有实际结果显示它更适合当前剪刀和视角，才替换角度估计路径。

### 3.4 接入自动 mask，最后再实时化

几何和角度链路可评价后，将人工 mask 换成 SAM2.1 自动 part mask，观察分割边界、遮挡和实例选择如何影响 root 与 angle。这样可以把分割误差与位姿误差分开处理。

离线 root 和 angle 都可使用后，再设计实时输出。实时链路应围绕同一 snapshot 产生 bottom pose 和 joint angle；是在现有 service 中支持同步 multi-part，还是合并为 root+angle 单通道，根据离线结果选择。两个独立 live session 各自取帧不能保证同拍，不能直接作为 policy-ready 方案。

## 4. 验证重点与当前边界

验证直接使用可复查的真实数据：先检查 depth 和 mask，再比较 root 位置/姿态误差与 joint 角度误差，最后观察 tracking loss。遮挡、缺深度和错误初始化应保留为失败样本，不用少量成功帧代表整体可行性。数值验收阈值应结合 policy sensitivity 确定，不在识别方案中预设。

当前可以确认的是：single-rigid 链路和候选资产为离线实验提供了基础。尚未确认的是：实物与资产匹配、root 的实体对齐、真实角度精度以及 live 同拍能力。现有 persistent 链路仍未证明每拍 fresh 观测，`freshness_verified` 仍为 `false`；完整实时 camera-only 部署需要在离线结果成立后另行验证。
