# 剪刀识别当前状态

本文记录 Scissors 在真实 D435 数据上的三次 FoundationPose 实验及其边界。识别机制与后续实施见[剪刀识别实施方案](scissors_recognition.md)，进入 actor 的输入契约见[剪刀 sim2real 接入说明](scissors_sim2real.md)。

## 当前结论

KettleBlack 任务已关闭。Scissors 有两个实物：

- **canonical 1x 打印件**（[canonical 1x 原版剪刀资产](../../data/scissors/canonical_1x/)）：已完成 bottom frame0、top frame0 和同帧双 part 三次真实实验，确认了分部件 registration 链路可以运行。
- **XY scaled 打印件**（按 `data/scissors/model/scissors_{bottom,top}_xy_scaled_mm.stl` 打印，x、y 方向 1.4422 倍）：2026-12-03 起实测。

两个实物都用 AprilTag 参照完成了开合角标定，都是 sign = +1。详见[剪刀 AprilTag 开合角标定](scissors_tag_calibration.md)。

| 实物 | 姿态 × pair | registration | θ0 | 映射 | FP − tag RMS / 最大 |
|---|---|---|---|---|---|
| canonical 1x（2026-12-02） | 7 × 3 | 42/42 | −1.28° | θ_fp + 1.28° | 1.33–1.37° / 2.62° |
| XY scaled（2026-12-03） | 13 × 3，张角到 75.8° | 78/78 | −2.92° | θ_fp + 2.92° | 0.56–0.73° / 1.82° |

两个映射不能互换：每个实物用自己的 θ0。XY scaled 打印件的 FP 必须用它自己的 STL mesh；用 canonical 1x mesh 时 FP 会把部件立起或翻转。这些仍是单帧 registration 结果，不含 persistent tracking。

## 为什么同一套 FoundationPose 支持 KettleBlack 与 Scissors

FoundationPose 在这里执行 **model-based single-rigid 位姿估计**：每次估计接收一个已知米制 mesh、RGB-D、相机内参和对应 mask，registration 建立初始位姿，tracking 再随新观测持续更新。输出是 `original_mesh_origin` 在配置坐标系中的 6D pose；本次实验的配置为 `base_link`，position 单位为 m，quaternion 顺序为 `xyzw`。

KettleBlack 是单个刚体，因此使用一个 mesh、一个 mask 和一个识别 session。Scissors 是 articulated 物体，当前方法把它拆成 bottom 与 top 两个刚体，分别提供 part mesh 和 part mask，再复用同一套 single-rigid FoundationPose 服务与 TensorRT engines。TensorRT engines 是已训练 FoundationPose 网络的推理部署，不是为 KettleBlack、ScissorsBottom 或 ScissorsTop 分别重新训练的模型；物体切换主要改变 mesh、mask 与 object binding。

## 三次真实实验

下表的 position 和 quaternion 均对应 `base_link` 中的 `original_mesh_origin`，数值保留 9 位小数。原始 JSON 和 RGB-D 保留在本机 `results/` 实验目录，未纳入版本库。

### Bottom 与 top 的独立 frame0 registration

第一次实验成功执行一次 bottom frame0 registration，第二次实验成功执行一次 top frame0 registration。两次使用不同真实帧，均不是 persistent live session。

| 实验 | position (m) | quaternion (xyzw) |
|---|---|---|
| bottom frame0 | `[0.067512195, -0.394969604, 0.583221300]` | `[0.820689903, -0.571026756, -0.009637606, -0.017425379]` |
| top frame0 | `[0.067512762, -0.397536815, 0.580653761]` | `[0.826852294, -0.556566261, -0.063151320, 0.050608225]` |

Bottom mesh 投影总体跟随长手柄与对应刃面，仍有像素级边缘偏移；这张投影图用于检查 registration 是否合理，不用于证明绝对位姿精度。

![Bottom frame0 的 mesh 投影](assets/scissors_status/bottom_frame0_projection.png)

Top mesh 投影总体跟随圆手柄、铰链颈部与对应刃面；mask 仍有少量手柄孔洞泄漏和边界多覆盖。

![Top frame0 的 mesh 投影](assets/scissors_status/top_frame0_projection.png)

### 同帧双 part registration

第三次同帧实验让 bottom 与 top 两路识别回放**同一份已记录 RGB-D**，再分别做一次 registration。两个 action session 的 frame token 不同不代表输入帧不同；这里的同帧由相同记录输入保证。相反，两个独立 live session 各自取帧并不自动保证同拍。

| Part | position (m) | quaternion (xyzw) |
|---|---|---|
| bottom | `[0.113151858, -0.438793390, 0.585875096]` | `[0.776784677, -0.629551078, -0.007938289, -0.014421832]` |
| top | `[0.113783216, -0.438959659, 0.583841307]` | `[0.896794856, -0.439480578, -0.041203731, 0.030299494]` |

![同一份 RGB-D 上的 bottom/top 双投影](assets/scissors_status/sameframe_dual_projection.png)

## Joint candidate 的含义

现有 FoundationPose `Observation` 原生只提供单个刚体位姿，不包含剪刀 joint。当前候选角来自同帧 bottom/top pose 的后处理，而不是服务直接输出。令两者旋转矩阵为 \(R_{bottom}\) 与 \(R_{top}\)，先计算

\[
R_{rel}=R_{bottom}^{T}R_{top}.
\]

在 joint origin 为 0、hinge axis 为 `[0,0,-1]`、零位时两个 link frame 重合的约定下，候选角取 `atan2(Rrel[0,1], Rrel[0,0])`。本次计算结果为 **0.447702082 rad = 25.651440°**；用户用数字量角器实测约 **30°**，两者数值差约 **4.35°**。这次实验时 physical zero/sign 尚未标定；2026-12-02 的标定给出 sign = +1、θ0 = −1.28°（见下一节）。这个 4.35° 是单次、未标定的对照，不作为误差结论。

结果中的 **6.7566°** 是 \(R_{rel}\) 与由该候选角构造的纯 `-Z` 旋转之间的旋转残差，用于检查两个独立 6D pose 是否符合理想 hinge；它不是 `30° − 25.65°`，也不是 ground-truth 误差。两个 `original_mesh_origin` 的间距 **2.136 mm** 同样只是共享铰链约定下的几何一致性指标，不是位置误差上界。

## 开合角标定（2026-12-02）

两枚 tag36h11（ID 0 贴 bottom、ID 1 贴 top，黑框实测 24.0 mm）提供离线参照。tag 角在 7 个姿态（3 个闭合位、10°/20°/30°/45°）上与量角器相差约 1.0° RMS，可以作为参照。同一批 RGB-D 上，part mask 由 SAM2 在剪刀裁剪图上生成，FP 在 Jetson 容器中逐 pair 回放。

| 指标 | 结果 |
|---|---|
| sign | +1（三组 pair 一致） |
| θ0 | −1.35° / −1.37° / −1.12°，平均 −1.28° |
| FP − tag | RMS 1.33–1.37°，最大 2.62° |
| free slope | 0.974–0.989 |
| 离轴旋转 `fp_hinge_residual_deg` | 4–23°，pair 之间变化大 |

误差主要是每个摆放姿态的固定偏差，同一姿态的 pair 之间只差 0.3–1.2°。离轴旋转大说明 FP 对薄平部件的离面倾斜约束弱；开合角投影到铰链轴后基本不受影响。机制、工具、流程和数据位置见[剪刀 AprilTag 开合角标定](scissors_tag_calibration.md)。

## 开合角标定：XY scaled 打印件（2026-12-03）

tag 配置相同（ID 0 贴 bottom、ID 1 贴 top，黑框 24.0 mm）。13 个姿态：3 个闭合位，量角器 7.6°、10°、20.1°、21.45°、29.95°、45.05°、52°、58.2°、60°、75.8°。

tag 参照本身：相对量角器的固定偏差 −1.20°（标准误 ±0.36°），去除偏差后残差 RMS 1.07°、最大 1.85°，斜率 1.013。残差主要来自量角器读数。

FP 使用打印件的 STL mesh（转换为米制 OBJ，无纹理），在隔离的 domain 175 上逐 pair 回放。part mask 用自动 prompt + SAM2 生成，按姿态从三轮结果中选最好的一轮。

| 指标 | 结果 |
|---|---|
| sign | +1（三组 pair 一致） |
| θ0 | −2.95° / −2.96° / −2.85°，平均 −2.92° |
| FP − tag | RMS 0.56–0.73°，最大 1.82° |
| free slope | 0.984–0.993 |
| 离轴旋转 `fp_hinge_residual_deg` | 2–19°，中位 6.5–8.2° |

误差约为 canonical 1x 的一半。同一姿态 3 组 pair 的 FP 角相差中位 0.67°，最大 1.86°（open21.45_a，该姿态三组 pair 共用一个 mask）。

## 当前边界与下一步

所有实验都是单帧 registration，`freshness_verified=False`；Scissors 尚无 persistent tracking。开合角已有标定映射和误差估计，但只覆盖剪刀平放、tag 朝上、约 0.7 m 的条件；张角范围 canonical 1x 到 45°，XY scaled 到 75.8°。标定用的 mask 来自裁剪图上的 SAM2，比正式全图 worker 更好。

sim/URDF 与正式服务的 FP 配置仍使用 canonical 1x mesh。识别 XY scaled 打印件时，FP mesh 必须换成它的 STL；sim 中的剪刀尺寸和铰链位置也与它不一致。

同帧实验结束时的部署记录显示：Jetson 在 domain 0 保留 `ScissorsTop` 空闲 coordinator，native graph 与 active recognition session 均未运行；D435 参数未改，`ScissorsBottom` 与 `KettleBlack` 配置保留。2026-12-02 的回放全部在隔离的 domain 175 上运行，没有改动 domain 0 的服务。

下一步：

1. canonical 1x 打印件的 `joint_pos` 已确定取 θ_fp + 1.28°（用户 2026-12-02 决定，见[标定文档](scissors_tag_calibration.md)）。XY scaled 打印件取 θ_fp + 2.92°（用户 2026-12-03 决定）。接入时写进[剪刀 sim2real 接入说明](scissors_sim2real.md)。
2. 如果后续以 XY scaled 打印件为识别对象：正式服务的 `ScissorsBottom`/`ScissorsTop` 配置换成它的 STL mesh，sim/URDF 换成相同比例的资产。
3. 视频 tracking 已测（两个打印件各一段）：手持操作时 top 部件会翻到镜像状态，tracking 目前不能用于 policy。现象、诊断和 hinge 约束测试见[剪刀 tracking 已知问题](scissors_tracking_issues.md)。
4. 如果下游需要部件的完整 6D 姿态，做 hinge-constrained refinement，减小离轴旋转。
5. 用正式全图 mask 链路复测开合角误差，再进入 persistent tracking 和 actor 接入。
