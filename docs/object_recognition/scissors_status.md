# 剪刀识别当前状态

本文记录 Scissors 在真实 D435 数据上的三次 FoundationPose 实验及其边界。识别机制与后续实施见[剪刀识别实施方案](scissors_recognition.md)，进入 actor 的输入契约见[剪刀 sim2real 接入说明](scissors_sim2real.md)。

## 当前结论

KettleBlack 任务已关闭。Scissors 当前实测使用 [canonical 1x 原版剪刀资产](../../data/scissors/canonical_1x/)，已完成 bottom frame0、top frame0 和同帧双 part 三次真实实验；这些结果确认了分部件 registration 链路可以运行，但尚不构成持续跟踪或 metric accuracy 结论。

XY scaled 版本正在打印，留作后续识别目标。它的网格位于 `data/scissors/model/`，与本次 canonical 1x 实测分开使用，不能把打印版本写成当前实测对象。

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

在 joint origin 为 0、hinge axis 为 `[0,0,-1]`、零位时两个 link frame 重合的约定下，候选角取 `atan2(Rrel[0,1], Rrel[0,0])`。本次计算结果为 **0.447702082 rad = 25.651440°**；用户用数字量角器实测约 **30°**，两者数值差约 **4.35°**。physical zero/sign 尚未标定，因此这个候选值还不是 policy-ready raw joint，单次差值也不是 metric accuracy 结论。

结果中的 **6.7566°** 是 \(R_{rel}\) 与由该候选角构造的纯 `-Z` 旋转之间的旋转残差，用于检查两个独立 6D pose 是否符合理想 hinge；它不是 `30° − 25.65°`，也不是 ground-truth 误差。两个 `original_mesh_origin` 的间距 **2.136 mm** 同样只是共享铰链约定下的几何一致性指标，不是位置误差上界。

## 当前边界与下一步

三次实验均为 registration，`freshness_verified=False`；Scissors 尚无 persistent tracking、policy-ready raw joint 标定或 metric accuracy 结论。投影总体对齐但仍有边缘偏移，mask 也存在孔洞泄漏，因此当前证据支持“分部件链路已跑通”，不支持“实机识别精度已验收”。

同帧实验结束时的部署记录显示：Jetson 在 domain 0 保留 `ScissorsTop` 空闲 coordinator，native graph 与 active recognition session 均未运行；D435 参数未改，`ScissorsBottom` 与 `KettleBlack` 配置保留。

下一步用 AprilTag 与数字量角器标定 zero/sign，并做多个开合角对照。AprilTag family、ID、黑框实测尺寸及安装方式仍待确认，采购标称尺寸不能替代实测。若同帧几何残差持续存在，再考虑 hinge-constrained refinement；之后才进入 persistent tracking 和 actor 接入。
