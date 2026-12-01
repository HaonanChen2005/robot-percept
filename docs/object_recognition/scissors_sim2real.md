# 剪刀 sim2real 接入说明

本文记录最终部署 `model_14900` 时 actor 的实际输入与系统责任分工，是部署侧的契约文档。识别器的实现（D435、SAM2.1、FoundationPose、角度估计）见 [剪刀识别实施方案](scissors_recognition.md)，本文不重述识别算法。

下文区分已对照配置与代码核对的事实、已验证的实测记录、部署应遵守的约定（plan）与未核实项；未核实项就地标注。

## 1. 目标与证据性质

目标是说明 camera-only 部署时 124 维 actor 输入的每一项由谁提供、在什么 frame、以什么单位进入网络，以及验收按什么顺序进行。

`model_14900` 的现有证据是仿真回放录像，不是实机记录：`/home/daisy/regrind-development/runs/hand2-wuji-sim-six-latest-review-20261128T035040Z/scissors/videos/play/model_14900-step-0.mp4` 与 `/home/daisy/regrind-development/out/weekly_report_20261128/assets/videos/scissors_model14900_replay.mp4` 是同一文件（md5 相同），前者位于训练 run 的 `videos/play/` 目录，后者是周报资产副本，内容为 Isaac 仿真中 policy play 的回放，不构成 task-success 证明。checkpoint `model_14900.pt` 存在于同一 run 目录，可冻结作为接口工程 checkpoint，用于固定输入契约与做 parity 对照；policy 本身的任务成功率仍需单独验收。注意：识别资产包 manifest 的 `checkpoint_reference` 指向另一个 run 的 `model_19999.pt`（`included: false`），与 `model_14900` 不是同一个 checkpoint，两者不混淆。

## 2. actor 输入：124 维分解

actor 输入共 124 维，按顺序来自五个来源。以下分解已逐项对照训练配置 `/home/daisy/regrind-development/runs/hand2-wuji-sim-six-latest-review-20261128T035040Z/scissors/params/env.yaml`（`observations.policy` 段自 1043 行起）与实现 `/home/daisy/regrind-development/repos/regrind/source/regrind/regrind/tasks/manager_based/dexterous/mdp/{observations,commands,actions}.py` 核对。

1. 物体状态 10 维（history_length 0，只有当前帧），部署时由视觉提供实际物体状态：
   - `object_pos` 3：训练中为 `root_pos_w − env_origins`（commands.py `current_object_pos`）；
   - `object_ori` 6：`matrix_from_quat(root_quat_w)` 取前两列、按 row-major 展开为 `[R00,R01,R10,R11,R20,R21]`（observations.py 的 `mat[..., :2].reshape(N, -1)`，展开顺序已用数值实验核对）；simulator quaternion 为 Isaac `wxyz`；
   - `object_joint` 1：articulation `joint_pos`，raw rad。
2. 机器人反馈 58 维（history_length 2，flatten 后旧帧在前、新帧在后）：
   - `hand_wrist_pos` 3×2=6：robot articulation 的 `root_pos_w − env_origins`；
   - `hand_wrist_rot6d` 6×2=12：robot `root_quat_w` 的同上 Rot6D；
   - `hand_joint_pos` 20×2=40：20 个 actuated 关节，`relative_to_default: true`，即减 default 后的相对值；关节顺序按 env.yaml `joint_pos` action 的 `joint_names`（`preserve_order: true`）。
3. `last_action` 26 维（history 0）：runtime 缓存的上一步 action，即 SE3 root_pose 6 维（`SE3ImpedanceActionTerm.action_dim = 6`，`body_name: r_mount`）加手指 `joint_pos` 20 维。
4. phase 1 维（obs term `command`，即 `generated_commands`）：`phi = timesteps_in_current_demo / demo_length`，是进度标量，不是 object target。
5. action-base reference 29 维（history 0）：`action_base_wrist_pos_and_rot6d` 9（base pos 3 + Rot6D 6）与 `action_base_hand_joint_pos` 20。两个 action term 均为 `base_action_source: motion_target`，即这组 reference 就是 controller 计算增量所用的 base：policy 输出是加在该 base 上的 delta，部署时 observation 中的 base 与 action 执行使用的 base 必须来自同一份 reference。

合计 10 + 58 + 26 + 1 + 29 = 124。critic 比 actor 多 `fingertips_pos` 与 `hand_joint_vel` 等项，它们不属于 actor 推理输入；object velocity 与 hinge velocity 不在 actor 输入中，视觉端不需要为这两个量扩展接口。

## 3. 部署时的转换契约

robot-perception 当前 persistent 链路输出为 `base_link` frame、参考点 `original_mesh_origin`、position 单位 m、quaternion `xyzw`（见 [real sim2real 的物体位姿接口](object_pose.md)）。进入 actor 前必须完成以下转换，任一环节出错 normalizer 都无法修复：

1. frame：`base_link` → 部署 task frame（对应训练时 `root_pos_w − env_origins` 的世界系约定），原点的部署对应物需在 builder 中显式定义；
2. 参考点：`original_mesh_origin` → bottom articulation root；识别侧资产包已冻结 bottom OBJ 与源 frame 的关系，物理对齐参数来自识别方案的标定产物；
3. 姿态：`xyzw` → `wxyz` → 3×3 rotation matrix → 前两列 row-major `[R00,R01,R10,R11,R20,R21]`；
4. `object_joint` 保持 raw rad，不做 degree 转换、range 归一化或 offset。

全部 124 维统一进入 checkpoint 内的 normalizer：`CustomActorCritic` 按 `actor_obs_normalization: true` 对 actor 输入构造 `EmpiricalNormalization(num_actor_obs)`（本任务即 124 维，实现见 `repos/regrind/source/regrind/regrind/modules/actor_critic.py`）。视觉端不自行归一化；frame、quaternion 顺序与单位的转换必须在拼接前完成。

history 语义由 runtime 一致复现：robot 三项 history_length=2，IsaacLab CircularBuffer flatten 后旧帧在前、新帧在后；reset 会先清空 buffer，但 reset 后第一次 append 会把该 env 的所有 history 槽位都填成首个样本，因此首帧 observation 的两份 history 相同，随后按旧帧到新帧更新，而不是用 0 补足首帧历史。object 三项、`last_action`、phase、action-base 均无 history。

## 4. 视觉与 runtime 的责任分工

视觉侧只负责第 2 节第 1 项：同拍、fresh 的物体 10 维，失败时 fail-closed。识别器的内部建设与验证见 [剪刀识别实施方案](scissors_recognition.md)。

runtime 侧负责其余全部输入与输出处理：robot root 与 hand20 的 feedback/FK（frame、关节顺序与 default 约定由 runtime 保证）、`last_action` 缓存、phase（部署时 demo step 计数与 `demo_length` 的语义需定义）、action-base reference 29 维（由 demo/reference 流提供，并与 action 执行同源）。26 维 action 的后续处理（scale/clip、加回 motion target base、PD/IK、机器人执行）属于下游工作，不由 recognition wrapper 负责。

## 5. 配置依据与当前缺口

配置依据为上述 run 的 `params/env.yaml` 与 `params/agent.yaml`；注意 env.yaml 内 usd 与 log 的绝对路径指向训练主机 `/home/daij/26SummerShi/...`，与本机路径不同。实现依据为第 2 节列出的 mdp 文件与 actor_critic.py。

当前缺口均已核对存在：

- robot-perception 内没有 124 维真实 observation builder：源码中不存在 rot6d 展开、last_action 缓存或 action-base 拼接的处理。
- 早前引用的 `scripts/arctic_deploy/offline_contract.py` 在本机不存在（已搜索确认，含 `scripts/arctic_deploy/` 目录本身），不再作为依据。唯一的 play 入口是 `repos/regrind/scripts/rsl_rl/play.py`，它从 Isaac 环境取 obs（`env.reset` / `env.step`）并按 checkpoint 内的 normalizer 推理；相机画面不经过任何已验证路径进入 actor 输入。
- 同拍 fresh 的物体 10 维：现有 persistent 链路 `freshness_verified` 恒 false；2026-11-26 实测 300 拍中 281 拍取得新 sequence、19 拍因无更新被拒绝，RGB header 到同机接收 p95 为 69.221 ms，每拍 30 Hz 新观测覆盖未满足。
- 固定的 checkpoint/normalizer/config 组合、reference 与 action processing 链路、deadline/fail-closed/cleanup 机制与日志记录均未建立。

训练中 object 与 robot 观测项带有 reset 时采样的 0–2 控制步连续延迟（object 三项同属一个 consistent group、共享同一 lag）与小幅噪声（位置 ±2 mm、姿态 ±0.02 rad、关节 ±0.02 rad）。这是训练条件而非实测容限：不能据此豁免真实观测误差，也不允许用 hold-last 填补来掩盖重复观测。

## 6. 验收顺序

验收分四步，前一步不通过不进入下一步：

1. 无运动固定输入：simulator 与 camera-only 两条路径做 124 维逐项 parity，并对 26 维 action 输出做对照；parity 允差由用户冻结，本文不给数值。
2. camera-only live 观测验收：同拍、freshness、fail-closed 满足冻结协议。
3. 实机首帧与整段运行：需单独批准后执行。
4. 固定协议的 task-success 验收。

parity 通过或单次识别成功都不等于实机成功；视频、资产 hash 与单次 registration 也不能替代上述验收。

## 7. 待用户决策

进入下一阶段前需要用户回答三个问题：

1. 主识别资产已选定为 object-local `(s,s,1)` 的 XY scaled scissors；进入实测前需确认实物与 `data/scissors/model/` 中的几何一致，并确认是否允许测量、贴标。
2. `model_14900` 是否冻结为接口工程 checkpoint，policy 另行验收。
3. 是否允许在两片剪刀上贴 AprilTag，仅用于离线角度真值。
