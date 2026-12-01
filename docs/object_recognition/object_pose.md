# real sim2real 的物体位姿接口

`initialize_frame0()` 与 `read_object_pose()` 面向完整 real sim2real 部署：前者在任务开始或场景 reset 时取得初始物体位姿并建立持续观测，后者在 policy rollout 中向 policy 提供当前物体位姿。frame0 只是开始，不是整个 rollout 的静态替代。

当前实现已是 persistent 链路：Jetson Initialize 与 workstation ObjectPoseAdapter 已接通 registration、seed handoff、first tracking 与持续 Observation 的 session；初始化等到首条有效 tracking 才结束并保持 session，随后 native tracking 随新 RGB-D 在后台更新，read 每拍读取最新观测。2026-11-26 的真实跨机测试跑通了这条链路，但完整 30 Hz policy 尚未通过，见下文实测一节。底层一次性接口 recognize_frame0 的用法见 [FoundationPose 使用 skill](../../.pi/skills/foundationpose-usage/SKILL.md)，部署与完整数据见 [Jetson 部署](jetson_deploy.md)。

## 调用逻辑

任务按固定顺序使用这两个接口：静止摆放后初始化一次，再在 rollout 中逐拍读取。registration 与 SAM 只在初始化时运行一次，不进入控制循环；`read_object_pose()` 只读取已有观测，不触发新测量。

```text
物体与相机静止摆放
      │
      ▼
initialize_frame0()：冻结 RGB-D → SAM mask → registration
      │   → seed 交给同 session 的 native tracking → 等首条有效 tracking
      ▼
session 保持：native tracking 随新 RGB-D 在后台持续更新
      │
30 Hz rollout 每拍：read_object_pose() + robot feedback
      │   → policy → online IK → 机器人执行
      ▼
任务结束或 reset：清理 session，需要时重新 initialize
```

## 当前接口

用 `ObjectPoseAdapter(client, limits=Frame0Limits(...))` 构造；client 由 caller 创建并负责关闭，任务结束或 reset 时的 session 清理也由 caller 通过 client 完成。`initialize_frame0(mask_provider, *, prompt=None, object_id='KettleBlack', cancellation=None)` 执行一次阻塞初始化：冻结图像、生成 mask、一次 registration，随后等同 session 的首条有效 tracking，成功时 session 保持运行。

`read_object_pose()` 不调用模型或服务端，只读取本地最新观测。初始化后的首次读取可以取得 first tracking 一次；此后每次成功必须拿到新的 sequence，没有更新时抛 `RepeatedObservation`，不会返回重复值。尚未初始化或上一次重测失败时抛 `Unavailable`。

重测的安全语义：重测先 reset 旧 session 并清除旧缓存，重测失败后读取会失败，不会悄悄用回旧位姿，直到下次初始化成功。

返回位姿的约定：position 单位 m，quaternion 为 xyzw 顺序，输出坐标系是配置的 `base_link`（不等于已认证的机器人基座），参考点是 original object mesh root（original_mesh_origin）。`.result` 是本次返回的 Observation，带单调 sequence；`freshness_verified` 始终为 `False`。

## 使用示例

以下示例聚焦 adapter 的调用顺序；client、provider 与 limits 的完整构造见 [FoundationPose 使用 skill](../../.pi/skills/foundationpose-usage/SKILL.md)，这里用注释占位，示例不是可直接运行的完整脚本。

```python
from robot_perception.object_recognition import ObjectPoseAdapter

# 以下三个对象按《当前使用》的环境变量方式创建：
client = ...    # RecognitionClient(RosTransport(namespace="/fp107"))
provider = ...  # 本次调用的 CurrentSnapshotPrompt（要求 prompt directory 尚不存在）
limits = ...    # Frame0Limits(timeout_s=240.0, mask_timeout_s=120.0, cleanup_timeout_s=15.0)

try:
    adapter = ObjectPoseAdapter(client, limits=limits)
    adapter.initialize_frame0(provider)   # 阻塞初始化，首条有效 tracking 就绪后返回
    pose = adapter.read_object_pose()     # 本地最新观测；此后成功必须拿到新 sequence
    print("position (m):", pose.position_xyz_m)
    print("quaternion (xyzw):", pose.quaternion_xyzw)
finally:
    client.close(timeout=limits.cleanup_timeout_s)
```

再次测量时重新构造 provider 与新的 prompt directory，并针对新的 snapshot 提供当前 prompt；重测会先 reset 旧 session，成功后锚点替换。

## 一次真实测试（2026-11-26）

这次跨机测试用真实新 snapshot 跑通了完整链路：一次 SAM、一次 registration、同 session first tracking，随后 10 s、300 拍非阻塞 read 循环。300 拍中 281 拍取得新 sequence、19 拍 `RepeatedObservation`、0 `Unavailable`/fault；Jetson 同机 tracking 输出约 30 Hz，但跨机每拍都有新观测的要求未满足。完整数字与 latency 表见 [Jetson 部署](jetson_deploy.md)。

下一步是在接入真实 policy 之前，把每拍新观测覆盖与完整 latency 做到要求以内，并用运动中的目标验证动态 tracking；这不是再次接入已有的 tracking 路径。

## 注意事项

- 初始化测量期间物体与相机保持静止；移动后由任务层重新 `initialize_frame0()`，wrapper 不做运动检测。
- prompt 必须属于本次新 snapshot，旧帧的 prompt 会被拒绝。
- `RepeatedObservation` 表示本拍没有新观测，调用方应按任务安全要求处理，不能把它当作新的当前位姿。
- 返回的是物体位姿，不是 grasp point，也不构成 freshness、accuracy 或运动授权。
