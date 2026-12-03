# robot-perception

本仓库是 Tianji 机器人视觉工具的 Python package，覆盖两部分：头部 D435 相机标定，以及 workstation 上的物体识别——由本地 SAM2.1 生成 mask、Jetson 上的 FoundationPose 服务完成 registration 与 tracking。头部 D435 的当前外参结果见 [extrinsics_base_link_20261110.json](config/cameras/d435/extrinsics_base_link_20261110.json)。包内工具只发起采集与识别请求，不控制机器人、不发布 TF、不启动相机驱动。

物体位姿测量有两条入口。一次性 frame0 测量在物体与相机静止时冻结一张 RGB-D、做一次 registration，返回物体的 position 与 quaternion，适合任务初始化或维护性核对；persistent `ObjectPoseAdapter` 在初始化后由 native tracking 随新 RGB-D 持续更新，policy rollout 中逐拍读取最新观测。两条入口返回的都是物体 mesh 原点（original_mesh_origin）在 `base_link` 中的位姿，不是 grasp point，也不构成运动授权。

## 仓库结构

```text
robot-perception/
├── src/robot_perception/     # Python package
│   ├── calibration/          # 标定 CLI、固定相机几何、session 采集、离线诊断、剪刀 tag 标定
│   ├── object_recognition/   # 物体识别 client 与公共类型
│   │   ├── frame0/           # 一次性位姿测量的命令行入口
│   │   ├── ros/              # ROS transport 集成
│   │   ├── sam2/             # SAM2.1 mask provider 与 prompt 交换
│   │   └── tracking/         # persistent ObjectPoseAdapter 与观测缓存
│   └── ui/                   # 可选的 PyQt5 标定界面
├── tests/
│   ├── calibration/          # 标定回归测试
│   ├── object_recognition/   # 识别链路回归测试
│   └── packaging/            # 打包与 entry point 测试
├── config/                   # 版本化的相机、标定板与 DDS 配置
├── scripts/                  # 剪刀实验脚本（Jetson 采集/FP 回放，lab SAM2 mask），不随 package 安装
├── docs/                     # 使用说明与专项文档
├── data/                     # 保留的标定证据、测试 fixtures、KettleBlack 与 Scissors 模型资产
│   └── scissors/
│       ├── canonical_1x/     # 1x 剪刀：与 FP/URDF 相同的 part mesh
│       └── model/            # XY scaled（1.4422 倍）打印件 STL 与 scale.json
└── out/                      # 保留的报告交付物
```

`config/` 中各项配置的状态与用法见 [config/README.md](config/README.md)。新的大型采集、模型权重和运行结果放在仓库外的 `robot-perception-data/`，不进入 Git。

## 安装

要求 Python 3.10+、NumPy 1.x、OpenCV contrib 与 SciPy；标定界面另需 PyQt5。本机 user-site 中的 NumPy 2 与 apt OpenCV 的 ABI 不兼容，因此本机使用本仓库时须设置 `PYTHONNOUSERSITE=1`。

```bash
export PYTHONNOUSERSITE=1
/usr/bin/python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install --no-deps .
```

`--system-site-packages` 复用系统已装的 NumPy 与 OpenCV；apt OpenCV 没有 pip 元数据，pip 不会把它识别为 `opencv-contrib-python`，所以安装使用 `--no-deps`。Package 的 import 不加载 Qt、ROS 或模型，这些只在显式使用对应入口时加载。

## 使用入口

安装后提供四个命令：

- `robot-calibrate`：标定 CLI。`rgbd-snapshot` 从已在运行的 D435 驱动采集有限帧彩色与原生深度，`arm-check` 离线生成机械臂叠图与深度残差诊断；完整子命令见 `robot-calibrate --help`，叠图检查的用法见[机械臂叠图检查](docs/calibration/arm_overlay_check.md)。
- `robot-extrinsics-ui`：PyQt5 界面，实时订阅 D435 彩色流并检测棋盘，用于内参检查与外参核对。
- `robot-recognize-frame0`：一次性 frame0 位姿测量，要求 Jetson FoundationPose 服务已在运行且本机已准备 SAM2.1 资产；参数见 `robot-recognize-frame0 --help`。
- `robot-scissors-tags`：剪刀 AprilTag 开合角离线标定。`detect` 从彩色图检测 bottom/top 两枚 tag 并算出开合角，`calibrate` 把 tag 角与量角器或 FP 角对照，拟合 sign、θ0 与残差。用法见[剪刀 AprilTag 开合角标定](docs/object_recognition/scissors_tag_calibration.md)。

`scripts/` 中是剪刀实验用的一次性脚本，不是 package 的一部分。`jetson_*` 在 Jetson 上运行（RGB-D 采集、FP 回放与 tracking 回放），其余在 lab 上运行（SAM2 part mask、tag 逐帧检测、投影图）。每个脚本的用途见[标定文档](docs/object_recognition/scissors_tag_calibration.md)。

Python 调用的公共入口从 `robot_perception.object_recognition` 导出：一次性测量用 `RecognitionClient`，persistent 读取用 `ObjectPoseAdapter`，SAM 侧用 `Sam2Provider`／`Sam2Config` 生成 mask、`CurrentSnapshotPrompt` 为当前 frozen snapshot 提供 prompt。完整可运行的示例与 prompt 目录约定见 [FoundationPose 使用 skill](.pi/skills/foundationpose-usage/SKILL.md)和 [sim2real 位姿接口](docs/object_recognition/object_pose.md)。

## 测试

```bash
PYTHONNOUSERSITE=1 python -m unittest discover -s tests -v
```

默认只运行不连接硬件的 unit 与 packaging 测试。localhost ROS 集成与真实图像 fixtures 是 opt-in，对应的环境变量开关见 `tests/` 源码中的 skip 条件。

## 文档与验证边界

专项文档：

- [FoundationPose 使用 skill](.pi/skills/foundationpose-usage/SKILL.md)：一次性与 persistent 调用、prompt 约定、相机/DDS 设置和 Jetson 配置。
- [sim2real 位姿接口](docs/object_recognition/object_pose.md)：persistent `ObjectPoseAdapter` 的调用顺序与重测语义。
- [Jetson frame0 部署](docs/object_recognition/jetson_deploy.md)：Jetson FoundationPose 服务的准备与启动。
- [头部 D435 相机标定](docs/calibration/d435_head.md)与[机械臂叠图检查](docs/calibration/arm_overlay_check.md)：标定方法、结果与诊断工具。
- [剪刀识别当前状态](docs/object_recognition/scissors_status.md)：KettleBlack 任务已关闭；Scissors 有 canonical 1x 与 XY scaled（1.4422 倍）两个打印件，两者的 registration 结果、开合角标定汇总与后续边界。
- [剪刀 AprilTag 开合角标定](docs/object_recognition/scissors_tag_calibration.md)：两个打印件各自的 sign、θ0 与误差。canonical 1x 取 `joint_pos = θ_fp + 1.28°`，XY scaled 取 `joint_pos = θ_fp + 2.92°`，两者不能互换；XY scaled 的 FP 必须用它自己的 STL mesh。
- [剪刀 tracking 已知问题](docs/object_recognition/scissors_tracking_issues.md)：视频 tracking 中 top 部件翻转的现象、原因诊断、hinge 约束测试结果与未解决的问题。
- 附加材料：[候选方案评估](docs/object_recognition/algorithm_options.md)、[水壶识别计划](docs/object_recognition/kettleblack_plan.md)、[剪刀识别实施方案](docs/object_recognition/scissors_recognition.md)、[剪刀 sim2real 接入说明](docs/object_recognition/scissors_sim2real.md)、[部署与感知路线](docs/vision_deployment_plan.md)。

真实 one-shot 与 persistent 短测都曾在真实 Jetson 链路上跑通；本轮精简重组后尚未在真实 Jetson 上重跑。完整 30 Hz policy rollout、动态精度、freshness 认证与长期稳定均未验收；返回的物体位姿不构成精度认证或运动授权。

## 授权

本仓库当前没有开源 license；创建远端与公开发布须另行批准。
