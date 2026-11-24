# robot-perception

Tianji 机器人相机标定与物体感知的 Python package。头部 D435 的外参已于 2026-11-10 完成并由用户签收：结果见 [extrinsics_base_link_20261110.json](config/cameras/d435/extrinsics_base_link_20261110.json)，方法与验证见[头部 D435 相机标定](docs/calibration/d435_head.md)。KettleBlack session API、SAM2.1 与无运动调用的使用方法和验证边界见[物体识别与位姿 API](docs/object_recognition.md)；production live、real tracking、跨主机时序和精度尚未验收。包内工具不控制机器人、不发布 TF、不启动相机驱动。

## 离线安装

要求 Python 3.10+、NumPy 1.x、OpenCV contrib 与 SciPy，界面另需 PyQt5。下面的命令用 `--system-site-packages` venv 复用系统已装的依赖，不下载、不升级，也不修改全局环境。

```bash
# 在仓库目录执行；source copy、venv、wheel 和验证产物均放到新的仓库外目录
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
export ROBOT_PERCEPTION_REPO="$PWD"
export ROBOT_PERCEPTION_BUILD="$(mktemp -d /tmp/robot-perception-build.XXXXXX)"
mkdir -p "$ROBOT_PERCEPTION_BUILD/source" "$ROBOT_PERCEPTION_BUILD/wheels" "$ROBOT_PERCEPTION_BUILD/outside"
tar -C "$ROBOT_PERCEPTION_REPO" \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='*.egg-info' \
  -cf - src docs setup.cfg pyproject.toml MANIFEST.in README.md provenance.json |
  tar -C "$ROBOT_PERCEPTION_BUILD/source" -xf -
/usr/bin/python3 -m venv --system-site-packages "$ROBOT_PERCEPTION_BUILD/venv"
"$ROBOT_PERCEPTION_BUILD/venv/bin/python" -m pip wheel --no-index --no-cache-dir --no-build-isolation --no-deps \
  --wheel-dir "$ROBOT_PERCEPTION_BUILD/wheels" "$ROBOT_PERCEPTION_BUILD/source"
"$ROBOT_PERCEPTION_BUILD/venv/bin/python" -m pip install --no-index --no-cache-dir --no-build-isolation --no-deps --no-compile \
  "$ROBOT_PERCEPTION_BUILD/wheels/robot_perception-0.1.0-py3-none-any.whl"
source "$ROBOT_PERCEPTION_BUILD/venv/bin/activate"
cd "$ROBOT_PERCEPTION_BUILD/outside"
robot-calibrate --help
```

注意：本机 user-site 中的 NumPy 2 与 apt OpenCV 的 ABI 不兼容，所以必须设置 `PYTHONNOUSERSITE=1`，并用 `/usr/bin/python3` 创建环境。apt OpenCV 没有 pip 元数据，pip 不会把它识别为 `opencv-contrib-python`，因此安装使用 `--no-deps`。数值核心不加载 Qt、ROS 或模型；需要订阅相机的命令使用操作人员显式加载的 system ROS。

## 标定用到的命令

- `robot-extrinsics-ui`：中文 PyQt5 界面，实时订阅已有的 D435 彩色流并检测棋盘，样本表显示每幅的 PnP 重投影 RMS；本次用于检查出厂内参。
- `robot-calibrate rgbd-snapshot`：从已在运行的驱动采集有限帧彩色与原生深度，连同 CameraInfo 和 `/tf_static` 一起保存；必须显式加 `--subscribe` 才会订阅。
- `robot-calibrate arm-check`：离线读取快照、天机关节状态和厂商 URDF，生成机械臂叠图、深度残差图和相机修正量估计。

后两个命令的参数和输出见[机械臂叠图检查](docs/calibration/arm_overlay_check.md)。包内其余命令（`check-config`、`capture`、`intrinsics`、`detect-tags`、`ee-reference`）和界面中的已知板 / eye-to-hand 求解本次标定没有使用，用法见各自的 `--help`。

## 配置、数据与测试

仓库按以下职责维护：

- `src/robot_perception/`：Python package，包含标定与 workstation 物体识别 client。
- `tests/`：developer regression；各 flat test file 的物体识别覆盖见[测试计划](docs/object_recognition/testing.md)。
- `config/`：版本化的相机、标定板、DDS 与已标定输入，说明见 [config/README.md](config/README.md)。
- `data/`：保留的 fixtures、标定证据和可复用资产。`data/vision_calibration/` 已纳入 Git，包含真实棋盘诊断 `board_diagnostic_20261109_210647/`、旧版空 session fixture `extrinsics_Q12_setup_20261109_214759/` 和完整外参复核记录 `extrinsics_recheck_20261110_2102/`；`scene_03` 的完整 20 帧 RGB-D raw replay 也保留用于历史复现。
- `docs/`：使用说明、当前接口边界与历史方案。
- `out/`：保留的报告交付物与图像；`weekly_report_20261112/report.md` 汇总 scene_03 至 scene_14 共 12 组 train/heldout 结果，并引用 scene_10、scene_03、scene_08、scene_14 示例。

新的大型采集、模型权重和运行结果放在仓库外的 `robot-perception-data/`。Git 的 tracked/ignored 状态只说明版本管理，不代表保留或删除许可；已有数据、报告和图像按上述用途保留，凭据不进仓库。

```bash
# 在已安装 wheel 的环境、仓库外 cwd 执行；关闭继承的 ROS/model opt-ins
for name in ${!FP107_RUN_@}; do unset "$name"; done
export ROBOT_PERCEPTION_FIXTURE_DIR="$ROBOT_PERCEPTION_REPO/data/vision_calibration"
export ROBOT_PERCEPTION_TIANJI_URDF='/home/daisy/regrind-vision-deploy/REGRIND/docs/vision-deploy/Marvin+pro_V3.0_M6_696_SHW5G_TJgripper+urdf.zip'
QT_QPA_PLATFORM=offscreen python -m unittest discover -s "$ROBOT_PERCEPTION_REPO/tests" -v
```

设置 `ROBOT_PERCEPTION_FIXTURE_DIR` 可运行真实图像测试，设置 `ROBOT_PERCEPTION_TIANJI_URDF` 可运行 2 项厂商 URDF 测试；设置了但文件缺失或损坏时测试失败，不会悄悄 skip。上述默认命令不连接 ROS 或硬件；CPU/fake、显式 opt-in 的 localhost ROS、recorded GPU 与未来 public-interface 验收的分层见[物体识别测试计划](docs/object_recognition/testing.md)，API 约定见[物体识别与位姿 API](docs/object_recognition.md)。

## 部署与感知路线

[部署与感知路线](docs/vision_deployment_plan.md) 记录既有数据流和路线；当前 session API 的实际用法、recorded 证据与 live 缺口以[物体识别与位姿 API](docs/object_recognition.md)为准。算法选型见[物体识别与位姿估计：候选方案评估](docs/object_recognition/algorithm_options.md)，原始任务需求见[水壶识别计划](docs/object_recognition/kettleblack_plan.md)。

## 来源与授权

迁移来源与源文件 SHA 见 [provenance.json](provenance.json)。本仓库维护上述标定与 workstation 物体识别实现；REGRIND 中的旧脚本已删除。

本仓库尚无开源 license，不赋予 MIT 或其他开源授权，也不包含 vendor 源码。创建远端、公开发布和 license 选择均须另行批准。
