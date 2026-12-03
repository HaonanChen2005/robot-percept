# 剪刀 AprilTag 开合角标定

本文说明如何用两枚 AprilTag 为剪刀开合角提供离线参照，标定 FoundationPose（FP）joint candidate 的 zero 与 sign，并测量 FP 开合角误差。tag 只用于离线标定，不进入正式控制输入。背景与早期实验见[剪刀识别当前状态](scissors_status.md)。

## 当前结果：XY scaled 打印件（2026-12-03）

对象是按 [`scissors_bottom_xy_scaled_mm.stl`](../../data/scissors/model/scissors_bottom_xy_scaled_mm.stl) 与 [`scissors_top_xy_scaled_mm.stl`](../../data/scissors/model/scissors_top_xy_scaled_mm.stl) 打印的新剪刀。它是 canonical 1x 在 x、y 方向放大 1.4422 倍（z 不变），bottom 长 294.9 mm、top 长 270.0 mm；图像中约 234 px（canonical 1x 打印件约 150 px）。tag 与 12-02 相同：ID 0 贴 bottom，ID 1 贴 top，黑框 24.0 mm（整体 30 mm）。

**FP 必须用打印件自己的 mesh。** 用 canonical 1x mesh 时，FP 为了贴合放大的实物，把部件立起或翻转（离轴 72–174°），结果不可用。本次 FP 使用上面两个 STL，转换为米制、无纹理的 OBJ（[`scripts/jetson_scissors_stl_to_fp_mesh.py`](../../scripts/jetson_scissors_stl_to_fp_mesh.py)）。缩放不改变原点和轴向，所以 θ_fp 的定义（闭合为 0、绕 z 轴）不变。

**tag 参照**：13 个姿态（3 个闭合位、量角器 7.6°–75.8° 的 10 个张开位），每个姿态 3 帧，两枚 tag 每帧都检出，planar jitter ≤ 0.21°。

| 指标 | 结果 |
|---|---|
| 闭合零位（3 个闭合位平均） | 49.68°；3 个闭合位相差 1.07°（std 0.60°） |
| 固定偏差 tag − 量角器 | **−1.20°**（标准误 ±0.36°） |
| 去除固定偏差后的残差 | **RMS 1.07°**，最大 1.85° |
| 自由线性拟合 | 斜率 1.013，残差 RMS 1.03° |

tag 自身重复性很高（单个采集内 jitter ≤ 0.2°），残差主要来自量角器读数：open20_a 与 open21.45_a 的量角器读数差 +1.35°，tag 差 −0.79°；open58.2_a 与 open60_a 量角器差 1.8°，tag 差 2.9°。大张角没有变差（75.8° 偏差 +0.3°）。

**FP 映射**：13 个姿态 × 3 组 pair × 2 个部件，共 78 次 registration，全部成功；所有姿态的投影轮廓都贴合实物。

| | pair_000 | pair_001 | pair_002 |
|---|---|---|---|
| sign | +1 | +1 | +1 |
| θ0 | −2.95° | −2.96° | −2.85° |
| FP − tag，RMS | 0.66° | 0.56° | 0.73° |
| FP − tag，最大绝对值 | 1.25° | 1.26° | 1.82° |
| free slope（FP 对 tag） | 0.990 | 0.993 | 0.984 |
| `fp_hinge_residual_deg` | 2.1–18.6°，中位 8.2° | 2.0–13.0°，中位 6.5° | 3.0–19.4°，中位 6.7° |

**映射：物理开合角 = θ_fp + 2.92°**（sign = +1，θ0 取三次平均 −2.92° = −0.051 rad）。

- 误差约为 canonical 1x 打印件的一半（RMS 1.33–1.37° → 0.56–0.73°），原因可能是图像中物体更大，并且 mesh 与实物完全一致。
- 同一姿态 3 组 pair 的 FP 角相差中位 0.67°，最大 1.86°（open21.45_a，mask 最弱的姿态）。
- FP 直接对量角器的 RMS 为 1.5–1.7°，高于 FP − tag，因为量角器读数本身有约 1° 误差。
- θ0 与 canonical 1x 的 −1.28° 不同，两个映射不能互换。

**决定（用户，2026-12-03）：XY scaled 打印件 `joint_pos = θ_fp + 2.92°`（+0.051 rad）**，即实物闭合对应 sim 的 0。理由与 canonical 1x 的决定相同（见下文）。

- sim/URDF 仍是 canonical 1x mesh，物体尺寸和铰链位置与本打印件不一致。

![FP mesh 投影（打印件 STL）：bottom 红色、top 绿色（每个姿态 pair_000）](assets/scissors_tag_calibration/fp_projection_newprint.png)

![SAM2 part mask（打印件）：bottom 红色、top 绿色（每个姿态 pair_000）](assets/scissors_tag_calibration/sam2_part_masks_newprint.png)

part mask 用 [`scripts/scissors_auto_prompts.py`](../../scripts/scissors_auto_prompts.py) 自动生成 prompt（暗像素 + 两个手柄环 + 刃分支，按 tag 位置分配部件；张角 < 14° 时两片刃共用刃上的点）。open20_a 与 open21.45_a 的两片刃在铰链附近呈窄 V 形，SAM2 分不干净：open20_a 用每片刃 5 个点后改善；open21.45_a 三组 pair 都不理想，静止场景下三组 pair 共用 pair_002 的 mask（`mask_info.json` 中 `mask_from` 记录来源）。

## canonical 1x 结果（2026-12-02）

在 7 个姿态（3 个闭合位、量角器 10°/20°/30°/45°）、每个姿态 3 组同帧 RGB-D 上，bottom 与 top 各做一次 FP registration，共 42 次，全部成功。用 pair_000、pair_001、pair_002 分别标定一次：

| | pair_000 | pair_001 | pair_002 |
|---|---|---|---|
| sign | +1 | +1 | +1 |
| θ0 | −1.35° | −1.37° | −1.12° |
| FP − tag，RMS | 1.36° | 1.37° | 1.33° |
| FP − tag，最大绝对值 | 2.62° | 2.32° | 2.39° |
| free slope（FP 对 tag） | 0.974 | 0.989 | 0.986 |

**映射：物理开合角 = θ_fp + 1.28°**（sign = +1，θ0 取三次平均 −1.28°），闭合为 0，张开为正。

与 simulator 的关系：FP 使用的 part mesh 就是 URDF visual mesh（bottom `dcf0d090…`、top `7e1b1ce2…` 的 SHA 都与 `regrind-workspace/data/scissors/recognition/manifest.json` 一致，只做了 mm→m 缩放，未平移、未旋转），`scissors_joint` 的 axis 为 bottom 坐标中的 `[0,0,-1]`。因此 θ_fp 按构造就等于 URDF 关节值 q（q = 0 为 mesh 闭合姿态）。实物闭合时 FP 读到 q ≈ −1.3°。

**决定（用户，2026-12-02）：`joint_pos = θ_fp + 1.28°`（+0.0223 rad）**，即实物闭合对应 sim 的 0。不取 `joint_pos = θ_fp` 的原因是那样实物闭合会读成 −0.022 rad，而 demo 中 joint 范围为 0.084–0.772 rad，从不为负。

- free slope 接近 1，说明 FP 开合角没有比例误差，只需要零位偏移。
- 误差主要是**每个摆放姿态的固定偏差**：同一姿态 3 组 pair 的 FP 角相差 0.3–1.2°，而 closed_a 在三组中都偏 +2.3 到 +2.6°，open10_a 都偏 −1.2 到 −1.8°。
- tag 参照本身与量角器相差约 1.0° RMS（见下文），所以 1.35° 中有一部分来自参照。
- θ0 = −1.3° 与 tag 闭合位的散布（±0.6°）同一量级。它可能来自 mesh 闭合姿态与实物闭合姿态的差别，也可能是 FP 在闭合位的偏差，目前的数据不能区分。
- **FP 的离轴旋转很大**：`fp_hinge_residual_deg`，即 R_rel 中不绕铰链轴的部分，为 4–23°，并且同一姿态的 pair 之间变化大。剪刀部件薄而平，FP 对单个部件的离面倾斜约束弱。开合角经 atan2 投影到铰链轴，几乎不受影响；如果下游需要部件的完整 6D 姿态，需要 hinge-constrained refinement。

![FP mesh 投影：bottom 红色、top 绿色（每个姿态 pair_000）](assets/scissors_tag_calibration/fp_projection.png)

同一批数据的 tag 参照（3 帧平均，planar 方法）：闭合零位为 −39.7°，与 2026-12-01 桌面一轮的 −40.0° 一致；3 个闭合位彼此相差 ±0.6°。张开位 tag − 量角器为 −0.49°、−0.85°、+0.21°、−1.73°，RMS 约 1.0°，斜率约 0.97。

## 标定机制

标定比较同一帧上的两种开合角，再求一个映射：

1. **tag 角（参照）**：两枚 tag 分别贴在 bottom 和 top 的颈部。把两枚 tag 的角点反投影到桌面平面，取两者面内朝向之差（方法见下一节），再减去闭合位的平均值。因此 tag 角在闭合时为 0，表示物理开合角。它只需要彩色图。
2. **FP 候选角**：FP 分别给出 bottom 和 top 在 `base_link` 中的旋转 R_bottom、R_top。令 R_rel = R_bottomᵀ R_top，候选角 θ_fp = atan2(R_rel[0,1], R_rel[0,0])，即 R_rel 绕 part 坐标 z 轴的转角。FP 需要 RGB、深度、mask 和 mesh，所以必须使用同帧 RGB-D。
3. **映射拟合**：假设 tag 角 = s · wrap(θ_fp − θ0)。sign s 取 θ_fp 与 tag 角协方差的符号；θ0 取各采集 wrap(θ_fp − s · tag) 的平均。残差 FP − tag 即 FP 开合角误差。另外做一次自由斜率拟合作为诊断，接近 ±1 才说明候选角是纯铰链转角。

两个角都来自同一组像素，所以摆放误差、量角器读数误差都不进入映射；量角器只用来检验 tag 参照本身。原则上一个闭合位就能求 θ0，一个张开位就能确认 sign；多个角度和多组 pair 用来估计误差、检查斜率和重复性。

## 为什么 tag 角必须使用桌面法向

24 mm 黑框的 tag 在头部 D435 视角（约 0.6–0.75 m，848×480）下边长只有约 20 px。这个尺度下单个 tag 的 6D 姿态，尤其是离面方向，很不稳定：IPPE 的两个解误差几乎相同，常会选到翻转解。合成渲染中，自由 6D 方法在 0.6 m 处的开合角误差已达 20°，0.75 m 处达 30°。

因此标定默认传入 `--extrinsics`，取已签收外参中 `base_link` 的 +z（假设桌面水平）作为桌面法向，在相机坐标系中使用：

1. 选出 tag z 轴更接近桌面法向的 IPPE 解，消除翻转；
2. 把两枚 tag 的角点反投影到桌面平面，取面内夹角作为开合角（`planar_in_table_plane`，主结果）。平面高度只影响尺度，不影响角度。

合成测试中，0.7 m、tag 边长约 23 px、法向故意偏 2° 的条件下，各开合角误差都在 1° 以内。自由 6D 的铰链轴拟合仍作为诊断项输出（`theta_6dof_deg`、`off_axis_deg`），不作为结论。

角点细化默认使用 `contour`：在渲染的小 tag 上，`subpix` 会给面内角度带来 1.5–2.3° 的偏差。

前提：剪刀平放在水平桌面上，两枚 tag 面朝上。

## 工具

| 文件 | 运行位置 | 作用 |
|---|---|---|
| `robot-scissors-tags`（`src/robot_perception/calibration/scissors_tags.py`） | Mac / workstation | `detect` 检查 tag 贴装与成像；`calibrate` 计算 tag 角、对照量角器，并在 manifest 含 FP 位姿时拟合映射 |
| [`scripts/jetson_scissors_rgbd_capture.py`](../../scripts/jetson_scissors_rgbd_capture.py) | Jetson | 同帧 RGB + 原生深度采集；每组 pair 的格式与 `capture_pair.py` 相同，并生成 `robot-scissors-tags` 能读的 `snapshot.json` |
| [`scripts/scissors_sam2_part_masks.py`](../../scripts/scissors_sam2_part_masks.py) | lab（SAM2 环境） | 为 bottom 与 top 生成 part mask |
| [`scripts/scissors_sam2_prompts_rgbd_20261202.json`](../../scripts/scissors_sam2_prompts_rgbd_20261202.json) | — | 2026-12-02 数据使用的 prompt 点 |
| [`scripts/scissors_mask_finalize.py`](../../scripts/scissors_mask_finalize.py) | Mac | 合并 SAM2 结果、去除小于 40 px 的孤立斑点、输出最终 mask 与检查图 |
| [`scripts/jetson_scissors_replay_local_mask.py`](../../scripts/jetson_scissors_replay_local_mask.py) | Jetson 容器内 | 回放一组 pair 做一次 FP registration；是同帧实验 `replay_frame0.py` 的副本，只把 mask 来源改为本地文件 |
| [`scripts/jetson_scissors_fp_run_one.sh`](../../scripts/jetson_scissors_fp_run_one.sh) | Jetson | 在 FP 容器中、隔离的 domain 175 上运行上面的回放 |
| [`scripts/scissors_fp_projection.py`](../../scripts/scissors_fp_projection.py) | Mac / Jetson | 把 FP 位姿的 mesh 轮廓投影回 RGB 图做目视检查 |
| [`scripts/scissors_auto_prompts.py`](../../scripts/scissors_auto_prompts.py) | lab | 由 tag 检出结果与暗像素自动生成 SAM2 prompt，并输出检查图（2026-12-03 起使用） |
| [`scripts/jetson_scissors_stl_to_fp_mesh.py`](../../scripts/jetson_scissors_stl_to_fp_mesh.py) | Jetson | 把打印件 STL（mm）转换为 FP 用的 OBJ（m），并写出指向它的 `*-replay.json` |

`calibrate` 的输出目录只能新建、不会覆盖，包含 `calibration.json`、`per_capture.csv` 和每个采集的 `*_overlay.png`。

## 现场流程

**0. 贴装与测量**

tag36h11 ID 0 贴 bottom（长手柄），ID 1 贴 top（圆手柄），各自贴实在颈部的平面上。用卡尺量黑色外框的边长，填入 `--tag-size`。现有两枚 DFOPTIX `Tag36h11-30-0/1` 实测黑框边长为 24.0 mm（型号中的 30 是含白边的整体尺寸），即 `--tag-size 0=0.0240 --tag-size 1=0.0240`。从闭合到最大张角，每个角度下两枚 tag 的四个角都必须可见；会被遮挡的一侧要保留一条连续白边，不能让黑色剪刀直接碰到黑框。ID 0 目前约倾斜 12–18°，实测对角度影响小于 0.5°。

**1. 在 Jetson 上采集同帧 RGB-D**

lab workstation 收不到 D435 原始图像（大消息在 DDS 上丢失），因此在 Jetson 本机采集。相机保持 FP 参考配置：彩色 `848,480,60`、深度 `640,480,60`；脚本会核对实时 CameraInfo 与 FP 参考标定，不一致就退出。

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
python3 jetson_scissors_rgbd_capture.py ~/scissors_tag_captures/rgbd_<日期>/closed_a --state closed
python3 jetson_scissors_rgbd_capture.py ~/scissors_tag_captures/rgbd_<日期>/open20_a --state open --protractor-deg 20
```

- 每个姿态默认保存 3 组 pair，RGB 与深度时间戳相差不超过 1 ms。
- 至少包含 2–3 个闭合位（换位置或朝向）和若干张开角。2026-12-02 使用 closed_a/b/c 与 10°/20°/30°/45°。
- 量角器在剪刀摆好后原位读数（先量后放会带来 1–4° 偏差）。每次用同一对边（例如 bottom 外缘与 top 内缘）。
- 2026-12-03 起 Jetson 上的 D435 节点不再使用 `dds_robot_onboard.xml` profile；采集端也不要设置 `FASTRTPS_DEFAULT_PROFILES_FILE`，否则收不到图像（0 帧）。先用 `ros2 topic list --no-daemon` 确认能看到 `/cameras/d435/*`。
- lab 经 `eno1` 上的 6.6.7.10 访问 Jetson；该地址已写入 NetworkManager 的 `tianji-internet` profile（2026-12-03，lab 重启后曾丢失）。

**2. tag 检查**

把各姿态的 `color_*.png` 与 `snapshot.json` 拷到 Mac（不需要 `pair_*/`），先只做 tag 与量角器对照：

```bash
robot-scissors-tags calibrate --manifest results/scissors_tags/rgbd_<日期>/manifest.json \
  --tag-size 0=0.0240 --tag-size 1=0.0240 \
  --extrinsics config/cameras/d435/extrinsics_base_link_20261110.json \
  --output results/scissors_tags/calib_rgbd_<日期>
```

通过标准：两枚 tag 在每帧都被检出，`planar ... jitter` ≤ 0.5°，闭合位彼此相差在 1° 左右，tag − 量角器在 1–2° 量级。边长小于 30 px 的警告在当前距离下是已知的，不影响结论。

**3. 在 lab 上生成 part mask**

把每组 pair 的 `rgb.png` 与 `pair.json` 拷到 lab，按姿态写 prompt（全图像素坐标）：每个部件在手柄、颈部和刃上取正点，在另一个部件上取负点，两枚 tag 中心总是负点。

```bash
source ~/Workspace/robot-perception-local/env.sh      # 用 bash
cd $SAM2_SOURCE && PYTHONPATH=$SAM2_SOURCE $SAM2_PYTHON scissors_sam2_part_masks.py PAIRS PROMPTS.json OUT_RUN
python scripts/scissors_mask_finalize.py PAIRS PROMPTS.json FINAL OUT_RUN [POSE=OTHER_RUN ...]   # Mac
```

- SAM2.1 hiera_l 的设置与正式 worker 相同（无后处理），但在**剪刀周围的裁剪图**上运行，并加每个部件的框，取 3 个候选中与 prompt 点最一致的一个。剪刀在全图中只有约 150 px，全图点提示无法分开两个部件；裁剪后 SAM2 把它放大到 1024 px，细节约多 5 倍。
- 闭合位与 10° 时两片刀刃几乎重合，两个部件的 mask 都包含刃区。这是有意的：两片刃确实都在那里，只是一片挡住另一片。
- 用 `review_sheet.png` 逐个检查；不对就改 prompt 再跑该姿态。2026-12-02 共迭代 6 轮，最弱的是 open45_a（bottom 稍微漏到 top 颈部，top 有小孔）。

![SAM2 part mask：bottom 红色、top 绿色（每个姿态 pair_000）](assets/scissors_tag_calibration/sam2_part_masks.png)

**4. 在 Jetson 上回放 FP**

FP coordinator 运行在 Docker 容器 `fp_scene03_trt107_isaac_ros32` 中，容器只挂载 `~/foundationpose/` 下的目录，因此先把 pair 与 mask 拷到 `~/foundationpose/results/<运行目录>/data/`，并按 `jetson_scissors_fp_run_one.sh` 开头的说明准备运行目录。每次回放约 26 s，使用 domain 175、只用本机，不影响 domain 0 上的正式服务。

```bash
for pose in closed_a closed_b closed_c open10_a open20_a open30_a open45_a; do
  for pair in pair_000 pair_001 pair_002; do
    for part in bottom top; do ./jetson_scissors_fp_run_one.sh $part $pose $pair; done
  done
done
```

运行目录中的 `bottom-replay.json`/`top-replay.json` 决定 FP 使用的 mesh（`assets.mesh.path` 与 `sha256`）。**mesh 必须与实物一致**：canonical 1x 打印件用原配置；XY scaled 打印件先用 `jetson_scissors_stl_to_fp_mesh.py` 生成 `mesh_stl/` 与新的 replay 配置。正式服务不受影响。先跑一组 pair 并看投影图，再跑全部。

每次输出 `runs/<pose>/<pair>/<part>/result.json`，其中 `quaternion_xyzw` 为 `base_link` 中 `original_mesh_origin` 的旋转。拷回 Mac 后用 `scissors_fp_projection.py` 生成投影图，确认每个部件的轮廓都贴合图像。

**5. 写 manifest，运行标定**

每个姿态选同一个 pair 下标的 FP 结果写入 manifest，每个 pair 下标标定一次：

```json
{
  "captures": [
    {"id": "closed_a", "capture": "closed_a", "protractor_deg": 0,
     "fp": {"bottom_quaternion_xyzw": [0.8295, -0.5574, -0.0136, 0.0318],
            "top_quaternion_xyzw": [0.8326, -0.5525, -0.0295, -0.0245]}},
    {"id": "open30_a", "capture": "open30_a", "protractor_deg": 30.0, "fp": {"...": "..."}}
  ]
}
```

- `capture` 的相对路径以 manifest 所在目录为基准。
- `protractor_deg = 0` 的采集定义零位，必须至少有一个。
- `fp` 可以省略，省略时只做 tag 与量角器的对照。

命令与第 2 步相同，只换 manifest 和输出目录。

## 读结果

- `tag-pr`：tag 角减去量角器读数，用来检验 tag 参照本身是否可信。偏差应在量角器读数误差的量级（约 1–2°）。如果偏差随角度系统增大，先检查 tag 是否贴实、`--tag-size` 是否填对。
- `fp-tag`：FP 换算出的开合角减去 tag 角，即 FP joint 误差。汇总看 `residual_rms_deg` 和 `residual_max_abs_deg`。
- `sign` 与 `theta0_deg`：FP candidate 到物理开合角的映射，物理开合角在闭合时为 0。
- `diagnostic_free_slope_fp_vs_tag`：应接近 ±1。明显偏离说明 FP 两个 part 的相对旋转不是纯铰链转动。
- `fp_hinge_residual_deg`：R_rel 中不绕铰链轴的旋转。它反映两个部件独立 6D 姿态的一致性，不直接进入开合角。

## 数据位置（未纳入版本库）

| 内容 | 位置 |
|---|---|
| RGB-D 原始采集 | Jetson `~/scissors_tag_captures/rgbd_20261202/` |
| 最终 mask | Jetson `~/scissors_tag_captures/rgbd_20261202_masks/`；Mac `results/scissors_tags/rgbd_20261202_masks/` |
| FP 运行目录 | Jetson `~/foundationpose/results/scissors-tag-fp-20261202/`；结果副本 Mac `results/scissors_tags/fp_runs_20261202/` |
| 标定输出 | Mac `results/scissors_tags/calib_rgbd_20261202/`（只有 tag），`calib_fp_20261202_pair_00{0,1,2}/`（含 FP） |
| 打印件 RGB-D 原始采集 | Jetson `~/scissors_tag_captures/rgbd_newprint_20261203/`（`_test` 为空场景测试，不用）；彩色图与 manifest 副本 Mac `results/scissors_tags/rgbd_newprint_20261203/` |
| 打印件最终 mask | lab `~/Workspace/scissors_newprint/final/`；Mac `results/scissors_tags/rgbd_newprint_20261203_masks/` |
| 打印件 FP 运行目录 | Jetson `~/foundationpose/results/scissors-tag-fp-newprint-stl-20261203/`；结果副本 Mac `results/scissors_tags/fp_runs_newprint_stl_20261203/`。同级的 `scissors-tag-fp-newprint-20261203`（1x mesh）与 `…-xy1442-…`（未跑完）不可用 |
| 打印件标定输出 | Mac `results/scissors_tags/calib_newprint_20261203/`（只有 tag），`calib_fp_newprint_20261203_pair_00{0,1,2}/`（含 FP） |

## 局限

- 桌面法向假设桌面水平，并且 tag 平面与剪刀平面平行。合成测试中法向偏 2–3° 对角度影响可以忽略。
- canonical 1x 打印件的 tag 与量角器对照只有 4 个张开角，最大 45°（2026-12-01 一轮中 85° 偏差 −3.7°）。XY scaled 打印件覆盖到 75.8°。
- 打印件 FP 用的 STL mesh 没有纹理；registration 与投影都正常，但没有和带纹理 mesh 做对照。
- mask 来自裁剪图上的 SAM2，质量高于正式全图 worker；正式链路的 FP 误差可能比这里大。
- 所有姿态都是剪刀平放、tag 朝上、约 0.7 m 处，没有覆盖手持、遮挡或其他视角。
- FP 结果全部是单帧 registration，没有使用 tracking。
