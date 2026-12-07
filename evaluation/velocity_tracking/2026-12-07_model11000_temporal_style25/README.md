# Temporal Pose AMP style2.5 / model_11000 评估（2026-12-07）

完成 **1485 个 fixed + 48 个 mixed = 1533 个首次完整回合**。本次 `model_11000` 的 vx 正向响应仍存在，但后退偏弱、转向误差较大、高度调节明显变弱；相对既有 [Pose AMP v1 model_20000](../2026-12-05_model20000_height/README.md)，固定网格跟踪误差和 Student 失败率均恶化。该结论是两份 checkpoint 的实测比较，不是对 temporal AMP 方法的因果判断。

## 完成率与跟踪误差

| 模式 | 回合 | 进入 Student | Student 到时限 | Teacher 失败 | Teacher 未交接超时 | Student 失败 |
| --- | --- | --- | --- | --- | --- | --- |
| fixed | 1485 | 1241 | 805 | 69 | 175 | 436 |
| mixed | 48 | 43 | 22 | 0 | 5 | 21 |

Fixed 全流程到时限比例 **54.2%**，进入 Student 后到时限比例 **64.9%**；mixed 分别为 **45.8%**、**51.2%**。

| 模式 / 窗口 | 有效回合 | vx RMSE (m/s) | vy 漂移 RMSE (m/s) | yaw RMSE (rad/s) | height RMSE (cm) |
| --- | --- | --- | --- | --- | --- |
| fixed / 全部 Student 步 | 1241 | 0.1965 | 0.1290 | 0.6680 | 4.201 |
| fixed / 联合稳定窗口 | 932 | 0.1914 | 0.1206 | 0.6409 | 4.476 |
| mixed / 全部 Student 步 | 43 | 0.1965 | 0.1146 | 0.6765 | 4.053 |
| mixed / 联合稳定窗口 | 28 | 0.2160 | 0.1103 | 0.5651 | 3.908 |

## 与旧 model_20000 的同网格比较

下表使用完整 fixed 网格的可用联合稳定窗口，两边均保留失败计数。旧结果直接读取既有归档，没有重新运行或改写。

| 模型 | 全流程到时限 | Student 失败 / 已接管 | 有效窗口 | vx RMSE | vy RMSE | yaw RMSE | height RMSE (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 旧 Pose v1 / 20000 | 1153/1485 (77.6%) | 95/1248 (7.6%) | 1185 | 0.1556 | 0.0913 | 0.5090 | 1.711 |
| Temporal style2.5 / 11000 | 805/1485 (54.2%) | 436/1241 (35.1%) | 932 | 0.1914 | 0.1206 | 0.6409 | 4.476 |

将样本限制为**两模型均有联合稳定窗口的 836 个相同 case/seed** 后，退化仍然存在：

| 模型 | 共同窗口数 | vx RMSE (m/s) | yaw RMSE (rad/s) | height RMSE (cm) |
| --- | --- | --- | --- | --- |
| old_model20000 | 836 | 0.1547 | 0.5081 | 1.647 |
| temporal_style25_model11000 | 836 | 0.1921 | 0.6420 | 4.392 |

![相同网格与共同有效窗口比较](figures/fixed_comparison.png)

## 训练分布内与 OOD

按新模型训练分布对两模型使用相同标签；表中误差均为联合稳定窗口。ID/OOD 的指令构成不同，不能用两组均值直接判断哪组更容易。

| 范围 / 模型 | 回合 | 接管 | 到时限 | Student 失败 | 有效窗口 | vx RMSE | yaw RMSE | height RMSE (cm) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ID / 旧 20000 | 525 | 443 | 407 | 36 | 415 | 0.1388 | 0.5185 | 1.601 |
| ID / 新 11000 | 525 | 437 | 270 | 167 | 317 | 0.1964 | 0.6986 | 4.637 |
| OOD / 旧 20000 | 960 | 805 | 746 | 59 | 770 | 0.1639 | 0.5038 | 1.767 |
| OOD / 新 11000 | 960 | 804 | 535 | 269 | 615 | 0.1887 | 0.6090 | 4.391 |

新模型分项结果：

| 目标类别 | 回合 | 到时限 / 已接管 | 有效窗口 | vx RMSE | yaw RMSE | height RMSE (cm) |
| --- | --- | --- | --- | --- | --- | --- |
| Stand / ID | 15 | 10/14 | 13 | 0.1196 | 0.3885 | 3.637 |
| Forward / ID | 90 | 52/79 | 62 | 0.1423 | 0.6365 | 4.723 |
| Backward / ID | 60 | 39/53 | 42 | 0.2303 | 0.3247 | 3.926 |
| Forward+Turn / ID | 360 | 169/291 | 200 | 0.2069 | 0.7848 | 4.803 |
| Turn-in-place / OOD | 120 | 68/96 | 79 | 0.1081 | 0.5156 | 4.443 |
| Backward+Turn / OOD | 480 | 280/396 | 300 | 0.2208 | 0.5571 | 4.023 |
| Forward+Turn 越界 / OOD | 360 | 187/312 | 236 | 0.1640 | 0.6950 | 4.803 |

退化并非只来自 OOD：训练分布内 437 个已接管回合中有 167 个失败；Forward+Turn / ID 的 yaw RMSE 为 0.7849 rad/s。

## 高度与具体响应

各高度档跨全部速度组合的可用稳定窗口汇总如下。目标覆盖 10 cm，而实测均值集中在约 0.733–0.751 m，说明高度响应幅度被明显压缩；各档可用 case 不完全相同。

| 目标高度 (m) | 实测均值 (m) | 高度 RMSE (cm) | 有效窗口 | 到时限 / 297 |
| --- | --- | --- | --- | --- |
| 0.68577 | 0.73269 | 5.909 | 190 | 171 |
| 0.71077 | 0.73699 | 4.352 | 189 | 164 |
| 0.73577 | 0.74712 | 3.135 | 194 | 165 |
| 0.76077 | 0.74531 | 4.031 | 167 | 137 |
| 0.78577 | 0.75085 | 4.473 | 192 | 168 |

中间高度 0.73577286 m 下的具体固定指令响应：

| 目标 (vx,vy,yaw) | 有效 / 3 | 到时限 / 3 | 实测 vx 均值 | 实测 yaw 均值 | yaw RMSE |
| --- | --- | --- | --- | --- | --- |
| (-0.6, 0, 0) | 3 | 3 | -0.3108 | -0.0331 | 0.4119 |
| (-0.2, 0, 0) | 2 | 2 | -0.0064 | 0.0010 | 0.2051 |
| (0.3, 0, 0) | 2 | 2 | 0.3018 | 0.0867 | 0.6199 |
| (0.6, 0, 0) | 2 | 2 | 0.5417 | 0.2718 | 0.6422 |
| (1.0, 0, 0) | 3 | 3 | 1.0316 | 0.0086 | 0.6436 |
| (1.2, 0, 0) | 3 | 3 | 1.1819 | 0.2947 | 0.6282 |
| (0, 0, -0.5) | 3 | 3 | 0.0076 | -0.0189 | 0.5482 |
| (0, 0, 0.5) | 3 | 3 | 0.0120 | 0.0426 | 0.5314 |
| (0.6, 0, -0.3) | 3 | 2 | 0.6651 | -0.1761 | 0.5478 |
| (0.6, 0, 0.3) | 1 | 1 | 0.7135 | 0.4558 | 0.8259 |

正向 vx 的均值可以接近目标，但零 yaw 指令下也可能出现明显转动；例如 vx=0.6 时实测 yaw 均值为 0.2718 rad/s。原地转向属于本模型 OOD，yaw=±0.5 时响应仍接近零。只有 1–3 个有效 seed 的具体档位应结合完整分组和时序图解读。

## 失败原因

Fixed 的 436 个 Student 失败回合中，终止标志包含 grasp_loss **267** 次、box_drop **123** 次、inherited_physical_failure **60** 次；同一回合可同时触发多个标志，因此不能相加当作独立回合数。Mixed 的 21 个失败为 grasp_loss 13 次、box_drop 8 次。这里的 grasp_loss 是环境终止定义下的抓握丢失，不能据此单独判断是动作风格、控制策略或奖励权重导致。

## 评估对象与口径

- Student：`legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v2_style25/model_11000.pt`，collection iteration / optimizer updates 均为 11000，optimizer steps 为 220000。
- 选择运行开始时目录中最新保存的 checkpoint。此次只评估这一个已训练模型，没有启动训练或更新参数。
- checkpoint 内真实配置为 **pose_style_weight=2.5、pose_gate_floor=1.0**；控制周期 0.02 s 下 AMP bonus 系数为 0.05。AMP 是 10 × 54D task-agnostic temporal，Actor 739D、Critic 127D。
- Teacher 是原始 `Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt`。Student 初始化记录确认来自该 Teacher，Critic/AMP 随机初始化、optimizer 全新。
- Student SHA-256：`8fb2d2415ff1384758b4f66598609334e9e80257eb13cba92eb2940032cbd636`。
- Teacher SHA-256：`09f1a9bdab3471f00a895ae164354ee04384cd13a407998e93af51dd2fde9b0f`。
- 评估运行代码提交：`864d65c23ca02e49a032ae29fe7ff88f2859660a`；详细软硬件、训练元数据和运行配置见 [runtime.json](runtime.json)。

完全沿用现有 `sweep_velocity_tracking.py`、`analyze_velocity_tracking.py`、`summarize_velocity_sweep.py`、`height_sweep_figures.py`，没有改动训练或评估生产代码。

Fixed 使用旧 height 评估的全部 495 个组合 × seeds 1/2/3，共 1485 个首次回合：

| 维度 | 目标值 |
| --- | --- |
| vx (m/s) | -0.6, -0.4, -0.2, -0.1, 0, 0.1, 0.3, 0.6, 0.8, 1.0, 1.2 |
| yaw (rad/s) | -0.7, -0.5, -0.3, -0.1, 0, 0.1, 0.3, 0.5, 0.7 |
| pelvis 离地高度 (m) | 0.6857728601, 0.7107728601, 0.7357728601, 0.7607728601, 0.7857728601 |

实际高度采用 manifest 中的完整精度；vy=0，仍测量横向漂移。每 seed 有 175 个训练分布内组合、320 个 OOD 组合。原地转向、后退转向，以及 vx<0.4 或 vx>1.0 的前进转向属于 OOD。固定网格等权平均不代表训练概率加权表现。

Mixed 为每 seed 16 个首次回合，共 48 个，使用 temporal 原生随机调度：Stand 30%、Forward 25%、Backward 20%、Forward+Turn 25%。高度独立采样，速度和高度分别每 4–6 s 重采样；速度变化率 [0.8,0.6,1.2]，高度变化率 0.05 m/s。合法过渡中的 applied command 不要求属于稳态训练分布。旧模型的 mixed 调度包含原地转向与后退转向，**新旧 mixed 不是相同指令序列的受控对比**。

所有回合使用相同的端到端 Teacher approach/pickup → handoff → Student 流程，60 s 回合时限，Viewer gate 0.3 s、Student 初始零速 0.5 s；训练本身的 Pickup RSI / gate 0.1 s / 初始零速 0 s 不用于这次既有部署评估。只统计首个完整回合，后续 reset 不替换失败样本。相较旧评估，实际环境参数仅新增 temporal 标志，见 [环境对照](validation/environment_comparison.json)。固定与 mixed worker 曾在同一 GPU 上重叠运行。

误差用本次 action 的 applied 指令与执行物理后、reset 前测量计算。速度为 pelvis heading-frame vx/vy 与 world-Z yaw rate；高度为 pelvis 离地高度。联合稳定窗口要求速度、高度目标不变，所有指令斜坡完成后再等待 2 s。每个可用 trial 等权，RMSE=sqrt(mean(trial RMSE²))；没有窗口的 trial 不填零。失败帧保留，到时限仅表示未终止，不等于正确跟踪。

## 图表与逐次结果

- [固定指令热图](fixed/figures/height_velocity_heatmaps.png)、[按高度的速度响应](fixed/figures/response_by_height.png)、[零速高度响应](fixed/figures/stand_height_response.png)。
- [新旧模型对比图](figures/fixed_comparison.png)、[可复算对比 CSV](comparison.csv)、[对比定义及来源 SHA](comparison.json)。
- [Fixed 495 组汇总](fixed/sweep_summary.csv)、[1485 个逐次结果](fixed/individual_trials.csv)、[ID/OOD 汇总](fixed/command_distribution_summary.csv)、[按高度汇总](fixed/height_summary.csv)。
- [Mixed 48 个逐次结果](mixed/individual_trials.csv)、[按 seed 汇总](mixed/mixed_by_seed.csv)、[Mixed 图表](mixed/figures)。
- [Fixed 时序样例](fixed/figures/traces)、[Mixed 时序样例](mixed/figures/traces)。沿用原框架预定样例，没有按成功与否挑选。

## 验证与限制

- 两次 GPU 评估均正常退出，1485 个 fixed 和 48 个 mixed 首次回合完整，无缺失回合。
- **32 项**相关单元测试通过，见 [测试记录](validation/focused_tests.txt)。本次未重跑全仓库测试；既有全仓库失败记录保留在旧评估中，不将其表述为本次全仓库通过。
- 独立 NumPy 审计重算 fixed **3,261,425 行**、mixed **90,971 行**：所有目标、applied command、测量均有限；vy=0、范围、变化率、首次高度初始化、末帧 reset、终止结果、联合窗口及全部均值/MAE/RMSE 均通过。
- 新增检查确认 fixed 的 ID/OOD 标签正确，mixed 的 **62,789 个 Student 目标帧**全部在新稳态训练分布中；不把合法 ramp 途经的 OOD 组合误判为错误。
- 对比脚本独立从逐次 CSV 汇总，两模型的结果均精确匹配既有 overview，且 1485 个 case/seed 的目标完全相同，见 [对比审计](validation/comparison_audit.txt)。
- 两种评估的 11 个来源文件和两个 checkpoint 哈希均复核一致；20 个原始压缩包内 **4623 个文件逐字节比对通过**，总大小 **318,373,244 bytes（约 303.6 MiB）**，见 [归档验证](validation/archive_validation.json)。
- 图表已检查；没有出现评估进程错误、数值非有限或原始数据校验失败。性能未改善是测量结果，不是测试失败。

每个固定组合仅 3 个 seed；失败或未交接会缩小可测样本。共同有效窗口比较也有存活筛选偏差，并不等于反事实的同轨迹实验。相同 seed/网格不保证相同物理轨迹，模型导致的不同 reset 也可能改变随机数消耗。不同训练迭代、指令分布、AMP 历史和 style 权重同时存在，因此不能将差异单独归因于 temporal AMP 或 style 权重。本轮量化 command tracking 与回合可靠性，没有量化步态自然度、足滑或视觉动作风格。

## 重现命令

从仓库根目录，在已安装 Isaac Gym 的原环境执行：

```bash
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
TEACHER=legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
STUDENT=legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v2_style25/model_11000.pt
EVAL_ROOT=experiments/temporal_style25_model11000_eval
ARCHIVE=evaluation/velocity_tracking/2026-12-07_model11000_temporal_style25

python legged_gym/legged_gym/scripts/sweep_velocity_tracking.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode fixed --command_subset all --seeds 1 2 3 \
  --episode_length_s 60 --settle_seconds 2 --output_dir "$EVAL_ROOT/fixed"
python legged_gym/legged_gym/scripts/sweep_velocity_tracking.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode mixed --mixed_envs 16 --seeds 1 2 3 \
  --episode_length_s 60 --settle_seconds 2 --output_dir "$EVAL_ROOT/mixed"

python "$ARCHIVE/verify_raw.py" "$EVAL_ROOT/fixed"
python "$ARCHIVE/verify_raw.py" "$EVAL_ROOT/mixed"
python "$ARCHIVE/archive_results.py" "$EVAL_ROOT"
python "$ARCHIVE/compare_results.py"
```

已有结果目录重跑时，在 sweep 命令加 `--resume`，仅当参数、权重及代码哈希相同才会跳过已完成 seed；新评估可改用新的 EVAL_ROOT。

Viewer 示例（GUI；去掉 GUI 可加 `--headless`）：

```bash
python legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode fixed --fixed_command 0.6 0 0.3 --fixed_height 0.7357728600502014 \
  --num_envs 1 --steps 3000
```

## 归档与复算

Git 保存汇总、图表、验证脚本、验证结果及 SHA-256；checkpoint 不提交。提交的汇总 CSV/SVG 仅规范换行与行尾空白，数值不变，压缩包内原始文件逐字节保留。原始 CSV、metadata、逐次 summary 按 seed/高度压缩，环境与完成信息置于 `seed_metadata.tar.gz`，沿用旧评估方式保留在本机同目录，清单见 [raw_archives.json](raw_archives.json)。GitHub 只有这些原始压缩包的清单和哈希，不能仅凭远端汇总重建逐帧轨迹；可本机解压，或按上述命令重新评估。未压缩原始数据亦保留在 `experiments/temporal_style25_model11000_eval/`。

在本机完整归档目录中：

```bash
sha256sum -c checksums.sha256
for mode in fixed mixed; do
  for archive in "$mode"/*.tar.gz; do tar -xzf "$archive" -C "$mode"; done
  python verify_raw.py "$mode"
done
python compare_results.py
```

复算可能更新运行路径等字段，先校验已有归档字节再复算。源代码逐文件哈希见 [source_files.json](source_files.json)。
