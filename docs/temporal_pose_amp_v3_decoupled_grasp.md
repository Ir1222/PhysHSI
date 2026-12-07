# temporal_pose_amp_v3_decoupled_grasp

基于 `pose_amp_vel@d6dd149`。训练入口使用 `--temporal_pose_amp_v3_decoupled_grasp`，viewer 与 sweep 根据 checkpoint contract 自动选择环境。Student 从原始 model_17000 的 Actor/std 起步，新增的高度输入列置零。Critic、540D discriminator 与 optimizer 全新初始化。新实验有独立的 version 4 contract，保存和恢复沿用现有 strict resume。

## 指令与奖励

每个环境独立抽取目标。Hold、静止调高、前进、慢前进、后退、前进左转、前进右转的抽样概率依次为 15%、15%、15%、10%、20%、12.5%、12.5%。稳态速度范围按实验定义，所有模式的 vy 为零。Hold 沿用当前目标高度，调高在原始 0.685773–0.785773 m 范围内均匀抽样，运动高度固定为 0.75 m。首次交接的 applied height 取实际 pelvis 高度。

速度与高度均达到目标后，调度器累计 4–6 s 的稳态时间。减速过程中保持高度；需要改变高度时，必须有一个已执行的零速指令；恢复到目标高度后才开始加速。速度变化率上限为 (0.8, 0.6, 1.2)，高度变化率为 0.05 m/s。调度器按当前指令与新目标计算减速、调高和加速所需的步数。超时上限取 8 s 与上述总时长加 3 个控制步的较大值，以涵盖交接时实测骨盆高度超出目标采样范围的情况。超时诊断包含环境、模式、已用时间、上限以及当前和目标指令。这里的到达条件依据 rate-limited command；机器人实际响应单独计入 tracking error。

姿态奖励沿用 10×54D task-agnostic AMP，style weight 为 2.5，gate floor 为 1。Student 的线速度、yaw、高度、双手接触、软抓握奖励系数依次为 3、4、1.5、1、1。高度奖励只在 Hold、静止调高或恢复高度且执行零速时启用。所有 task reward 沿用原有 dt 缩放、tracking sigma 和正则项。

`T_box_palms` 把模板左右橡胶手碰撞网格的接触点质心标定到掌部局部坐标。每一步利用实际掌姿态、自由箱体位姿和该环境的完整箱体尺寸恢复接触代理点。模板左、右手分别对应箱体 −Y、+Y 面。切向中心随半尺寸缩放，允许各切向半尺寸 30% 的滑动，抓握区止于面边缘。法向宽容带为 12 mm。超出区域后，用双手距离平方和及 35 mm 衰减尺度计算有界指数奖励。穿过中心平面的手使双手奖励为零；接近中心平面时连续衰减。

在旧自由箱体 rollout 中，662 个已交接、双手瞬时接触且没有 reset 的帧，平均软抓握奖励为 0.998，双手区域误差的 P95 均为零。左右掌对调后，最高奖励为零。此校准来自一次成功站立抓握，覆盖的箱体姿态有限。按模板指定的侧面计分，训练与评估都记录两手的错误侧面比例。[抓握校准结果](../evaluation/temporal_pose_amp_v3_decoupled_grasp/grasp_calibration.json)

### 局部 Z 轴半转的表面对称性

从 `22baba4` 复验时，仅将记录中的箱体四元数右乘局部 Z 轴 180° 旋转，相同的 662 帧物理抓握全部被旧逻辑判为双手错侧。修复后，每个环境仅在 Teacher 打开 handoff 时，将箱体 +Y 面法向投影到骨盆坐标系，与 `T_pelvis_box` 给出的模板方向比较。选中半转时，评分用的局部 X、Y 坐标同时反号，Z 保留。这个选择只在该环境 reset 后重新确定。锁定后，原始和半转数据的平均奖励均为 0.997970，左右手错侧率均为零，逐帧奖励最大差为 9.54×10⁻⁷。[配对审计](../evaluation/temporal_pose_amp_v3_decoupled_grasp/grasp_symmetry.json)

冻结的 `model_17000.pt` 在 64 个 PickUp RSI 环境、seed 1 的首回合中完成了 31 次双手接触交接。按实际 reset 半转标志分组，未半转组完成 19 次交接，其中 18 次需要对齐模板；已半转组完成 12 次交接，均可直接使用模板。两组合计，旧逻辑判定左手错侧 19 次、右手 18 次，修复后分别为 1 次和 2 次。这是 handoff 瞬间的检测。[Teacher 实测](../evaluation/temporal_pose_amp_v3_decoupled_grasp/teacher_grasp_faces.json)

复验命令如下，使用下文定义的 `teacher` 路径。

```bash
python tools/carry_reference/audit_decoupled_grasp.py --grasp-symmetry
python tools/carry_reference/check_teacher_grasp_faces.py --teacher_checkpoint "$teacher" --num_envs 64 --seed 1 --headless
PYTHONPATH=tests python -m unittest test_decoupled_grasp.GraspTests
```

## Expert 概率与窗口

下表为抽中各 clip 的全局概率。先按 CarryWith/HOLD 分配 70%/30%，组内按 YAML 权重归一化。沿用原仓库对三个 legacy CarryWith 的 5:2:5 比例。分类依据整段主要行为；同一转弯或启停 clip 内也有直行和低速窗口。

| 来源 | clip | 类别 | 概率 |
|---|---|---|---:|
| CarryWith | carrywith1 | 前进 | 5% |
| CarryWith | carrywith2 | 后退 | 2% |
| CarryWith | carrywith3 | 左转 | 5% |
| Round 1 | r1_loco_B12_grasp | 右转 | 10% |
| Round 1 | r1_loco_B1_grasp | 前进 / 起步 | 3.75% |
| Round 1 | r1_loco_B2_grasp | 前进 / 停步 | 3.75% |
| Round 1 | r1_loco_B3_grasp | 前进 | 7.5% |
| Round 1 | r1_loco_B9_grasp_repaired | 左转 | 5% |
| Round 1 | r1_omni_backward_1_reviewed | 后退 | 20% |
| Round 1 | r1_omni_slow_walk_1_reviewed | 慢走 | 8% |
| HOLD | hold_carrywith1 | Legacy HOLD | 3.75% |
| HOLD | hold_carrywith2 | Legacy HOLD | 3.75% |
| HOLD | hold_pickup2 | Legacy HOLD | 3.75% |
| HOLD | hold_pickup3 | Legacy HOLD | 3.75% |
| Round 1 | r1_height_cycle | 调高 | 5% |
| Round 1 | r1_hold_low | 低位保持 | 5% |
| Round 1 | r1_hold_mid | 中位保持 | 5% |

按采样概率在每条 clip 的合法连续起点上分层取样，共 100,000 个 10 帧窗口。每帧间隔 0.02 s，每窗跨度 0.18 s。速度采用相邻采样点的位移投影至中间 heading，再取窗口均值；yaw 采用展开后的角度差。carrywith1、2、3 的窗口 vx 中位数分别为 +0.837、−0.426、+0.754 m/s。carrywith2 有 98.55% 窗口后退。carrywith3 整段净左转 157.1°。

| 加权窗口分布 | P05 | P50 | P95 |
|---|---:|---:|---:|
| heading vx (m/s) | −0.480 | 0.0003 | 0.974 |
| heading vy (m/s) | −0.173 | 0.000 | 0.174 |
| yaw rate (rad/s) | −0.754 | 0.000 | 0.788 |
| 参考 pelvis 世界高度 (m) | 0.686 | 0.764 | 0.791 |
| AMP 原始 base height 特征 (m) | 0.633 | 0.720 | 0.739 |

类别质量、逐 clip 的均值与分位数、内容哈希见[窗口审计](../evaluation/temporal_pose_amp_v3_decoupled_grasp/expert_windows.json)。新配置保留 17 条原 reference。[实验 YAML](../legged_gym/resources/config/temporal_pose_amp_v3_decoupled_grasp.yaml)

## 运行与评估

在仓库根目录和 `physhsi_carrybox` 环境中执行。以下训练命令只运行两个 rollout，用于复查接线。

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
exp=temporal_pose_amp_v3_decoupled_grasp
teacher=legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
out=experiments/$exp/recheck

python tools/carry_reference/audit_decoupled_grasp.py
python tests/smoke_temporal_pose_amp.py --temporal_pose_amp_v3_decoupled_grasp \
  --teacher_checkpoint "$teacher" --num_envs 64 --steps_per_env 100 \
  --max_iterations 2 --headless --detailed_handoff_events --log_dir "$out"

student="$out/model_2.pt"
scripts=legged_gym/legged_gym/scripts
python "$scripts/play_vel_track_pose_amp.py" --teacher_checkpoint "$teacher" \
  --student_checkpoint "$student" --mode mixed --num_envs 1 --steps 500

for mode in fixed mixed sequence; do
  python "$scripts/sweep_velocity_tracking.py" --teacher_checkpoint "$teacher" \
    --student_checkpoint "$student" --mode "$mode" --seeds 1 --output_dir "$out/$mode"
done
```

正式训练入口 `train_vel_track_pose_amp.py` 和原生 `train.py --task carrybox_vel_track_pose_amp` 均支持同名 flag。恢复自身 checkpoint 时用 `--resume --resume_path PATH`。图形 viewer 保留原完整 Approach；fixed 模式可指定 `--fixed_command VX 0 YAW --fixed_height H`。

新版 fixed 主评估每 seed 有 **40** 个组合，含 6 个静止高度、34 个标称高度的合法运动组合。自定义 `--grid_json` 按提供的值筛选；运动 ID 格点需包含高度 0.75。显式 `--command_subset all` 使用原 495 个组合，`--command_subset ood` 可单跑兼容网格的分布外部分。汇总中的 `primary_id` 按静止高度与标称高度运动分别统计，只纳入 ID 试次。mixed 使用训练分布；sequence 使用相同 limiter 和 dwell，依次要求前进、停车降高、回到标称高度、再次前进。

训练的 `training_metrics.jsonl.executed_command_modes` 和评估的 `seed_*/executed_command_modes.json` 按已执行模式汇总。包括线速度、高度、yaw RMSE、零 yaw RMSE、正负 yaw 的指令及响应、接触比例、两手误差及错侧率、多原因终止计数。AMP score 和 raw reward 只统计有效窗口，AMP bonus 以所有 Student 步为分母，包含 warmup 的零奖励。CSV 中 command_mode 与 target_mode 使用 `decoupled_command.MODE_NAMES` 的下标。sequence 另存第一次完整回合的序列完成数和逐步阶段。

本次使用短程 checkpoint 验证执行时序、网络与优化器、原生 strict resume、图形 viewer 及评估入口。单 seed 的 40 个 fixed ID 试次中，35 个进入 Student，均在稳态统计窗口前结束；12 个 mixed 试次中有 1 个到达时限。连续切换验证使用单独的三轮 smoke checkpoint，24 个试次中有 1 个在同一回合到达最后一段标称高度前进。跟踪质量和自由箱体抓握稳定性的改善仍需正式训练后的多 seed 对照。[验证记录](../evaluation/temporal_pose_amp_v3_decoupled_grasp/validation.json)
