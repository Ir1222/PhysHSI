# temporal_pose_amp_v2

基线：`pose_amp_vel` / `cbaa39c4b4150f1a43541dceaf1ed9b9f57d7c37`。
新增 `--temporal_pose_amp` opt-in；不传此参数时保留原单帧 conditional AMP。
本次只执行短 smoke tests，没有启动正式长时间训练。

## 实现与关键 diff

| 项目 | 原 height 实验 | temporal_pose_amp_v2 |
| --- | --- | --- |
| Actor / Critic / Actor history | 739 / 127 / 6×123 + height | 不变 |
| 每帧姿态 | 原 60D 去掉 indices 48:54，54D | 不变 |
| Discriminator | 54D + Stand/Moving condition，55D | 10×54D，540D，无 condition |
| Policy history | 取原 600D history 的最后一帧 | 原 600D history 逐帧投影，最旧到最新 |
| Expert sampling | 按 executed command 对齐 HOLD/Moving | 与 command/state 无关，carryWith 70%、hold 30% |
| Expert 时间间隔 | 单帧 | `60 * control_dt` reference frames；无 temporal augmentation |
| AMP eligibility | 每个 Student step | 累积 10 个有效 Student post-step 后启用 |
| Velocity targets | 旧 mixed sampler，height 路径清零 vy | Stand/Forward/Backward/Forward+Turn = 30/25/20/25% |
| Fresh initialization | 可用 Teacher 或迁移旧 Student | 仅 Teacher Actor/std；height 新列零，Critic/AMP 随机、optimizer 新建、iteration 0 |
| Checkpoint contract | v1 / height v2 | 独立 v3，experiment=`temporal_pose_amp_v2` |

逐帧特征顺序为：base height 1D、29 个 joint positions、五个 end-effectors 15D、box position 3D、heading-removed root rotation 6D。保留原 preprocessing 和坐标变换；根线/角速度在每一帧均被 mask。实际 native `compute_amp_observations()` 与 reference preprocessing 的坐标一致性有单测覆盖。

连续 expert interpolation 参考[原 PhysHSI 的 MotionLib.get_expert_obs()](https://github.com/Sage-PhysicalAI/PhysHSI/blob/main/legged_gym/legged_gym/envs/motionlib/motionlib_carrybox.py)。新 sampler 在同一 clip 中均匀采样合法起点，并按实际 `control_dt` 递增；floor/ceil 均限制在该 clip 内。每个 clip 的全局概率为 `P(group) * weight / sum(group_weights)`，不按 clip 长度加权。PPO 的 temporal 分支只调用 `get_expert_obs(batch_size)`，不读取 policy 最后一维作为标签。

`carrybox_pose_amp_r1_expanded_height.yaml` 和全部 reference 文件原样保留：10 条 carryWith、7 条 hold，包括 B1/B2/B3、原 HOLD 和 height references。长度范围为 119–631 帧，均足以覆盖 10 个 policy frames 的 0.18s 跨度；本次无需延展。短 clip 的处理有明确检查：仅静态 HOLD 可以在内存中重复静态姿态；短 moving clip 或非静态 HOLD 报错停止，绝不跨 clip 拼接或静默丢弃。文件哈希、组内权重、全局概率、长度审计均写入 expert identity。

Policy validity 是 runner 中独立的逐环境计数，跨 `storage.clear()` / rollout iteration 连续保留，在 episode reset 或新 handoff 清零。前 9 个 Student steps 照常参与 PPO/task reward，AMP reward 和 discriminator selection 使用独立 mask。原环境在 reset 前产生的 AMP snapshot 保证有效 terminal window 包含 terminal frame。恢复 checkpoint 时不恢复 simulator state，因此从真实 Teacher episode 和空 validity 开始。

AMP 的 `[512, 256]` MLP、LSGAN、gradient penalty 和 reward prediction 原样复用 `amp.py`，该文件没有修改。奖励仍为：

```python
gate = pose_gate_floor + (1 - pose_gate_floor) * exp(-linear_error / linear_sigma - yaw_error / yaw_sigma)
bonus = dt * 2.0 * gate * amp_raw_reward  # only valid Student temporal windows
total_reward = task_reward + bonus
```

`pose_gate_floor=0.5`；tracking errors 已是 squared errors，不再平方。以后可以将 floor 设为 1.0 关闭 gate；本次没有这样做。没有增加 gait、foot clearance、box pose reward。

新 sampler 的 Stand 为零速度；Forward `vx∈[0.1,1.2]`；Backward `vx∈[-0.6,-0.1]`；Forward+Turn `vx∈[0.4,1.0]`、`abs(yaw)∈[0.1,0.7]`，左右各 50%，speed/magnitude/sign 独立。所有目标 `vy=0`。原 4–6s resampling 与 `(0.8,0.6,1.2)` rate limiter 保留，ramp 不增加组合限制。Height 的范围、0.05m/s rate、4–6s interval 和独立采样代码完全未改。

## 修改文件及必要性

| 文件（相对仓库根目录） | 必要性 |
| --- | --- |
| `rsl_rl/rsl_rl/modules/masked_pose_amp.py` | 600→540 逐帧投影、跨 rollout 的有效帧计数 |
| `rsl_rl/rsl_rl/storage/vel_track_pose_amp_rollout_storage.py` | AMP storage 宽度参数化；旧默认仍为 55 |
| `rsl_rl/rsl_rl/algorithms/mixed_handoff_ppo.py` | 新路径独立采样 expert，不再匹配 Stand/Moving |
| `rsl_rl/rsl_rl/runners/vel_track_pose_amp_on_policy_runner.py` | opt-in contract、540D 网络、warmup mask、Teacher-only guard、保存/恢复/actor 加载 |
| `legged_gym/legged_gym/envs/motionlib/motionlib_pose_amp.py` | 统一 temporal expert sampler、概率与 clip 长度审计 |
| `legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp_config.py` | 独立配置 overlay，自动启用原 height 配置 |
| `legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp.py` | 仅新实验安装新的 velocity sampler |
| `legged_gym/legged_gym/mixed_handoff.py` | 新 sampler 与可选注入点；共享 HandoffState 默认仍调用旧 sampler |
| `legged_gym/legged_gym/utils/helpers.py` | 原生 CLI `--temporal_pose_amp` |
| `legged_gym/legged_gym/utils/task_registry.py` | 按 opt-in 选择 expert 类和采样概率 |
| `legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py` | debug/training CLI 同步支持 opt-in |
| `legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py` | 从 checkpoint 自动选择 height 与新 mixed sampler |
| `legged_gym/legged_gym/scripts/sweep_velocity_tracking.py` | 新 contract 加载；ID/OOD target 标注、筛选；mixed 自动用新分布 |
| `legged_gym/legged_gym/scripts/summarize_velocity_sweep.py` | 按 ID/OOD 分别汇总，同时保留原总表 |
| `legged_gym/legged_gym/scripts/height_sweep_figures.py` | 支持筛选后不完整的 ID/OOD 网格 |
| `tests/test_temporal_pose_amp.py` | 10 项针对性测试，覆盖特征、时间、边界、概率、初始化、恢复及配置隔离 |
| `tests/smoke_temporal_pose_amp.py` | 可复跑的真实 GPU 边界、维度、finite 检查及容量压力测试 |
| `docs/temporal_pose_amp_v2.md`、`evaluation/temporal_pose_amp_v2/validation.json` | 实验 contract、命令及实际验证记录 |

Teacher/Student 物理交接、Pickup RSI、Actor/Critic 网络、task rewards、termination、PPO hyperparameters、learning rate、AMP batch size 256、仿真/PD/domain randomization 均保留。配置不变性单测将新 overlay 与旧 height overlay 逐项比较。

## 实际验证（2026-12-05）

环境：`physhsi_carrybox`，Python 3.8.20，PyTorch 2.4.1+cu118，RTX 4090 D 24GB。完整数值、reference identity 与 checkpoint hashes 见 [validation.json](../evaluation/temporal_pose_amp_v2/validation.json)。本机原始日志和 smoke checkpoints 在 `experiments/temporal_pose_amp_v2/`，未提交训练权重。

- 新增 temporal 单测 **10/10**；temporal、旧 AMP、height、reward、RSI、evaluation 重点回归 **66/66**。
- 完整 suite **160 项**：仍有 **8 failures + 2 errors**。在 `/tmp` 导出的原始 `cbaa39c4` 上执行原 150 项测试，复现完全相同的失败名称：`test_handoff_native_regression` 的旧 reward fixture（7 个 subtest 和末尾 aggregate assertion），以及两个 registry 测试在 Python 3.8 下用内置 `tuple` 代替 `typing.Tuple` 的错误。本次未修改无关 fixture。
- 64 env × 100 steps × 5 rollout：5 次 PPO updates，AMP reward/loss/gradients finite；从 `model_5.pt` strict resume 一轮，产生 iteration 6 checkpoint。
- 4096 env × 100 steps × 2 rollout：真实 PPO/AMP 更新通过；PyTorch peak allocation **5,225,124,864 bytes（4.87 GiB）**。
- 另一次 4096×100×2 逐步审计：**95,806** 个有效窗口、**3,093** 个 pre-reset terminal windows、**32,871** 个仅 PPO/task 的 warmup steps、**1,648** 个跨 rollout 延续环境；40 个 discriminator batches 均为 policy/expert `[256,540]`。该次 device-wide `nvidia-smi` 峰值 **15,441 MiB**，包含同期轻量 viewer 进程。
- 单独容量压力测试：把真实有效 Student transitions 重复填满 **409,600** slots，保持网络、PPO 参数和 AMP batch 不变。两轮更新 finite；PyTorch peak **10,050,031,616 bytes（9.36 GiB）**，device-wide peak **17,475 MiB（17.07 GiB）**。这是容量测试，不是正式训练数据或训练效果结论。
- 新 checkpoint：headless mixed play 1000 steps、真实图形 viewer 300 steps、fixed 9-case evaluation、mixed 8-env evaluation、OOD 4-case 子集（含绘图）通过；原生 `train.py` CLI smoke 通过。
- 旧 checkpoint：Nov03 738D/55D 播放通过，Dec03 739D/55D 的 9-case height evaluation 通过。

限制：新 smoke 模型只训练了 5 个 rollout。Fixed 9 个试次全部在稳态统计窗口前结束；mixed 有 1/8 个试次到 horizon。评估成功指接口与完整记录/汇总成功，不代表 tracking 或 motion quality 已收敛。未执行正式长训练，也未做最终模型的完整多 seed benchmark。

## 训练命令

从仓库根目录执行。新实验自动启用 height；不要传旧 Student 初始化参数或在首训时传 `--resume`。

```bash
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
TEACHER=legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
RUN=legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v2

python legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py \
  --temporal_pose_amp --teacher_checkpoint "$TEACHER" \
  --headless --rl_device cuda:0 --num_envs 4096 --steps_per_env 100 \
  --max_iterations 20000 --seed 1 --run_name temporal_pose_amp_v2 \
  --log_dir "$RUN"
```

也支持原生入口（默认 Teacher 路径相同，日志按时间戳建立）：

```bash
python legged_gym/legged_gym/scripts/train.py \
  --task carrybox_vel_track_pose_amp --temporal_pose_amp \
  --teacher_checkpoint "$TEACHER" --headless --rl_device cuda:0 \
  --num_envs 4096 --steps_per_env 100 --max_iterations 20000 \
  --seed 1 --run_name temporal_pose_amp_v2
```

新实验自身 checkpoint 可 strict resume；不接受旧 AMP contract：

```bash
python legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py \
  --temporal_pose_amp --teacher_checkpoint "$TEACHER" \
  --resume --resume_path "$RUN/model_500.pt" \
  --headless --num_envs 4096 --steps_per_env 100 --max_iterations 19500 \
  --seed 1 --log_dir "${RUN}_resumed"
```

## Viewer 与 command tracking evaluation

播放和 evaluation 自动从 checkpoint contract 选择 sampler，无需另传 temporal flag。旧 checkpoint 使用原 sampler。下面的 `STUDENT` 指正式训练产生的 checkpoint；本次可用于接口复查的短测试 checkpoint 是 `experiments/temporal_pose_amp_v2/gpu64/model_5.pt`。

```bash
STUDENT="$RUN/model_20000.pt"

python legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode mixed --num_envs 1 --steps 3000

python legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode fixed --fixed_command 0.6 0 0.3 --fixed_height 0.7357728600502014 \
  --num_envs 1 --steps 3000

# 保留原 height 网格：11 vx × 9 yaw × 5 height = 495 cases / seed。
# 输出同时包含 ID/OOD 标签和各自汇总，可与旧模型完整网格横向比较。
python legged_gym/legged_gym/scripts/sweep_velocity_tracking.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode fixed --command_subset all --seeds 1 2 3 --episode_length_s 60 \
  --output_dir evaluation/temporal_pose_amp_v2_fixed

# 新训练分布，含独立 height resampling 与原 command ramp。
python legged_gym/legged_gym/scripts/sweep_velocity_tracking.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$STUDENT" \
  --mode mixed --mixed_envs 16 --seeds 1 2 3 --episode_length_s 60 \
  --output_dir evaluation/temporal_pose_amp_v2_mixed
```

固定评估可用 `--command_subset in_distribution` 或 `--command_subset ood` 单独运行子集，配不同 output directory。默认 `all` 保留全部原网格：其中 175 个 ID cases、320 个 OOD cases（每 seed）。Turn-in-place、backward-turn、低于 0.4m/s 或高于 1.0m/s 的 forward-turn 均属于 OOD；只按稳态 target 分类，不把合法 ramp 途经的组合当成 sampler 错误。输出 `command_distribution_summary.csv` 和 `summary.json.command_distributions`，旧的 `sweep_summary.csv`、`height_summary.csv` 与总表仍存在。固定网格按试次等权汇总，不假装等同于 30/25/20/25% 的训练分布；mixed 用于实际训练分布评估。

复跑重点测试与 GPU 审计：

```bash
PYTHONPATH=tests python -m unittest \
  test_temporal_pose_amp test_vel_track_pose_amp test_height_command \
  test_height_tracking_evaluation test_velocity_sweep test_velocity_tracking_analysis \
  test_minimal_student_rewards test_pickup_rsi_efficiency

python tests/smoke_temporal_pose_amp.py \
  --temporal_pose_amp --teacher_checkpoint "$TEACHER" --headless \
  --num_envs 4096 --steps_per_env 100 --max_iterations 2 \
  --log_dir experiments/temporal_pose_amp_v2/recheck4096
```

容量测试在最后一条命令加 `--stress_full_student`，并换用独立的 `--log_dir`；不要将该测试输出 checkpoint 当作正式训练初始化。
