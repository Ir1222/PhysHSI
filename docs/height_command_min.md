# Minimal height-command carry locomotion：Teacher / 旧 Student 初始化

本实验保留 `pose_amp_vel` 分支及 `d3eba82` 已导入的 reference。沿用注册任务
`carrybox_vel_track_pose_amp`，通过 `--height_command` 开启增量配置，run name 为
`pose_amp_v1_height_min`。未启动正式长训练。

## 1. 基线核实与来源边界

权威配置来自 `legged_gym/logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt`，
SHA-256 为 `0704b4bb34363ebadb43d331e0605fa2953ae5ac36f9e9208f6e9eb579179248`。
完整 `train_cfg`、Teacher、expert 文件哈希、权重、模型形状及 resume 来源保存在
[checkpoint metadata](../evaluation/height_command_min/nov03_checkpoint_metadata.json)。

- 历史代码：`c75efd8ce8ded98031281b5a9b00ed71390dbccd`，提交内容是速度采样分布更新。
  本次修改前的 carrybox、该任务配置/env、runner、PPO 与该版本一致；共享 handoff 的后续差异仅是评估使用的 per-env fixed-command 接口。
- Nov03 的 `runner.resume=true`，明确指向 `Oct29_19-15-59_pose_amp_v1/model_7000.pt`。
  该源文件仍在本机，哈希为 `23be41c67949cc2f339ea87723b30ad036337e8f259b0d34d2282cbd1e94261f`，
  源 checkpoint 的 `resume=false`，其初始 Actor/std 来自下述 Teacher。
- Nov03 的 JSONL 共 1,172 行，迭代 7001–8172；TensorBoard 37 个 scalar tags 覆盖同一区间，
  无 text/tensor tags。目标 checkpoint 在迭代 8000 保存，optimizer updates=8000、steps=160000。
- run 目录只有 event、metrics 和 `model_7500.pt/model_8000.pt`，没有与进程绑定的 argv、启动日志或 Git/dirty-tree 快照。
  `/home/han/.bash_history:679` 找到下面这条**无时间戳、与 metadata 匹配的候选启动命令**。
  不能据此断言它就是该进程的原始 CLI，也不能从 checkpoint 独立证明启动时工作区无修改。
  未使用当前默认值或其他 `pose_amp_v1` 实验命令补写历史。

```bash
python legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py \
  --teacher_checkpoint /home/han/pyx/PhysHSI-carrybox/legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --resume \
  --resume_path /home/han/pyx/PhysHSI-carrybox/legged_gym/logs/vel_track_pose_amp/Oct29_19-15-59_pose_amp_v1/model_7000.pt \
  --num_envs 4096 --steps_per_env 100 --max_iterations 13000 \
  --rl_device cuda:0 --headless
```

Nov03 有效参数：4096 environments，100 steps/rollout，30 s episode，seed=1；
PhysX `sim.dt=0.005`、decimation=4（控制 dt≈0.02 s）。PickUp contact RSI 窗口 [-0.2,0.2] s，
random box reset；交接稳定时间 0.1 s、Student 初始强制站立 0 s；`handoff.height=0.72` 是箱体阈值。
`max_iterations=13000` 是当次额外 collection iterations，从 7000 起算的预期上限为 20000；实际日志止于 8172。

Teacher 是 `minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt`，
SHA-256 `09f1a9bdab3471f00a895ae164354ee04384cd13a407998e93af51dd2fde9b0f`，已与磁盘文件核对。
旧 expert 为 `carrybox_hold_carrywith_amp.yaml`：CarryWith 1/2/3 权重 [5,2,5]，
四个 synthetic HOLD 权重 [1,1,1,1]；60 FPS，一帧 pose，按 Stand/Moving 选择原 MotionLib 池。

Student 奖励完整列表如下，不含 Oct30、Nov01、Nov02 的脚步引导奖励：

| 项 | 原始 scale（统一在准备阶段乘一次 dt） |
|---|---:|
| carry_lin_vel_tracking / carry_yaw_vel_tracking | 3.0 / 2.5 |
| carry_bilateral_contact | 0.5 |
| lin_vel_z / ang_vel_xy / orientation | -1.0 / -0.05 / -1.0 |
| dof_acc / action_rate / torques | -1e-7 / -0.03 / -1e-4 |
| dof_vel / dof_pos_limits / dof_vel_limits / torque_limits | -2e-4 / -5.0 / -1e-3 / -0.03 |

速度 tracking kernel 为 `exp(-squared_error/0.25)`。AMP gate floor=0.5、style weight=2.0，
Stand 阈值 linear/yaw 都为 0.05；54D pose + 1D mode=55D，无 normalizer。
contact/drop/separation/grasp-loss 规则不变：箱底阈值 0.15 m、XY 距离 1 m、grasp grace 0.3 s；tilt termination 关闭。
Actor/Critic 隐藏层均 [512,256,256]、ELU、action=29。
PPO epochs=5、minibatches=4、clip=0.2、gamma=0.99、lambda=0.95、entropy=0.01，
初始 LR=2e-4、adaptive KL=0.01；保存时 LR=0.00011390625。
smoothness coef=0.1、bounds=[0.1,1.0]；AMP batch=256。完整 Teacher 奖励及随机化参数见 metadata。

注意 Student 命令来自 `HandoffState`，不是父配置中用于 Teacher 的 `commands.ranges/resampling_time`。
`c75efd8` 的 Student 采样为 stand/vx-only/vy-only/wz-only/vx+wz，概率 20/30/10/15/25%。
vx∈[-0.6,1.2]、wz∈[-0.7,0.7]，非零分量避开 (-0.1,0.1)，4–6 s 重采样；
速度变化率 [0.8,0.6,1.2]。本实验仅将采样与平滑后的 Student vy 清零；因此 lateral-only 变成 stand。

## 2. 实现与默认值

- 新 expert 为已有 `resources/config/carrybox_pose_amp_r1_expanded_height.yaml`。
  YAML、文件、权重、MotionLib 采样逻辑均未修改；新 checkpoint 记录扩充 expert identity，详见
  [validation.json](../evaluation/height_command_min/validation.json)。
- height target 独立均匀采样于 [0.6857728600502014,0.7857728600502014] m，独立 4–6 s 重采样，
  从第一次交接起开放全范围，所有速度模式均可变化；applied height 在交接时精确初始化为实际 pelvis 高度，
  随后以 **0.05 m/s** 限速。不设 curriculum，不修改箱体 `handoff.height`。
- 地面为原 plane；高度是 pelvis rigid-body world Z 减 env-origin Z（此地面原点 Z=0）。
  新 reference 的 `pelvis_ground_height == base_position[:,2]`，ground_z=0，单位 m。
  原 AMP `base_height=max(root_z-left_ankle_pitch_z, root_z-right_ankle_pitch_z)` 继续保留，
  不能拿它代替 pelvis 离地高度。height-cycle 实际这两个范围分别约为 [0.685773,0.785773] 和 [0.632848,0.732840] m。
- 环境内部 raw `obs_buf`/配置仍是 Teacher 的 738/126，历史仍为 6×123。
  `step/reset/get_observations` 的 Student 输出末尾追加一个当前 applied height，得到 **739/127**；
  训练和播放都从这套环境接口取 observation，Teacher 始终只取前 738 维。旧 vy 特征位置不动。
- 唯一新增 Student 奖励 `carry_height_tracking = exp(-(actual_height-executed_height)^2 / sigma)`，
  **scale=1.0、sigma=0.0025 m²**（5 cm 误差时原始奖励为 exp(-1)）。
  `height_command.reward_scale/reward_sigma` 映射到 Student reward 配置；原准备阶段统一乘 dt，函数内不乘。
  `step` 开始快照 action 实际使用的 height；下一步的 command 更新不影响当前 reward。
  terminal critic 在 reset 前拼接 height；done 时不推进 height，reset 后新 episode 的 height 清零。
- `--student_init_checkpoint` 可选。省略时从 `teacher_checkpoint` 复制原 738D Actor 和兼容 std，
  Actor 新增 height 输入列为零；127D Critic 和 55D AMP discriminator 随机初始化。
  std 缺失或形状不兼容时沿用配置值；形状兼容但非有限/非正值时报错，与原 Oct29 初始化规则一致。
- 显式 `--student_init_checkpoint` 仍使用 dd11574 的旧 Student 迁移：Actor/Critic 第一层原输入列完整复制，
  新增末列为零；其余兼容权重、std、55D AMP 一并复制。此显式参数仍要求旧 Student checkpoint。
  两种新实验初始化都重建 Adam、从 iteration 0 开始、使用配置 LR=2e-4；不加载旧 optimizer，不属于 full resume。
- 新 checkpoint 的 training contract version=2 记录 739/127、Teacher=738、history=6×123、vy=0 和 height 语义，
  同时保存新 expert identity 与 source 文件哈希/迁移方式（旧 Student 来源还记录源迭代）。
  Teacher 初始化记录 `source_type=teacher`、`critic=random`、`amp=random`、`optimizer=fresh`。
  严格 resume 检查保留，并新增 height 配置比较；resume 不执行任何新实验初始化分支。

## 3. 修改文件及必要性

| 文件 | 必要修改 |
|---|---|
| `legged_gym/legged_gym/height_command.py` | 独立 target/applied 状态、限速与末尾拼接；不触碰共享速度采样器 |
| `legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp_config.py` | 默认关闭的 height 配置、单一奖励及新 reference/run overlay |
| `legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp.py` | vy 限制、执行时 height 快照、奖励、输出 observation 与 terminal/reset 接线 |
| `rsl_rl/rsl_rl/runners/vel_track_pose_amp_on_policy_runner.py` | 明确的小型权重迁移、新合同、storage 维数参数、Teacher slice、严格恢复和 height 播放加载 |
| `legged_gym/legged_gym/utils/helpers.py` | 原生 parser 注册 `height_command/amp_expert_config/amp_motion_root`，将实验 overlay 接到原任务 |
| `legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py` | 专用入口也识别 height/run name，预检使用新 reference |
| `legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py` | 从新合同识别 height Student，固定 height 参数，沿用环境 observation 接口 |
| `tests/test_height_command.py` | 迁移等价性、全范围采样、奖励时序、历史维数、timeout、PPO、save/load/拒绝错误 resume |
| `evaluation/height_command_min/*`、本文 | 保存基线、验证结果和可运行命令 |

没有修改 PPO、storage 实现、discriminator、MotionLib、reference 数据、真实自由箱体物理交互或其他奖励。

## 4. 正式训练、恢复和播放

以下均从仓库根目录执行；本机环境为 `physhsi_carrybox`。
原生 `train.py --help` 已实际核实支持本节所有参数。

```bash
conda activate physhsi_carrybox
cd /home/han/pyx/PhysHSI-carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
TEACHER=legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
NOV03=legged_gym/logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt
EXPERT=legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml

# 只加载 Teacher 的新实验初始化：省略 --student_init_checkpoint，不加 --resume
python legged_gym/legged_gym/scripts/train.py \
  --task carrybox_vel_track_pose_amp --height_command \
  --teacher_checkpoint "$TEACHER" \
  --amp_expert_config "$EXPERT" --run_name pose_amp_v1_height_teacher \
  --num_envs 4096 --steps_per_env 100 --max_iterations 20000 \
  --seed 1 --rl_device cuda:0 --headless
```

若需保留 dd11574 的 Nov03 Student 初始化，给上面的命令添加
`--student_init_checkpoint "$NOV03"`，并使用独立 run name，例如 `pose_amp_v1_height_min`。

新实验 checkpoint 的严格 resume（不传 `student_init_checkpoint`）。下面路径是已生成的 smoke checkpoint，
正式恢复时将 `HEIGHT_CKPT` 换成正式 run 中的文件；`max_iterations` 是本次额外迭代数。
这些恢复/播放命令依赖上面设置的 `TEACHER/EXPERT`。

```bash
HEIGHT_CKPT=legged_gym/logs/vel_track_pose_amp/Dec03_12-21-28_pose_amp_v1_height_teacher_smoke/model_3.pt
python legged_gym/legged_gym/scripts/train.py \
  --task carrybox_vel_track_pose_amp --height_command \
  --teacher_checkpoint "$TEACHER" --amp_expert_config "$EXPERT" \
  --resume --resume_path "$HEIGHT_CKPT" \
  --run_name pose_amp_v1_height_min_resume \
  --num_envs 4096 --steps_per_env 100 --max_iterations 10000 \
  --seed 1 --rl_device cuda:0 --headless

# 固定 vx=0.3 m/s、vy=0、wz=0.2 rad/s、pelvis target=0.73577286 m
python legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py \
  --teacher_checkpoint "$TEACHER" --student_checkpoint "$HEIGHT_CKPT" \
  --mode fixed --fixed_command 0.3 0 0.2 --fixed_height 0.73577286 \
  --num_envs 1 --steps 3000 --rl_device cuda:0
```

播放仍从原完整 Approach→Teacher pickup→gate 运行；Viewer 默认 gate 稳定时间 0.3 s、初始 stand 0.5 s 不变。
如需与训练 gate 完全一致，加 `--stable_duration_s 0.1 --student_initial_stand_duration_s 0`。
固定高度也经过交接初始化和限速。无显示环境加 `--headless`，需要时序 CSV 加 `--csv /tmp/height_play.csv`。

## 5. dd11574 首次实现的验证与边界

- 原 Pose AMP 11 tests + 新增 4 tests 通过。命令：
  `python -m unittest discover -s tests -p test_vel_track_pose_amp.py`；
  `python -m unittest discover -s tests -p test_height_command.py`。
- 真实 Nov03 权重在 CPU/GPU 上，各 128 个旧 observation，height 取低/中/高三点：
  Actor/Critic 最大绝对输出差均为 **0**；std/AMP 逐项完全一致，见
  [migration_check.json](../evaluation/height_command_min/migration_check.json)。
- 原生 train：32 env×100 steps×3 iterations，9,600 环境步、3 PPO updates/60 optimizer steps，成功保存 `model_3.pt`。
  严格 resume 再运行 1 iteration，保存 `Dec03_11-35-05_pose_amp_v1_height_min_resume_smoke/model_4.pt`，计数恢复为 4。
  新旧 checkpoint 对比证实：除指定 height、expert 与实验运行参数外，算法、policy、原奖励及其他环境配置一致。
- 固定高度 headless 播放：4 env×1000 steps，1,246 Student steps、6 次交接、5 次 reset、4 次 Student timeout。
  全步核对 vy=0、固定 target、当前 action 的 height、reward 和 reset：
  交接 applied 与实际 pelvis 误差 **0**；每步 height 最大变化 **0.000999987 m**；
  原始奖励公式误差不超过 **9.53e-8**，加权奖励确认只乘一次 dt。
- terminal hook 的 pre-reset height、runner 的 timeout bootstrap、失败时不 bootstrap、
  旧合同拒绝 full resume、height 配置不匹配拒绝 resume、显式旧 Student 参数拒绝 Teacher checkpoint 均有测试。
  [validation.json](../evaluation/height_command_min/validation.json) 与
  [play_boundaries.csv](../evaluation/height_command_min/play_boundaries.csv) 保存结果和关键边界。

checkpoint 与完整短运行日志保留在本机（遵循仓库 logs 忽略规则）；提交包含配置、测试、metadata 和验证摘要。
短验证仅证明接线与训练/播放流程可执行，尚未验证 height 学习收敛、全速度/全高度 tracking 质量或长期搬运稳定性。
新 reference 原有 `physics: not_run` 标记保持原样；本次未重新开展 reference 物理评估。

## 6. Teacher-only 初始化增量验证（基于 dd11574）

此增量仅修改 runner 的 Actor/std 初始化分支与两个 CLI 的帮助文字，补充测试和本文。
命令采样、height 范围、observation、奖励、termination、PPO、AMP 结构、reference 和物理环境均未修改。

- 共 17 tests 通过（height 6 + 原 Pose AMP 11）。新增测试核对 Actor 原列/零列、兼容 std 及缺失/形状不兼容时的默认值、
  Critic/AMP 随机初值保留、optimizer 为空且计数从 0 开始、Teacher 冻结、save/load/play 和严格 resume。
  原显式 Student 的 Actor/Critic/AMP 迁移测试继续通过。
- 使用真实 Teacher，CPU/GPU 各 128 个 observation、低/中/高三个 height：Actor 最大输出差全部为 **0**，
  std 完全一致；加载 Actor/std 未改动随机初始化的 Critic。
- 原生 `train.py` **未传 `--student_init_checkpoint`**，32 env×100 steps×3 iterations：
  完成 3 PPO updates/60 optimizer steps，保存
  `Dec03_12-21-28_pose_amp_v1_height_teacher_smoke/model_3.pt`。
  同一参数下严格 resume 再运行 1 iteration，保存
  `Dec03_12-23-11_pose_amp_v1_height_teacher_resume_smoke/model_4.pt`，计数为 4 updates/80 steps，初始化来源保持一致。
- 上述 `model_3.pt` 固定 vx=0.3、vy=0、wz=0.2、height=0.73577286 的 headless 播放：
  4 env×1000 steps，263 Student steps、8 次交接、10 次 reset；运行、读取新 observation 和固定高度接口正常。
  此短训模型尚不具备已验证的稳定搬运/高度跟踪能力。
- 保存的新 checkpoint 与 dd11574 smoke checkpoint 比较：`algorithm/policy/amp/environment/training_contract/expert` 完全一致。
  初始化来源记录指向 Teacher 的实际绝对路径与 SHA-256，并明确 Critic/AMP 为 random、optimizer 为 fresh。

结构化结果见 [teacher_init_validation.json](../evaluation/height_command_min/teacher_init_validation.json)。
完整短运行日志保留在本机 `evaluation/height_command_min/teacher_*_smoke.log`；没有启动正式长训练。
