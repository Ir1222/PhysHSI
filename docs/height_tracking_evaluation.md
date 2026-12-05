# Dec03 Student：速度与高度完整评估

正式结果：[2026-12-05 model_20000：1,485 个 fixed + 48 个 mixed 完整回合](../evaluation/velocity_tracking/2026-12-05_model20000_height/README.md)。

沿用 Dec.2 的 `sweep_velocity_tracking.py`、`analyze_velocity_tracking.py` 和
`summarize_velocity_sweep.py`。根据 Student checkpoint 自动识别 739D height 合同，读取保存的高度配置，
用兼容加载器加载 Student，Teacher 始终使用前 738D observation。检查 Teacher 文件哈希与训练来源一致。
旧 738D checkpoint 继续使用原 27 组单轴速度网格。

## 指令覆盖

新模型的默认 fixed 网格是以下三个列表的完整笛卡尔积：

| 维度 | 取值 |
| --- | --- |
| vx (m/s) | -0.6, -0.4, -0.2, -0.1, 0, 0.1, 0.3, 0.6, 0.8, 1.0, 1.2 |
| yaw / wz (rad/s) | -0.7, -0.5, -0.3, -0.1, 0, 0.1, 0.3, 0.5, 0.7 |
| pelvis 离地高度 (m) | 0.6857728601, 0.7107728601, 0.7357728601, 0.7607728601, 0.7857728601 |

高度由 checkpoint 的区间端点与 25/50/75% 分位点生成，不将显示的小数截断值写回配置。
vy 始终为 0，作为未施加指令方向的漂移指标保留测量。495 组 × seeds 1/2/3 = **1,485 个回合**。
这包括站立高度响应、各高度下的单轴速度响应，以及前后移动与转向同时发生的组合。
网格只覆盖离散采样点，不代表训练连续范围内所有指令均得到验证。

另外 `--mode mixed --mixed_envs 16` 每 seed 运行 16 个首次回合，总计 **48 个回合**。
它直接使用训练的随机调度器：零速度 30%（20% stand + 清零后的 10% lateral）、vx-only 30%、
yaw-only 15%、vx+yaw 25%；非零分量避开 (-0.1,0.1)，速度每 4–6 s 重采样。
高度独立在 checkpoint 区间均匀采样，独立每 4–6 s 重采样，限速 0.05 m/s。
速度限速沿用 [0.8,0.6,1.2]。mixed 短回合的实际类别比例受随机性和失败影响，不保证等于采样概率。

## 一次运行全部评估

在已有 Isaac Gym 的 `physhsi_carrybox` 环境，从仓库根目录执行。批量评估自动 headless，不更新权重。

```bash
conda activate physhsi_carrybox
cd /home/han/pyx/PhysHSI-carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"

EVAL_ROOT=legged_gym/logs/height_tracking_eval/model20000_full
EVAL_COMMON=(
  --teacher_checkpoint legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
  --student_checkpoint legged_gym/logs/vel_track_pose_amp/Dec03_12-58-30_pose_amp_v1_height_teacher_init/model_20000.pt
  --seeds 1 2 3 --episode_length_s 60 --settle_seconds 2 --rl_device cuda:0
)
python legged_gym/legged_gym/scripts/sweep_velocity_tracking.py \
  "${EVAL_COMMON[@]}" --mode fixed --output_dir "$EVAL_ROOT/fixed"
python legged_gym/legged_gym/scripts/sweep_velocity_tracking.py \
  "${EVAL_COMMON[@]}" --mode mixed --mixed_envs 16 --output_dir "$EVAL_ROOT/mixed"
```

已存在的输出不会静默覆盖。中断后在对应命令加 `--resume`，要求 checkpoint、全部参数及运行代码哈希相同；
跳过完成的 seed，未完成的 seed 从其首次回合重新运行。`--grid_json` 可提供 `vx/wz/height` 列表，
只用于 fixed；拒绝越界高度、非零 vy、非零速度死区和产生重名的采样精度。

## 统计口径

- 保留完整 Approach → Teacher pickup → 物理交接门控；Viewer gate 持续 0.3 s，Student 初始零速 0.5 s。
  训练使用 PickUp RSI、gate 0.1 s、初始零速 0 s；本评估保留 Dec.2 的端到端部署查看口径。
- 每个 case/seed 仅记录第一个完整回合。Teacher 失败、Teacher 未交接超时、Student 失败分别计数。
  后续自动 reset 的回合不会替换失败样本。达到时限但未进入 Student 不算 Student 完成。
- 速度是 pelvis heading 坐标系 vx/vy 与 world-Z yaw rate。高度是 pelvis rigid-body world Z 减 env-origin Z。
  该高度不是箱体交接阈值 0.72 m，也不是 AMP 中基于脚踝的 base_height。
- 保存本次 action 使用的目标和 applied 指令；测量取执行物理后、reset 前。误差为测量减 applied，包含失败帧。
  `target_height` 与 `target_command` 都在 action 之前快照，避免 mixed 重采样把下一步目标算到上一步。
- `all_student` 包含所有 Student 步、初始站立和指令过渡。`constant_command_window` 要求速度及高度目标
  都未改变、两种斜坡都完成，再等 2 s；这只定义指令稳定窗口，不保证机器人已稳定。
- 每组固定指令内，可测量 seed 等权；RMSE 为各 seed MSE 等权平均后开根号。无窗口时指标为 null，
  失败仍保留。总体/按高度统计为可用 trial 等权，固定网格总平均不是训练概率加权分数。
  mixed 的主要指标看 `all_student`，因为独立重采样可能使联合稳定窗口较少。

## 输出与重绘

每种 mode 输出 `manifest.json`、`overview.json`、`summary.json`、`sweep_summary.csv`、
`individual_trials.csv` 和 `seed_N/` 原始逐帧 CSV、metadata、逐次 summary、环境配置及完成标记。
fixed 额外输出 `height_summary.csv`，mixed 输出 `mixed_by_seed.csv`。

`figures/` 包含 vx/yaw/height 误差与完成率的二维热图、分高度速度响应、静止高度响应和 mixed 误差图。
误差棒表示各 seed 均值的标准差，不是单回合内的波动。
`figures/traces/` 自动生成预先指定的 seed=1 时序样例：低/中/高站立、中高度 vx=0.3 和 yaw=0.3；
mixed 使用前 3 个环境。不根据结果挑选成功样例；若没有交接，图中明确显示无 Student 样本。
所有图同时导出 PNG（450 DPI）和 SVG。

```bash
python legged_gym/legged_gym/scripts/summarize_velocity_sweep.py "$EVAL_ROOT/fixed"
python legged_gym/legged_gym/scripts/summarize_velocity_sweep.py "$EVAL_ROOT/mixed"
python legged_gym/legged_gym/scripts/analyze_velocity_tracking.py \
  "$EVAL_ROOT/mixed/seed_1/mixed_000.csv" --settle-seconds 2
```

checkpoint 只在本机读取，不提交权重。保留 manifest 中的模型和源文件 SHA-256 以便复核。
