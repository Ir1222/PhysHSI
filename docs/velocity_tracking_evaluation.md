# Velocity tracking 的固定指令评估

带高度指令的 Dec03 Student 请使用[速度与高度完整评估](height_tracking_evaluation.md)。旧模型的单轴评估命令继续适用。

已归档的实测记录：[2026-12-02 model_8000 完整范围评估](../evaluation/velocity_tracking/2026-12-02_model8000/README.md)，包含 81 次完整回合结果、初次四项固定指令结果、图表及压缩逐帧数据。

`play_vel_track_pose_amp.py` 是推理查看器，不更新权重。它先由冻结 Teacher
完成接近/搬起箱子，再通过物理门控交给 Student。默认门控要求箱体中心高度
超过 0.72 m、双手满足接触/距离条件、箱底离开支撑面超过 0.01 m，持续 0.3 s。
Student 先接收 0.5 s 零指令，随后开始执行选定的指令模式。

## mixed 的含义

`mixed` 指 Student 的速度目标混合采样；Teacher/Student 仍按阶段切换。
每 4–6 s 重采样，三维指令为 `[vx, vy, wz]`。

| 指令类型 | 概率 | 非零分量取值范围 |
| --- | ---: | --- |
| 站立 | 20% | 全零 |
| 前进/后退 | 30% | vx: [-0.6, -0.1] 或 [0.1, 1.2] m/s |
| 侧移 | 10% | vy: [-0.5, -0.1] 或 [0.1, 0.5] m/s |
| 原地转向 | 15% | wz: [-0.7, -0.1] 或 [0.1, 0.7] rad/s |
| 前后移动并转向 | 25% | 同时采样上述 vx、wz，vy=0 |

这些是采样概率，不是短时间测试中保证出现的比例。指令每秒最大变化量默认是
`[0.8, 0.6, 1.2]`，单位分别是 m/s²、m/s²、rad/s²。
例如目标 vx 从 0 变成 0.3 m/s，实际输入 policy 的指令约需 0.38 s 才到目标。
训练配置继承同一个 mixed 调度器，但默认训练使用 PickUp RSI，门控持续时间为
0.1 s、初始站立为 0 s；查看器保留完整接近过程及 0.3/0.5 s 设置。

## 一次可复现的固定指令测试

在可运行 Isaac Gym 的环境中，从 `legged_gym` 目录执行：

```bash
conda activate physhsi_carrybox
cd /home/han/pyx/PhysHSI-carrybox/legged_gym

python legged_gym/scripts/play_vel_track_pose_amp.py \
  --teacher_checkpoint logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --student_checkpoint logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt \
  --mode fixed --fixed_command 0.3 0 0 \
  --num_envs 1 --seed 1 --steps 3000 --episode_length_s 60 \
  --csv logs/velocity_tracking_eval/forward_03_seed1.csv

python legged_gym/scripts/analyze_velocity_tracking.py \
  logs/velocity_tracking_eval/forward_03_seed1.csv --settle-seconds 2
```

加 `--headless` 可关闭查看窗口用于批量测试。当前控制步长约 0.02 s，3000 步是
60 s 总仿真时间，包含 Teacher、Student 及可能的失败重置。它不保证 Student
持续运行 60 s，也不保证得到完整结束的 episode；正常跑满时长的边界与初始化
还有一步偏差，末尾未结束的 episode 会明确标记 `incomplete`。

`--csv` 输出原始诊断 CSV 以及同名 `.metadata.json`，记录 checkpoint 绝对路径、
SHA-256、seed、控制周期和门控设置。每次测试使用不同 CSV 文件名，避免覆盖。

分析脚本无需 Isaac Gym，输出到 `<CSV文件名去掉扩展名>_report/`：

- `figures/tracking_env_0.png` / `.svg`：目标指令、平滑后实际指令、实测速度三条曲线。
- `tracking.csv`：展开成独立列的 vx/vy/wz、速度模长、逐帧误差、控制阶段和失败信息。
- `summary.json`：全 Student 过程、指令稳定窗口、每条目标指令及每个 episode 的统计。

分析旧 CSV 也可运行，但缺少 metadata 时不能确认它对应的模型和随机种子。

## 测量口径

线速度采用 pelvis **仅去除 yaw 后的朝向坐标系**，vx 向前、vy 向左，单位 m/s；
wz 是 pelvis 在世界 Z 轴上的角速度，单位 rad/s，正值向左转。这与当前训练奖励
的测量一致。它不是箱子的速度，也不是任意倾斜身体坐标系里的 `base_velocity`。

逐帧误差 = 本次 action 执行后、reset 前的实测速度 - 本次 action 的
`executed_command`。不用 `next_applied_command`，避免错一帧。
只统计 `executed_phase == 1`，保留失败前最后一帧。图中 Teacher 时段留空，
重置处断开曲线并用红线标记，不把重置后的姿态当成失败前速度。

两套误差都需要看：

1. `all_student`：全部 Student 控制步，包含初始零指令、斜坡、过渡和失败帧。
2. `constant_command_window`：跳过强制站立，等目标不变且平滑指令到达目标，
   再等 `--settle-seconds`（默认 2 s）。图中浅绿色区域就是该窗口。这个名字只说明
   **指令稳定**，并不代表机器人实际已经稳定。

vx/vy/wz 分别报告实测均值、偏差、MAE、RMSE、95% 绝对误差分位数。
均值接近目标仍可能有很大振荡，因此需要结合曲线和 RMSE。
平面速度模长是辅助量；只看模长可能掩盖走反或侧向漂移。

统计按控制步平均，长 episode 权重更高；不要仅凭它判断成功率。
同时看 Teacher/Student 失败 episode 数、是否进入 Student、每次 Student 的
持续时间和失败原因。`incomplete` 是截断观测，不算成功；失败/超时同时出现时按
失败统计。没有 Student 样本或没有指令稳定窗口时，误差是不可测，不会写成 0。

## 训练迭代时如何比较

先固定 Teacher、Student、seed、门控和测试长度，逐项测试：

| 测试 | `--fixed_command` |
| --- | --- |
| 抱箱站立 | `0 0 0` |
| 前进 | `0.3 0 0`、`0.6 0 0` |
| 后退 | `-0.2 0 0` |
| 左/右侧移 | `0 0.2 0`、`0 -0.2 0` |
| 左/右转 | `0 0 0.3`、`0 0 -0.3` |
| 前进转弯 | `0.3 0 0.3` |

每组用 seed 1/2/3 分别保存，逐 seed 对比误差和失败情况，再扩大速度范围。
这些是建议的项目内诊断用例，不是已经验证的可达性能标准。
先用 fixed 定位哪个轴有问题，再用 mixed 看切换过程；对候选 checkpoint 使用
完全相同的用例，依据误差、振荡和失败持续时间共同选模型。不同训练 run 的
iteration 数不能直接当成性能排名。评估结果应先指导后续训练改动，测试脚本本身
不启动训练。

## 完整范围批量评估

`sweep_velocity_tracking.py` 将每个固定指令放在独立的 PhysX 环境中，同时评估。
默认包含 27 个用例（26 个非零单轴指令、一个共享零指令基线），每个用例分别跑
seed 1/2/3。每次从完整 Teacher 接近过程开始，只记录第一个回合，直到物理失败
或 60 s 回合超时。已经结束的环境后续自动 reset 不进入统计。

```bash
python legged_gym/scripts/sweep_velocity_tracking.py \
  --teacher_checkpoint logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --student_checkpoint logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt \
  --output_dir logs/velocity_tracking_eval/my_model8000_sweep \
  --seeds 1 2 3
```

默认 vx 档位：`-0.6 -0.4 -0.2 -0.1 0 0.1 0.3 0.6 0.8 1.0 1.2` m/s。
vy 档位：`-0.5 -0.3 -0.2 -0.1 0 0.1 0.2 0.3 0.5` m/s。
wz 档位：`-0.7 -0.5 -0.3 -0.1 0 0.1 0.3 0.5 0.7` rad/s。
0 是同一组抱箱站立试验，复用于三轴的基线。

可通过 `--grid_json` 指定包含 `vx`、`vy`、`wz` 三个数组的 JSON 文件，取值必须
位于当前训练范围内。中断后用相同命令加 `--resume`，已完整结束的 seed 会跳过；
脚本会核对模型校验值、档位、时间设置和评估代码，避免混合不同实验。

主要输出：

- `vx.csv`、`vy.csv`、`wz.csv`：各轴指令档位及所有速度分量的结果。
- `sweep_summary.csv`：27 个用例的完整汇总。
- `individual_trials.csv`：81 次独立试验的结果，保留 seed。
- `figures/response_curves.png` / `.svg`：目标与实测均值、RMSE、到达回合时限的次数。
- `figures/cross_axis_drift.png` / `.svg`：只给一个轴指令时，另外两个轴的漂移。
- `seed_N/`：原始逐帧 CSV、每次试验的 JSON、仿真日志及环境配置。

范围汇总按 **seed 等权**。实测均值是每个 seed 的时间均值再平均，RMSE 是各 seed
的 MSE 等权平均后开根号，避免长存活回合占据全部权重。误差条是各 seed 均值的
样本标准差，既不是单回合内振荡幅度，也不是置信区间。
没有进入指令稳定窗口的试验，其速度误差留空；它的失败仍计入失败次数。
必须同时看 `constant_command_window_trials` 和 `horizon_with_student`。
前者表示有多少次试验产生了稳定指令窗口，后者表示进入 Student 后坚持到完整
回合时限的次数，不能把失败前仍然较小的误差理解成可靠跟踪。

这套测试沿用查看器的环境设置，包含不同初始化/环境随机因素；单轴曲线尚不能
说明同时给 vx/vy/wz 组合指令时也能达到相同性能。不同 seed 和批量环境数会改变
随机数消耗顺序，批量试验不要求与旧的单环境 seed=1 曲线逐帧一致。
