# Model 8000 速度跟踪评估记录（2026-12-02）

本次评估针对 `Nov03_11-48-17_pose_amp_v1/model_8000.pt`，包含初次四项固定指令测试，以及随后覆盖训练范围的 27 组指令 × 3 个随机种子，共 81 次完整回合的批量评估。

## 模型与代码

- 评估前代码基线：`c75efd8ce8ded98031281b5a9b00ed71390dbccd`（`pose_amp_vel`）。本提交同时保存评估所需代码改动。
- Teacher：`legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt`。
- Student：`legged_gym/logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt`。
- 模型文件使用已有本地 checkpoint；本记录通过 SHA-256 标识模型，重跑时需要对应权重。
- Teacher SHA-256：`09f1a9bdab3471f00a895ae164354ee04384cd13a407998e93af51dd2fde9b0f`。
- Student SHA-256：`0704b4bb34363ebadb43d331e0605fa2953ae5ac36f9e9208f6e9eb579179248`。

## 测试口径

每个非零用例只给一个轴固定指令，其余两个轴为零。共享零指令用例作为三个轴的基线。每档 seed 为 1/2/3，保留完整 Teacher 接近与搬箱过程，物理门控后交给 Student；每次仅统计第一个回合，物理失败或约 60 s 回合时限到达后结束。控制周期约 0.02 s。

速度取 pelvis 的 heading 坐标系 vx/vy 和世界 Z 轴角速度 wz，与训练奖励一致。比较的是本次 action 的平滑后输入指令和 action 执行后、reset 前的实测速度。

下面的误差统计采用固定指令完成斜坡后，再等 2 s 的窗口。每个有可用窗口的 seed 等权；RMSE 为各 seed 的 MSE 等权平均后开根号。失败前的可用窗口仍计入误差；没有可用窗口时不填零误差。全部 Student 步（包括过渡）指标也保存在 CSV/JSON 中。

“有效”表示有稳定指令窗口的次数，“完成”表示进入 Student 后坚持到完整回合时限的次数，分母均为 3。未进入 Student 的试验不用于判断其速度误差，但保留 Teacher 失败或未交接超时的记录。

每档仅 3 次重复，环境初始化等随机因素仍会影响结果；这些不是可靠成功率的精确估计，也不是多个速度轴同时输入时的性能保证。批量环境数改变随机数消耗顺序，所以与初次单环境 seed=1 测试不要求逐帧一致。

## 总体结果

81 次中，69 次进入 Student，58 次坚持到回合时限，11 次 Student 阶段物理失败。另外 5 次 Teacher 物理失败、7 次 Teacher 直到时限仍未完成交接。

- 小幅负向 vx、低速侧移和小幅 yaw 的响应偏弱。
- 侧移伴随非预期前进与转动，例如 vy=+0.5 时，平均 vx 约 +0.132 m/s、wz 约 -0.207 rad/s。
- vx=+1.2 有两次 Student 失稳，种子之间差异较大；vx=+1.0 本轮三次完成，不能据此认定它比中间速度更可靠。

[三轴跟踪总览](sweep/figures/response_curves.png) · [其他轴漂移](sweep/figures/cross_axis_drift.png) · [完整汇总 CSV](sweep/sweep_summary.csv) · [81 次逐次结果](sweep/individual_trials.csv)

### vx（m/s）

| 指令 | 实测均值 | RMSE | 有效 | 完成 |
| ---: | ---: | ---: | ---: | ---: |
| -0.60 | -0.485 | 0.173 | 2/3 | 2/3 |
| -0.40 | -0.191 | 0.228 | 2/3 | 2/3 |
| -0.20 | -0.089 | 0.129 | 3/3 | 2/3 |
| -0.10 | -0.010 | 0.105 | 3/3 | 3/3 |
| +0.00 | -0.019 | 0.107 | 3/3 | 3/3 |
| +0.10 | +0.086 | 0.109 | 3/3 | 3/3 |
| +0.30 | +0.271 | 0.082 | 2/3 | 2/3 |
| +0.60 | +0.355 | 0.435 | 2/3 | 1/3 |
| +0.80 | +0.653 | 0.304 | 3/3 | 2/3 |
| +1.00 | +1.031 | 0.112 | 3/3 | 3/3 |
| +1.20 | +0.621 | 0.833 | 2/3 | 1/3 |

### vy（m/s）

| 指令 | 实测均值 | RMSE | 有效 | 完成 |
| ---: | ---: | ---: | ---: | ---: |
| -0.50 | -0.438 | 0.161 | 3/3 | 3/3 |
| -0.30 | -0.252 | 0.129 | 2/3 | 2/3 |
| -0.20 | -0.106 | 0.143 | 3/3 | 3/3 |
| -0.10 | -0.001 | 0.110 | 1/3 | 1/3 |
| +0.00 | +0.005 | 0.070 | 3/3 | 3/3 |
| +0.10 | +0.033 | 0.100 | 3/3 | 3/3 |
| +0.20 | +0.064 | 0.165 | 2/3 | 2/3 |
| +0.30 | +0.226 | 0.131 | 3/3 | 3/3 |
| +0.50 | +0.374 | 0.173 | 3/3 | 3/3 |

### yaw / wz（rad/s）

| 指令 | 实测均值 | RMSE | 有效 | 完成 |
| ---: | ---: | ---: | ---: | ---: |
| -0.70 | -0.472 | 0.393 | 3/3 | 3/3 |
| -0.50 | -0.275 | 0.361 | 2/3 | 2/3 |
| -0.30 | -0.194 | 0.261 | 2/3 | 2/3 |
| -0.10 | -0.002 | 0.216 | 3/3 | 2/3 |
| +0.00 | +0.002 | 0.204 | 3/3 | 3/3 |
| +0.10 | +0.020 | 0.212 | 1/3 | 0/3 |
| +0.30 | +0.248 | 0.285 | 3/3 | 2/3 |
| +0.50 | +0.219 | 0.382 | 1/3 | 1/3 |
| +0.70 | +0.417 | 0.417 | 2/3 | 2/3 |

## 文件布局与原始数据

- `sweep/manifest.json`：模型校验值、指令网格、随机种子、时长和运行时源代码校验值。
- `sweep/summary.json`、`sweep/*.csv`：批量结果，包含所有速度分量、有效时长和失败分类。
- `sweep/figures/`：PNG 与 SVG 图。
- `sweep/raw_trials.tar.gz`：81 份逐帧 CSV、对应 metadata / summary JSON、每个 seed 的环境配置和完成记录。解压得到 `seed_1/`、`seed_2/`、`seed_3/`。
- `single_command/`：初次前进 0.3、侧移 0.2、转向 0.3、站立四项单环境测试的汇总和图；其中 `raw_trials.tar.gz` 保存四份原始 CSV 及模型 metadata。这四次在采样步数结束时截断，与完整回合批量测试的完成计数口径不同。
- `source_files.json`：归档前源文件的相对路径、长度和 SHA-256。
- `checksums.sha256`：本目录提交文件的校验值。

JSON 中保留执行时绝对路径作为来源记录；迁移到其他机器时应使用本仓库中的相对路径。归档不需要原来的绝对目录才能解压或分析。

解压并从原始 CSV 重新生成一份时序报告（在本目录执行）：

```bash
tar -xzf sweep/raw_trials.tar.gz -C sweep
tar -xzf single_command/raw_trials.tar.gz -C single_command
python ../../../legged_gym/legged_gym/scripts/analyze_velocity_tracking.py   sweep/seed_1/vx_p0300.csv --settle-seconds 2
```

重新汇总全部 81 次结果（先解压 sweep 归档）：

```bash
python ../../../legged_gym/legged_gym/scripts/summarize_velocity_sweep.py sweep
```

使用相同 checkpoint 重新运行仿真：从仓库的 `legged_gym` 目录执行。

```bash
conda activate physhsi_carrybox
python legged_gym/scripts/sweep_velocity_tracking.py   --teacher_checkpoint logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt   --student_checkpoint logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt   --output_dir logs/velocity_tracking_eval/model8000_sweep_reproduction   --seeds 1 2 3
```

更多参数见[评估使用说明](../../../docs/velocity_tracking_evaluation.md)。验证覆盖指令路由、原单指令行为回归、统计窗口、失败帧、多环境重置、缺失测量和不同存活时长下的等权统计。
