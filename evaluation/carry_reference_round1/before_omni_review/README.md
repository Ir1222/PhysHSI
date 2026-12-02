# 第一轮持箱参考扩充：实测交付报告

基线：`pose_amp_vel` / `68f10c0a8da08009073a8c42d0d35a8b0b45d0a2`。本地与远端分支 HEAD 一致。未发现适用的 AGENTS.md。保留原有未跟踪 `torch`、`yaw_left.csv`。

实际导出 14 个候选，其中 11 个通过运动学验收并进入可选配置：本地 5 条（B9 使用修正版）、Omni 3 条（2 条原始 + 1 条官方增强）、静止高度 3 条。3 个失败候选保留诊断并排除。所有新增 clip 的物理状态为 `not_run` / `physics_unverified`。

未启动 Student 长训练；未修改 actor/critic/discriminator、command 维度、奖励、Teacher 行为或默认训练配置。Torch/CUDA 未安装或替换。

## 实际产物

- [工具及完整复现命令](../../tools/carry_reference/README.md)
- [逐条 CSV，含 vx/vy/yaw rate 的完整范围](clips.csv)
- [数据与元信息](../../legged_gym/resources/dataset/dataset_carrybox/carry_reference_round1/)
- [Moving 扩充 + 原 HOLD](../../legged_gym/resources/config/carrybox_pose_amp_r1_expanded.yaml)
- [上述配置 + 高度 HOLD](../../legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml)
- [FK 回放页面](replays/index.html)；[B3](replays/r1_loco_B3_grasp.mp4)、[Omni 慢走](replays/r1_omni_slow_walk_1.mp4)、[高度轨迹](replays/r1_height_cycle.mp4)
- [Omni 官方增强原地右转 FK 回放](replays/r1_omni_aug_turn_in_place_right_1.mp4)
- [逐帧运动学验收](kinematic_audit.json)、[采样分布](sampling_distribution.json)、[来源与环境](provenance.json)

## 逐条清单

速度单位 m/s，yaw rate 单位 rad/s；高度为 pelvis 相对 z=0 地面的世界 Z。表中状态来自实际执行，完整统计见每条同名 JSON。

| 文件 | 来源/类别 | 时长 s | vx 范围 | vy 范围 | yaw rate 范围 | 高度 m | 运动学 | 物理 |
|---|---|---:|---|---|---|---|---|---|
| r1_height_cycle.pt | template_rollout_with_mass.states.npz / height_cycle | 10.50 | -0.000～0.000 | -0.000～0.000 | 0.000～0.000 | 0.6858～0.7858 | passed | not_run |
| r1_hold_low.pt | template_rollout_with_mass.states.npz / hold_low | 2.00 | 0.000～0.000 | -0.000～0.000 | 0.000～0.000 | 0.6858～0.6858 | passed | not_run |
| r1_hold_mid.pt | template_rollout_with_mass.states.npz / hold_mid | 2.00 | -0.000～0.000 | 0.000～0.000 | 0.000～0.000 | 0.7358～0.7358 | passed | not_run |
| r1_loco_B12_grasp.pt | B12_-_walk_turn_right_(90)_stageii.pt / walk_turn_right | 4.37 | 0.560～1.118 | -0.266～0.422 | -3.284～0.969 | 0.6846～0.7671 | passed | not_run |
| r1_loco_B1_grasp.pt | B1_-_stand_to_walk_stageii.pt / forward_start_stop | 5.28 | 0.001～0.899 | -0.162～0.213 | -0.868～1.091 | 0.7181～0.7732 | passed | not_run |
| r1_loco_B2_grasp.pt | B2_-_walk_to_stand_t2_stageii.pt / forward_start_stop | 4.78 | 0.002～1.035 | -0.209～0.334 | -1.149～1.145 | 0.7332～0.7795 | passed | not_run |
| r1_loco_B3_grasp.pt | B3_-_walk1_stageii.pt / forward_walk | 7.58 | 0.573～1.108 | -0.200～0.365 | -1.524～1.255 | 0.6927～0.7908 | passed | not_run |
| r1_loco_B9_grasp.pt | B9_-_walk_turn_left_(90)_stageii.pt / walk_turn_left | 3.55 | 0.441～1.110 | -0.276～0.278 | -1.221～3.620 | 0.7302～0.7865 | failed | not_run |
| r1_loco_B9_grasp_repaired.pt | B9_-_walk_turn_left_(90)_stageii.pt / walk_turn_left | 3.55 | 0.441～1.110 | -0.276～0.278 | -1.221～3.620 | 0.7302～0.7865 | passed | not_run |
| r1_omni_aug_lateral_left_1.pt | sub12_largebox_065_rot_1.npz [官方增强，非独立示范] / lateral_left | 1.50 | -0.332～0.257 | -0.386～0.526 | -1.424～3.113 | 0.6775～0.7155 | failed | not_run |
| r1_omni_aug_turn_in_place_right_1.pt | sub10_largebox_079_rot_0.npz [官方增强，非独立示范] / turn_in_place_right | 1.50 | -0.207～0.191 | -0.187～0.159 | -3.652～0.232 | 0.6819～0.6968 | passed | not_run |
| r1_omni_backward_1.pt | sub12_largebox_073_original.npz / backward | 1.50 | -0.653～-0.102 | -0.211～0.265 | -0.774～1.154 | 0.7307～0.7873 | passed | not_run |
| r1_omni_slow_walk_1.pt | sub12_largebox_034_original.npz / slow_walk | 2.50 | -0.041～0.435 | -0.224～0.193 | -1.018～1.371 | 0.7682～0.7937 | passed | not_run |
| r1_omni_slow_walk_2.pt | sub3_largebox_027_original.npz / slow_walk | 1.50 | 0.024～0.330 | -0.199～0.185 | -0.993～1.114 | 0.7630～0.7822 | failed | not_run |

## 抓握模板与高度

模板来自实际冻结 Teacher→Student 自由箱体站立回放 `evaluation/carry_reference_round1/template_rollout_with_mass.states.npz` 第 755 帧（CSV step 754），不是仅凭 hold_synthetic 声称物理有效。箱体尺寸 [0.33000001311302185, 0.27000001072883606, 0.32500001788139343] m，质量 0.934347 kg。

保留三轴 waist、14 个 arm/wrist 关节、完整 T_pelvis_box、左右 rubber_hand 和 palm 的 T_box_hand、实际碰撞网格接触面/点集及朝向。双手位于箱体相对的 ±Y 面，网格间隙约 0.91/1.01 mm。实际近箱接触曲面法向对齐均值约 0.94/0.93，面积约 1.92/2.30 cm²，见 [掌面几何审计](grasp_contact_geometry_audit.json)。箱体随 pelvis 完整 SE(3) 变换，不要求世界水平，不修改 waist。

[模板文件](grasp_template.json)、[候选筛查](template_candidates.json)、[成功来源回放状态](template_rollout_with_mass.states.npz)、[来源控制/检查点元信息](template_rollout_with_mass.metadata.json)、[所选帧前后接触证据](template_physics_evidence.json)。这是来源抓握的观测证据，不是所有新姿态的物理证据。

高度目标全部达到：h0=0.785773 m，h1=0.735773 m，h2=0.685773 m。中位/低位 HOLD 各 2 s；连续轨迹 10.5 s，h0→h1→h2→h1→h0，每段 2 s 五次时间曲线，层级间停留 0.5 s。每个 60 FPS 时刻都运行受限腿部 IK，以相邻解 warm-start；双脚完整世界位姿、pelvis 朝向和抓握固定。

高度轨迹足端位置最大误差约 0.000000172 m，推断足底滑移 p95 约 0.0000127 m/s，足底最低约 -0.00000546 m。含箱总质心最差仍在支撑区域内约 0.0794 m。此静态几何检查不是承重/动力学验证。详见 [height_ik.json](height_ik.json)。

## 原数据对比与有限修正

按用户后续授权，允许原 donor 已有且未明显加重的接触误差。绝对误差仍完整报告：附加穿透容差 2 mm、附加推断滑移 p95 容差 0.02 m/s；自碰撞按同名 link 对比较。高度参考不使用此豁免。关节范围数值容差为 0.005 rad（约 0.286°）。

| 文件 | 新足底最低 m | donor 足底最低 m | 新滑移 p95 m/s | donor 滑移 p95 m/s | 接受的原有问题 |
|---|---:|---:|---:|---:|---|
| r1_loco_B12_grasp.pt | -0.082268 | -0.082268 | 3.0764 | 3.0764 | foot_penetration, foot_slip |
| r1_loco_B1_grasp.pt | -0.053647 | -0.053647 | 2.4053 | 2.4053 | foot_penetration, foot_slip |
| r1_loco_B2_grasp.pt | -0.029609 | -0.029609 | 2.5923 | 2.5923 | foot_penetration, foot_slip |
| r1_loco_B3_grasp.pt | -0.078218 | -0.078218 | 2.9976 | 2.9976 | foot_penetration, foot_slip |
| r1_loco_B9_grasp_repaired.pt | -0.043787 | -0.043785 | 2.8872 | 2.8872 | foot_penetration, foot_slip |
| r1_omni_aug_turn_in_place_right_1.pt | -0.001674 | -0.001674 | 0.5091 | 0.5091 | foot_slip |
| r1_omni_backward_1.pt | -0.001905 | -0.001905 | 1.6253 | 1.6253 | foot_slip |
| r1_omni_slow_walk_1.pt | -0.001670 | -0.001670 | 0.7232 | 0.7232 | robot_self_collision, foot_slip |

B9 原候选 left_ankle_roll 超限 0.007196 rad，高于数值容差；保留失败版本，另导出 `_repaired`。受限腿部 IK 的最大关节改动 0.007196149 rad，最大足端位置误差 0.000111836 m，root/waist/arms 均不变。

足底滑移由接近地面的同一网格材料点估算，没有真实接触标签；原 donor 穿地会使这一启发式偏大。接受“与原始一致”不代表绝对足底质量良好。B3 全帧最低足底约 -7.82 cm，已明确保留而未用 root 移位掩盖。

B9/B12 是边走边转：实际净转角分别约 +97.6° / -111.8°，不作为原地转向。B1/B2 使用速度阈值 0.08 m/s、21 帧平滑、24 帧起停余量裁剪；精确半开帧区间见元数据。

原 carrywith2 已有后退：heading vx 均值 -0.359 m/s，范围 -0.768～0.023 m/s，vx<-0.05 的帧占比 88.1%。新 Omni 后退来自不同原始示范，未倒放原数据。

## Omni 获取与筛选

[官方数据](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset)，revision `135259130158f1cb1799e4ab9b6566c938285fc9`。robot-object.zip SHA-256 `93001f298aec587cd2b0a79aa5553d264cf2148e5397d4aa4bb767a9d58041b3`；原始包和解压文件位于 `/home/han/pyx/PhysHSI-data-cache/omni`，不纳入 git。

实际扫描 312 条 `_original.npz`。未将 `_rot_`/`_trans_` 增强算作独立示范，未做全局旋转冒充横移、倒放或调速。官方 qpos 为 root[wxyz,xyz] + 29 joints + object[wxyz,xyz]；从固定 revision 的 G1 URDF 核对全部关节名。按文件 fps 读取，位置/关节线性重采样，旋转 SLERP 到 60 FPS。只采用 Omni root+legs。

筛选参数（最终实际使用；前两次更严格筛选的 JSON 也保留）：

```json
{
  "min_duration_s": 1.5,
  "max_duration_s": 6.0,
  "window_step_s": 0.1,
  "fraction": 0.8,
  "lateral_min": 0.08,
  "lateral_vx_max": 0.15,
  "lateral_dominance": 1.5,
  "yaw_leak_max": 0.35,
  "turn_rate_min": 0.12,
  "turn_speed_p90_max": 0.12,
  "turn_path_max": 0.5,
  "turn_displacement_max": 0.25,
  "turn_angle_min_deg": 30.0,
  "slow_vx_min": 0.08,
  "slow_vx_max": 0.35,
  "slow_vy_max": 0.08,
  "backward_vx_min": 0.08,
  "min_knee_peaks": 2,
  "knee_prominence": 0.03,
  "smooth_sigma_s": 0.2,
  "max_bad_run_s": 0.4
}
```

额外验收要求 slow_walk 至少 2.5 s；1.5 s 的第二条慢走被拒绝。候选必须每腿至少两次膝屈曲峰，避免单帧速度尖峰和仅起停片段。平滑仅用于筛选统计，导出轨迹不经调速。原始未平滑速度完整保留在清单中；慢走并不代表瞬时 vy/yaw 为零。

原始示范完成：持续慢走 1 条、额外后退 1 条。另补充扫描全部 1826 条 robot-object 文件，得到并验收通过 1 条官方增强原地右转 sub10_largebox_079_rot_0.npz：1.5 s，净转角 -30.705°，pelvis 平面路径长 0.1663 m。所选区间腿部相对母示范最大变化 0.07505 rad，不能解释为仅做全局刚性旋转；仍明确标为 augmentation=true / independent_demonstration=false。

缺口：右横移、原地左转没有合格候选；左横移增强候选虽通过平滑速度筛选，但累计偏航 18.63° 超过额外验收上限 15°，已拒绝，不能宣称纯横移覆盖完成。原地右转仍缺独立原始示范。未把前进转弯冒充原地转向，也未镜像或倒放。

[全部 1826 条及官方增强候选筛选](omni_screening_augmented.json)。两次筛选共享同一套速度参数；增强样本单独计数。

[全部原始文件及候选统计](omni_screening.json)、[下载来源与 hash](omni_download_manifest.json)。

## 配置、权重、坐标和实际验收

新增显式 schema_version=2；旧配置继续校验固定文件、顺序和精确 5:2:5。新模式要求数据与 sidecar hash、唯一 basename、文件存在、正有限权重、60 FPS、29 关节映射、形状、有限值、单位四元数/符号连续性、运动学通过状态；已知物理失败不能进入配置。motion_root 解析整个 dataset_root 相对路径。

Moving 条件内：原三条共 60%，比例 25:10:25；本地共 20%（B1/B2 各 2.5%，B3/B9/B12 各 5%）；Omni 共 20%（慢走/后退/增强原地右转各约 6.667%）。Stand 条件内：不含高度版保留原 HOLD；含高度版原 HOLD 共 70%、三个新高度各 10%。本地左右边走边转各 5%；额外原地右转 6.667%、原地左转 0%，缺项导致方向覆盖不对称，未用伪造样本补齐。文件数不会自动改变类别预算。

这些是待训练验证的初始权重。总体 Stand/Moving 比例仍由调用方实际 mode labels 决定，不能把两个条件内比例直接相加。按权重计算的所有类别和高度分布见 sampling_distribution.json。

box_pos_local 和 link_position 均存世界坐标轴下相对 root 的位移，由原 loader 再旋转；旧 base_height 重算为 max(root_z-左右 ankle_pitch_z)，pelvis-ground height 单独存储。所有 FK 和速度从最终状态重算，箱底用完整旋转后的最低点，未保留 donor 的旧上肢 FK 字段。

旧配置与两份新配置均经真实 PoseAMPMotionLib 加载并各采样 4096 条，输出 (4096,55) 且有限；motion_root 覆盖同样运行。CPU 适配器仅绕过 simulator 包初始化，未替换 MotionLib 或四元数数学。见 [loader_audit.json](loader_audit.json)、[loader_audit_override.json](loader_audit_override.json)。

原生 registry 验收见 [registry_load.json](registry_load.json)：创建真实环境、真实 runner、真实专家后采样，训练/采集更新为零。

新增扩展测试 8/8 通过。全量 135 项有 8 个 failure 子结果及 2 个 error；在未改动原 commit 的 /tmp 副本跑 127 项复现相同失败。2 个 error 是 Python 3.8 下旧测试的 Tuple=tuple 类型注解适配；failure 来自既有 scope2 奖励快照回归。未为本轮改动训练奖励或测试快照。旧配置 identity 保持原字段集合，新增溯源字段仅写入 v2，避免破坏旧 checkpoint 的完整 identity 比较。

实际只读核对现有 model_8000 checkpoint，在原生环境控制周期 0.019999999552965164 s 下，旧配置 expert identity 除 checkout 路径外完全一致，见 [legacy_checkpoint_identity.json](legacy_checkpoint_identity.json)。原始 25 个受跟踪数据/配置文件逐一与 Git 对象核对均未改变，见 [preservation_check.json](preservation_check.json)。

## 物理验收边界

Isaac Gym / PhysX / GPU 可用，已运行冻结策略的自由箱体成功来源回放，以及原 HOLD 的 3 秒原生关节 PD 基线。PD 测试初始化后只写力矩，基座/箱体自由，无焊接、外力托箱、逐帧 root/object 写入或训练。

PD 原 HOLD 结果 failed：双手近箱接触比例 0.0017，箱底最低 -0.0009 m，base 最低 0.2015 m，最大手箱相对位移 0.6648 m，力矩达到限幅 1.0。

因此该 PD 尚不具备基线执行能力，不能作为新参考的合格物理验收控制器。现有 Student 控制 velocity，不跟踪指定 reference pose/height。新增 clip 没有冒称物理通过，全部 physics:not_run。提供 [physics_probe.py](../../tools/carry_reference/physics_probe.py) 和 [实际基线证据/全部参数](physics_baseline_pd.json) 供后续接入合格 tracker。接触诊断使用 net hand force+几何邻近，不是隔离出的手箱接触对力。

## 后续仍需完成

取得左右横移/原地换步转向的独立示范；用能稳定执行原 HOLD 的参考跟踪控制器检验新增 free-box 抓握与升降承重；检查原 donor 的绝对足底质量是否影响训练；再单独进行 velocity/height 控制训练与消融。低位行走未做组合扩增。

**当前单帧 Pose AMP 不学习动作播放顺序、步频或停留时间。新增数据提供参考姿态覆盖；本轮数据处理完成不等于 Student 已经学会新的 velocity/height 控制。**

## 原生 reference motion 窗口回放（后续补充）

`play.py --task carrybox --play_dataset` 已新增 `--reference_motion` 参数；不指定该参数时保留原入口。

```bash
cd /home/han/pyx/PhysHSI-carrybox/legged_gym
python legged_gym/scripts/play.py --task carrybox --play_dataset --reference_motion round1
python legged_gym/scripts/play.py --task carrybox --play_dataset --reference_motion r1_height_cycle.pt
```

`round1` 依次播放通过验收的 11 条新参考，也可用逗号分隔的文件名指定播放列表。Space 暂停、N 下一条、F 切换跟随相机、Esc 退出；`--reference_speed 0.5` 为半速观看，不改数据。完整环境和验证命令见 [工具说明](../../tools/carry_reference/README.md)。

实际无窗口检查 11 条、2745 帧；逐帧核对 Isaac Gym 回读的全身 link 位姿、箱体位姿和独立 URDF FK。另实际打开 viewer 完整播放 B3、Omni 慢走和高度轨迹共 1238 帧并保存截图。

[全部帧验证](native_reference_headless.json)、[窗口回放验证](native_reference_viewer.json)、[实际窗口截图](replays/native_loco_viewer.png)。

使用当前训练 URDF 的 visual meshes、模板箱体尺寸和完整 box_quat，直接显示保存的 root 世界高度。未加载策略或 checkpoint。场景初始化 1 步之后，播放循环只写 root/joint pose 并渲染，simulation_steps=0；这是运动学回放，不是自由箱体动力学验证，所有新增 clip 的 physics 状态仍为 not_run。
