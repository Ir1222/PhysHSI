"""Build the delivery report from executed audit/loader/physics evidence."""
import csv
import json
import platform
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from common import *


def main():
    template=json.loads((REPORT/'grasp_template.json').read_text())
    manifest=json.loads((REPORT/'manifest.json').read_text())
    clips=manifest['clips'];passed=[m for m in clips if m['file'] not in manifest['excluded']]
    scan=json.loads((REPORT/'omni_screening.json').read_text())
    weights=json.loads((REPORT/'sampling_distribution.json').read_text())
    baseline=json.loads((REPORT/'physics_baseline_pd.json').read_text())
    old=json.loads((REPORT/'carrywith2_heading_statistics.json').read_text())
    review_path=REPORT/'omni_review_decisions.json'
    review=json.loads(review_path.read_text()) if review_path.exists() else None
    cache=ROOT.parent/'PhysHSI-data-cache/omni'
    shutil.copyfile(cache/'download_manifest.json',REPORT/'omni_download_manifest.json')
    assets={str(URDF.relative_to(ROOT)):sha(URDF)}
    for mesh in ET.parse(URDF).getroot().iter('mesh'):
        path=(URDF.parent/mesh.get('filename')).resolve()
        assets[str(path.relative_to(ROOT))]=sha(path)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tests={}
    for name in ['tests_extension','tests_full','tests_original_commit','tests_extension_after_omni_review']:
        if not (REPORT/(name+'.log')).exists():continue
        text=(REPORT/(name+'.log')).read_text()
        tests[name]=dict(summary=re.findall(r'Ran \d+ tests[^\n]*|^OK$|FAILED \([^\n]*',text,re.M),sha256=sha(REPORT/(name+'.log')))
    provenance=dict(repository='https://github.com/Ir1222/PhysHSI/tree/pose_amp_vel',branch='pose_amp_vel',commit=commit,
        remote_branch_confirmed_sha='68f10c0a8da08009073a8c42d0d35a8b0b45d0a2',
        initial_untracked=['torch','yaw_left.csv'],agents_md='No applicable AGENTS.md in repository or ancestor directories',
        python=platform.python_version(),executable=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
        mujoco=mujoco.__version__,asset_sha256=assets,tests=tests,
        tool_sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'tools/carry_reference').glob('*.py'))},
        official_converter=dict(url='https://github.com/amazon-far/holosoma/blob/ca5bb100a8e5fff5a938925e79cd12eedfbfb89c/src/holosoma_retargeting/holosoma_retargeting/data_conversion/convert_data_format_mj.py',
            last_file_change_commit='ca5bb100a8e5fff5a938925e79cd12eedfbfb89c',cached_source_sha256=sha(cache/'convert_data_format_mj.py')))
    write_json(REPORT/'provenance.json',provenance)
    captured=list(csv.DictReader((REPORT/'template_rollout_with_mass.csv').open()))
    frame=template['source_frame'];window=captured[frame-26:frame+25]
    source_evidence=dict(source_frame=frame,csv_step=frame-1,
        window_csv_steps=[int(window[0]['step']),int(window[-1]['step'])],window_duration_s=len(window)*.02,
        bilateral_contact_fraction=float(np.mean([all(json.loads(row['hand_contact'])) for row in window])),
        reset_count=sum(row['robot_reset'].lower()=='true' for row in window),
        student_fraction=float(np.mean([int(row['executed_phase'])==1 for row in window])),
        min_hand_forces_n=np.min([json.loads(row['hand_force']) for row in window],axis=0).tolist(),
        box_clearance_min_m=min(float(row['box_clearance']) for row in window),
        source='Existing frozen policies, free PhysX box; geometric contact audited separately')
    write_json(REPORT/'template_physics_evidence.json',source_evidence)
    columns=['file','source','source_frames','category','duration_s','vx_min','vx_max','vy_min','vy_max',
             'yaw_rate_min','yaw_rate_max','turn_deg','height_min','height_max','kinematics','physics','included']
    rows=[]
    for m in clips:
        s=m['statistics'];rows.append(dict(file=m['file'],source=m['source'],source_frames=str(m['source_frames']),category=m['category'],
            duration_s=s['duration_s'],vx_min=s['vx_m_s']['min'],vx_max=s['vx_m_s']['max'],
            vy_min=s['vy_m_s']['min'],vy_max=s['vy_m_s']['max'],yaw_rate_min=s['yaw_rad_s']['min'],yaw_rate_max=s['yaw_rad_s']['max'],
            turn_deg=s['heading_turn_deg'],height_min=s['pelvis_ground_height_m'][0],height_max=s['pelvis_ground_height_m'][1],
            kinematics=m['kinematics'],physics=m['physics'],included=m in passed))
    with (REPORT/'clips.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    lines=[
        '# 第一轮持箱参考扩充：实测交付报告', '',
        f'基线：`pose_amp_vel` / `{commit}`。本地与远端分支 HEAD 一致。未发现适用的 AGENTS.md。保留原有未跟踪 `torch`、`yaw_left.csv`。', '',
        f"实际导出 {len(clips)} 个候选，其中 {len(passed)} 个通过运动学验收并进入当前可选配置：本地 {sum(m['group']=='local' for m in passed)} 条、Omni {sum(m['group']=='omni' for m in passed)} 条、静止高度 {sum(m['group']=='height' for m in passed)} 条。{len(manifest['excluded'])} 个未选入的候选保留诊断；其中既有运动学失败，也有视觉复核撤下或被新版本替代的数据。所有新增 clip 的物理状态为 `not_run` / `physics_unverified`。", '',
        '未启动 Student 长训练；未修改 actor/critic/discriminator、command 维度、奖励、Teacher 行为或默认训练配置。Torch/CUDA 未安装或替换。', '',
        '## 实际产物', '',
        '- [工具及完整复现命令](../../tools/carry_reference/README.md)',
        '- [逐条 CSV，含 vx/vy/yaw rate 的完整范围](clips.csv)',
        '- [数据与元信息](../../legged_gym/resources/dataset/dataset_carrybox/carry_reference_round1/)',
        '- [Moving 扩充 + 原 HOLD](../../legged_gym/resources/config/carrybox_pose_amp_r1_expanded.yaml)',
        '- [上述配置 + 高度 HOLD](../../legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml)',
        '- [FK 回放页面](replays/index.html)；[B3](replays/r1_loco_B3_grasp.mp4)、[修订慢走](replays/r1_omni_slow_walk_1_reviewed.mp4)、[修订后退](replays/r1_omni_backward_1_reviewed.mp4)、[高度轨迹](replays/r1_height_cycle.mp4)',
        '- [已撤出训练的原地右转诊断回放](replays/r1_omni_aug_turn_in_place_right_1.mp4)',
        '- [逐帧运动学验收](kinematic_audit.json)、[采样分布](sampling_distribution.json)、[来源与环境](provenance.json)', '',
        '## 逐条清单', '',
        '速度单位 m/s，yaw rate 单位 rad/s；高度为 pelvis 相对 z=0 地面的世界 Z。表中状态来自实际执行，完整统计见每条同名 JSON。', '',
        '| 文件 | 来源/类别 | 时长 s | vx 范围 | vy 范围 | yaw rate 范围 | 高度 m | 运动学 | 物理 | 当前训练 |',
        '|---|---|---:|---|---|---|---|---|---|---|']
    for r in rows:
        source=Path(r['source']).name+(' [官方增强，非独立示范]' if 'omni_aug_' in r['file'] else '')
        lines.append(f"| {r['file']} | {source} / {r['category']} | {r['duration_s']:.2f} | {r['vx_min']:.3f}～{r['vx_max']:.3f} | {r['vy_min']:.3f}～{r['vy_max']:.3f} | {r['yaw_rate_min']:.3f}～{r['yaw_rate_max']:.3f} | {r['height_min']:.4f}～{r['height_max']:.4f} | {r['kinematics']} | {r['physics']} | {'是' if r['included'] else '否'} |")
    if review:
        lines += ['', '## 视觉复核后的 Omni 修订（当前有效）', '',
            '慢走改为 `r1_omni_slow_walk_1_reviewed.pt`：源帧 [18,129)，2.50→3.667 s。后退改为 `r1_omni_backward_1_reviewed.pt`：源帧 [93,153)，1.50→1.967 s；补入前段真实后退，删除原弯腰尾段 [153,166)。后退 pelvis pitch 最大值从 35.185° 降到 1.831°。原文件均保留。', '',
            '原地右转 pelvis pitch 49.794–58.581°，视觉复核认为不适合正常持箱姿态，已撤出两份训练 YAML。其历史运动学几何通过状态保留；几何通过不代表动作风格适合训练目标。当前没有合格的原地右转专家。', '',
            '修订片段均从连续原始帧重新导出 FK、箱体与速度，没有循环、降速、倒放或人为拉平 root。两条新片段均逐帧运动学验收通过，physics 仍为 not_run。此前按用户授权接受的 donor 自碰撞/足底滑移仍在各片段 audit 中披露。', '',
            '明确的筛选调整：慢走平滑 yaw 上限从 0.35 调至 0.50 rad/s，允许轻微转向；后退从绝对 |vy|≤0.08 m/s 改为 |vy|≤0.5|vx|，允许一定侧向漂移但以后退为主。两段 pelvis tilt 最大约 13.04°/13.65°，低于新增 20° 上限；每腿至少两次膝屈曲峰。阈值与实测通过比例见 [复核记录](omni_review_decisions.json)。', '',
            '当前单帧 Pose AMP 先按 YAML 权重抽 clip，再在该 clip 内均匀抽连续帧坐标；时长不是 clip 抽样概率的乘数。短片段可能限制姿态覆盖、使个别异常姿态被反复采样，但不因缺少长时序而直接失效。复制或减速增加秒数不等于增加姿态覆盖。未进行训练消融，不能宣称延长已提高 Student 效果。', '',
            '实际调用 PoseAMPMotionLib，对修订前后各抽 131072 个 Moving 样本；在相同随机种子/权重下，将内存中的合法 clip 长度减半，抽出的 clip IDs 完全一致。见 [实际采样试验](omni_review_sampling.json)。', '',
            '初轮 YAML、manifest、报告及 loader 记录保存在 [before_omni_review](before_omni_review/)；当前选择以新 manifest 和两份 YAML 为准。']
    lines += ['', '## 抓握模板与高度', '',
        f"模板来自实际冻结 Teacher→Student 自由箱体站立回放 `{template['source']}` 第 {template['source_frame']} 帧（CSV step {template['source_frame']-1}），不是仅凭 hold_synthetic 声称物理有效。箱体尺寸 {template['box_size_m']} m，质量 {template['box_mass_kg']:.6f} kg。", '',
        '保留三轴 waist、14 个 arm/wrist 关节、完整 T_pelvis_box、左右 rubber_hand 和 palm 的 T_box_hand、实际碰撞网格接触面/点集及朝向。双手位于箱体相对的 ±Y 面，网格间隙约 0.91/1.01 mm。实际近箱接触曲面法向对齐均值约 0.94/0.93，面积约 1.92/2.30 cm²，见 [掌面几何审计](grasp_contact_geometry_audit.json)。箱体随 pelvis 完整 SE(3) 变换，不要求世界水平，不修改 waist。', '',
        '[模板文件](grasp_template.json)、[候选筛查](template_candidates.json)、[成功来源回放状态](template_rollout_with_mass.states.npz)、[来源控制/检查点元信息](template_rollout_with_mass.metadata.json)、[所选帧前后接触证据](template_physics_evidence.json)。这是来源抓握的观测证据，不是所有新姿态的物理证据。', '',
        '高度目标全部达到：h0=0.785773 m，h1=0.735773 m，h2=0.685773 m。中位/低位 HOLD 各 2 s；连续轨迹 10.5 s，h0→h1→h2→h1→h0，每段 2 s 五次时间曲线，层级间停留 0.5 s。每个 60 FPS 时刻都运行受限腿部 IK，以相邻解 warm-start；双脚完整世界位姿、pelvis 朝向和抓握固定。', '',
        '高度轨迹足端位置最大误差约 0.000000172 m，推断足底滑移 p95 约 0.0000127 m/s，足底最低约 -0.00000546 m。含箱总质心最差仍在支撑区域内约 0.0794 m。此静态几何检查不是承重/动力学验证。详见 [height_ik.json](height_ik.json)。', '',
        '## 原数据对比与有限修正', '',
        '按用户后续授权，允许原 donor 已有且未明显加重的接触误差。绝对误差仍完整报告：附加穿透容差 2 mm、附加推断滑移 p95 容差 0.02 m/s；自碰撞按同名 link 对比较。高度参考不使用此豁免。关节范围数值容差为 0.005 rad（约 0.286°）。', '',
        '| 文件 | 新足底最低 m | donor 足底最低 m | 新滑移 p95 m/s | donor 滑移 p95 m/s | 接受的原有问题 |',
        '|---|---:|---:|---:|---:|---|']
    for m in passed:
        a=m['audit'];b=a['donor_baseline'];mtr=a['metrics']
        if b:
            lines.append(f"| {m['file']} | {mtr['sole_min_z_m']:.6f} | {b['sole_min_z_m']:.6f} | {mtr['stance_slip_p95_m_s']:.4f} | {b['stance_slip_p95_m_s']:.4f} | {', '.join(x['check'] for x in a['accepted_inherited_artifacts'])} |")
    repaired=next(m for m in clips if m['file']=='r1_loco_B9_grasp_repaired.pt')['repair']
    lines += ['',
        f"B9 原候选 left_ankle_roll 超限 0.007196 rad，高于数值容差；保留失败版本，另导出 `_repaired`。受限腿部 IK 的最大关节改动 {repaired['max_joint_change_rad']:.9f} rad，最大足端位置误差 {max(x['position_error_m'] for x in repaired['per_frame_errors']):.9f} m，root/waist/arms 均不变。", '',
        '足底滑移由接近地面的同一网格材料点估算，没有真实接触标签；原 donor 穿地会使这一启发式偏大。接受“与原始一致”不代表绝对足底质量良好。B3 全帧最低足底约 -7.82 cm，已明确保留而未用 root 移位掩盖。', '',
        'B9/B12 是边走边转：实际净转角分别约 +97.6° / -111.8°，不作为原地转向。B1/B2 使用速度阈值 0.08 m/s、21 帧平滑、24 帧起停余量裁剪；精确半开帧区间见元数据。', '',
        f"原 carrywith2 已有后退：heading vx 均值 {old['vx_m_s']['mean']:.3f} m/s，范围 {old['vx_m_s']['min']:.3f}～{old['vx_m_s']['max']:.3f} m/s，vx<-0.05 的帧占比 {old['backward_fraction_vx_lt_minus_0p05']:.1%}。新 Omni 后退来自不同原始示范，未倒放原数据。", '',
        '## Omni 获取与筛选', '',
        f"[官方数据](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset)，revision `{scan['dataset_revision']}`。robot-object.zip SHA-256 `93001f298aec587cd2b0a79aa5553d264cf2148e5397d4aa4bb767a9d58041b3`；原始包和解压文件位于 `{cache}`，不纳入 git。", '',
        f"实际扫描 {scan['original_files_scanned']} 条 `_original.npz`。未将 `_rot_`/`_trans_` 增强算作独立示范，未做全局旋转冒充横移、倒放或调速。官方 qpos 为 root[wxyz,xyz] + 29 joints + object[wxyz,xyz]；从固定 revision 的 G1 URDF 核对全部关节名。按文件 fps 读取，位置/关节线性重采样，旋转 SLERP 到 60 FPS。只采用 Omni root+legs。", '',
        '筛选参数（最终实际使用；前两次更严格筛选的 JSON 也保留）：', '',
        '```json', json.dumps(scan['thresholds'],indent=2), '```', '',
        '额外验收要求 slow_walk 至少 2.5 s；1.5 s 的第二条慢走被拒绝。候选必须每腿至少两次膝屈曲峰，避免单帧速度尖峰和仅起停片段。平滑仅用于筛选统计，导出轨迹不经调速。原始未平滑速度完整保留在清单中；慢走并不代表瞬时 vy/yaw 为零。', '',
        '初轮历史筛选：扫描全部 1826 条 robot-object 文件，曾得到一条几何通过的官方增强原地右转 sub10_largebox_079_rot_0.npz：1.5 s，净转角 -30.705°，pelvis 平面路径长 0.1663 m；其腿部相对母示范最大变化 0.07505 rad。但视觉复核发现持续大幅弯腰，现已撤下。当前选用的 Omni 只有修订慢走和后退两条独立原始示范。', '',
        '当前缺口：左右横移、原地左转及原地右转均没有选入配置的合格候选。左横移增强候选累计偏航 18.63° 超过上限 15°，被拒绝。没有用前进转弯、全局旋转、倒放或镜像冒充独立新增覆盖。', '',
        '[全部 1826 条及官方增强候选筛选](omni_screening_augmented.json)。两次筛选共享同一套速度参数；增强样本单独计数。', '',
        '[全部原始文件及候选统计](omni_screening.json)、[下载来源与 hash](omni_download_manifest.json)。', '',
        '## 配置、权重、坐标和实际验收', '',
        '新增显式 schema_version=2；旧配置继续校验固定文件、顺序和精确 5:2:5。新模式要求数据与 sidecar hash、唯一 basename、文件存在、正有限权重、60 FPS、29 关节映射、形状、有限值、单位四元数/符号连续性、运动学通过状态；已知物理失败不能进入配置。motion_root 解析整个 dataset_root 相对路径。', '',
        '当前 Moving 条件内：原 CarryWith 共 66.667%，内部仍为 5:2:5；本地共 20%（B1/B2 各 2.5%，B3/B9/B12 各 5%）；Omni 共 13.333%（修订慢走/后退各约 6.667%）。撤下右转后的份额返回原 CarryWith，没有增加两条短 Omni 的总采样概率。Stand 条件内：不含高度版保留原 HOLD；含高度版原 HOLD 共 70%、三个新高度各 10%。原地左右转当前都没有专家。', '',
        '这些是待训练验证的初始权重。总体 Stand/Moving 比例仍由调用方实际 mode labels 决定，不能把两个条件内比例直接相加。按权重计算的所有类别和高度分布见 sampling_distribution.json。', '',
        'box_pos_local 和 link_position 均存世界坐标轴下相对 root 的位移，由原 loader 再旋转；旧 base_height 重算为 max(root_z-左右 ankle_pitch_z)，pelvis-ground height 单独存储。所有 FK 和速度从最终状态重算，箱底用完整旋转后的最低点，未保留 donor 的旧上肢 FK 字段。', '',
        '旧配置与两份新配置均经真实 PoseAMPMotionLib 加载并各采样 4096 条，输出 (4096,55) 且有限；motion_root 覆盖同样运行。CPU 适配器仅绕过 simulator 包初始化，未替换 MotionLib 或四元数数学。见 [loader_audit.json](loader_audit.json)、[loader_audit_override.json](loader_audit_override.json)。', '',
        '原生 registry 验收见 [registry_load.json](registry_load.json)：创建真实环境、真实 runner、真实专家后采样，训练/采集更新为零。', '',
        '视觉复核后重新运行扩展测试 8/8 通过，见 tests_extension_after_omni_review.log。初轮全量 135 项曾有 8 个 failure 子结果及 2 个 error；在未改动原 commit 的 /tmp 副本跑 127 项复现相同失败，本次未重复全量检查。旧配置 identity 保持原字段集合，新增溯源字段仅写入 v2，避免破坏旧 checkpoint 的完整 identity 比较。', '',
        '实际只读核对现有 model_8000 checkpoint，在原生环境控制周期 0.019999999552965164 s 下，旧配置 expert identity 除 checkout 路径外完全一致，见 [legacy_checkpoint_identity.json](legacy_checkpoint_identity.json)。原始 25 个受跟踪数据/配置文件逐一与 Git 对象核对均未改变，见 [preservation_check.json](preservation_check.json)。', '',
        '## 物理验收边界', '',
        'Isaac Gym / PhysX / GPU 可用，已运行冻结策略的自由箱体成功来源回放，以及原 HOLD 的 3 秒原生关节 PD 基线。PD 测试初始化后只写力矩，基座/箱体自由，无焊接、外力托箱、逐帧 root/object 写入或训练。', '',
        f"PD 原 HOLD 结果 failed：双手近箱接触比例 {baseline['metrics']['bilateral_contact_fraction']:.4f}，箱底最低 {baseline['metrics']['min_box_bottom_m']:.4f} m，base 最低 {baseline['metrics']['min_base_z_m']:.4f} m，最大手箱相对位移 {baseline['metrics']['max_hand_slip_m']:.4f} m，力矩达到限幅 {baseline['metrics']['max_torque_limit_ratio']:.1f}。", '',
        '因此该 PD 尚不具备基线执行能力，不能作为新参考的合格物理验收控制器。现有 Student 控制 velocity，不跟踪指定 reference pose/height。新增 clip 没有冒称物理通过，全部 physics:not_run。提供 [physics_probe.py](../../tools/carry_reference/physics_probe.py) 和 [实际基线证据/全部参数](physics_baseline_pd.json) 供后续接入合格 tracker。接触诊断使用 net hand force+几何邻近，不是隔离出的手箱接触对力。', '',
        '## 后续仍需完成', '',
        '取得左右横移/原地换步转向的独立示范；用能稳定执行原 HOLD 的参考跟踪控制器检验新增 free-box 抓握与升降承重；检查原 donor 的绝对足底质量是否影响训练；再单独进行 velocity/height 控制训练与消融。低位行走未做组合扩增。', '',
        '**当前单帧 Pose AMP 不学习动作播放顺序、步频或停留时间。新增数据提供参考姿态覆盖；本轮数据处理完成不等于 Student 已经学会新的 velocity/height 控制。**', '']
    native_path = REPORT/'native_reference_headless.json'
    viewer_path = REPORT/'native_reference_viewer.json'
    if native_path.exists() and viewer_path.exists():
        native = json.loads(native_path.read_text())
        viewer = json.loads(viewer_path.read_text())
        lines += ['## 原生 reference motion 窗口回放（后续补充）', '',
            '`play.py --task carrybox --play_dataset` 已新增 `--reference_motion` 参数；不指定该参数时保留原入口。', '',
            '```bash', 'cd /home/han/pyx/PhysHSI-carrybox/legged_gym',
            'python legged_gym/scripts/play.py --task carrybox --play_dataset --reference_motion round1',
            'python legged_gym/scripts/play.py --task carrybox --play_dataset --reference_motion r1_height_cycle.pt', '```', '',
            f'`round1` 依次播放当前选入配置的 {len(passed)} 条新参考，也可用逗号分隔文件名。Space 暂停、N 下一条、F 跟随相机、Esc 退出；`--reference_speed 0.5` 为半速观看，不改数据。详见 [工具说明](../../tools/carry_reference/README.md)。', '',
            f"实际无窗口检查 {len(native['clips'])} 条、{sum(c['frames'] for c in native['clips'])} 帧；逐帧核对 Isaac Gym 回读的全身 link 位姿、箱体位姿和独立 URDF FK。另实际打开 viewer 完整播放 {len(viewer['clips'])} 条代表动作共 {sum(c['frames'] for c in viewer['clips'])} 帧并保存截图。", '',
            '[全部帧验证](native_reference_headless.json)、[窗口回放验证](native_reference_viewer.json)、[修订后退实际窗口截图](replays/native_backward_reviewed.png)。', '',
            '使用当前训练 URDF 的 visual meshes、模板箱体尺寸和完整 box_quat，直接显示保存的 root 世界高度。未加载策略或 checkpoint。场景初始化 1 步之后，播放循环只写 root/joint pose 并渲染，simulation_steps=0；这是运动学回放，不是自由箱体动力学验证，所有新增 clip 的 physics 状态仍为 not_run。', '']
    (REPORT/'README.md').write_text('\n'.join(lines))
    print('report',REPORT/'README.md')


if __name__=='__main__':
    import sys
    main()
