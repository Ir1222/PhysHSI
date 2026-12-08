# Command-aware temporal pose AMP for G1 carrying

V3 produced a useful carrying gait, but straight walking could accumulate leftward heading drift, right turns had weak response, and lowering the pelvis sometimes destabilized the carry. V4 initializes the Student Actor from V3 and gives the existing motion prior an applied-command condition. The original frozen Teacher handles approach and pickup through the existing handoff. The Student controls the same 29 joints, in the same simulator, with a freely moving box and the calibrated bilateral grasp.

The implementation branch is `temporal_pose_amp_v4_command_aware`. Its verified local and upstream V3 starting commit is `f725fc36e0316bd8e954e6bb058e6c0248f981f9`. Implementation verification includes real PPO updates, graphical playback, free-box probes and a paired single-seed evaluation. Formal 20,000-iteration V4 training and performance acceptance remain pending.

## Reference preparation

The V4 configuration identifies the 17 original V3 clips by historical SHA-256. One additional backward reference uses the recorded pelvis trajectory and 12 leg joints of `carryWith/carrywith2.pt` with the round-one calibrated waist, arms and box transform. It passed the existing round-one kinematic audit. Its JSON records donor, frame interval, FPS, conversion and geometry. Each of the 18 source motions has a virtual mirror. The index contains all 36 clip timelines. Original capture FPS is reported when metadata supplies it. All training exports play at 60 Hz. [V4 configuration](../legged_gym/resources/config/temporal_pose_amp_v4_command_aware.yaml) · [Reference manifest](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/manifest.json)

World and local polar coordinates use the sagittal reflection `S = diag(1,-1,1)`. Angular velocities use `-S`. Both robot and box orientations use `S R S` with proper rotations and xyzw quaternions. Left and right exchange names. Joint position and velocity signs come from the partner joint's reflected axial vector in the actual G1 URDF. Waist yaw and roll reverse, and waist pitch keeps its sign. FK regenerates both sets of hands, ankles, head, box-relative observations and base height. Chronology, height and forward speed are preserved, while lateral velocity and yaw reverse. Box contact checks use the same box-local face convention and handoff-selected local-Z half-turn as the runtime soft grasp. Legacy clips without recorded box rotation use the inherited root-heading reconstruction and historical nominal box dimensions. Their original box dimensions cannot be recovered from these files.

Per-frame and per-source checks cover double reflection, proper rotations, joint position and speed limits, FK endpoint exchange, hand mesh separation, grasp score and velocity signs. Double reflection recovered positions and joints exactly. Reflected hands agreed within 11 µm and feet within 1e-14 m. The URDF has a 30 µm lateral fixed head offset, which produces a predictable 60 µm residual under reflection. The audit checks its magnitude separately. The seven legacy CarryWith/hold sources failed the paired calibrated-grasp requirement and contribute zero training weight. Two synthetic holds also exceeded the maximum command height. Native recordings and derived poses can carry foot sliding and ground penetration. The added backward donor reaches about 5.2 cm sole penetration and 1.92 m/s stance slip at its 95th percentile. B12 reaches 8.2 cm penetration over the source clip. [Per-source maximum and mean errors, geometry and physics status](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/coverage.json) · [Original and mirrored poses](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/pose_pairs.jpg)

### Window classification and coverage

The discriminator sees ten frames at 0.02 s intervals, spanning 0.18 s. Each candidate starts at an integer source frame. Ten poses are interpolated 1.2 source frames apart within the same clip. Classification uses up to one second of surrounding motion, truncated at clip boundaries. A linear fit to unwrapped heading estimates sustained signed yaw. The average heading-frame velocity and the change of ground-track direction help distinguish actual turns from pelvis sway.

| Condition | Measured expert requirements |
|---|---|
| STATIC | Planar speed ≤0.055 m/s and absolute fitted yaw ≤0.12 rad/s. All 12 bracketing pelvis heights stay within one admissible bin. |
| FORWARD | vx ≥0.4 m/s, absolute fitted yaw ≤0.12 rad/s |
| SLOW_FORWARD | 0.1 ≤ vx <0.4 m/s, absolute fitted yaw ≤0.12 rad/s |
| BACKWARD | vx ≤−0.1 m/s, absolute fitted yaw ≤0.12 rad/s |
| LEFT_TURN / RIGHT_TURN | vx ≥0.4 m/s, absolute fitted yaw ≥0.25 rad/s, same-signed heading slopes in both context halves and same-signed course rate ≥0.25 rad/s in magnitude |

Moving windows must also have |vy| ≤0.18 m/s. Static bins use pelvis height above ground. Their four edges in metres are `[0.6857728600502014, 0.7107728600502014, 0.7607728600502014, 0.7857728600502014]`. Interior boundaries belong to the upper bin. There is a 1e-6 tolerance at the two exterior endpoints for float32 measurements. AMP base height is a different measurement, the vertical separation of the root and lower foot endpoint. Both quantities are present in the inspection data.

Both partners must pass geometry checks throughout the window. Mesh-to-box signed gaps must lie in [−3, +4] mm, soft grasp must score at least 0.5, and joint position and velocity excess must stay within numerical tolerance. Out of 8,010 enumerated windows, 2,412 passed classification and geometry and 5,598 remained excluded. For example, B9 supplies both sustained turning and straight segments, while only 23 original windows of the reviewed backward clip passed as straight backward. The pool IDs and time series retain excluded intervals as −1.

| Pool | Original + mirrored clips | Windows | Covered seconds¹ | Observed vx (m/s) or static height (m) | Scheduler target mass |
|---|---:|---:|---:|---|---:|
| STATIC LOW | 2 + 2 | 496 | 8.92 | 0.686–0.706 m | Shared² |
| STATIC MID | 2 + 2 | 776 | 13.91 | 0.715–0.756 m | Shared² |
| STATIC HIGH | 1 + 1 | 320 | 5.99 | 0.765–0.786 m | Shared² |
| FORWARD | 5 + 5 | 384 | 15.22 | 0.460–0.908 m/s | 15% |
| SLOW_FORWARD | 2 + 2 | 132 | 3.83 | 0.147–0.399 m/s | 10% |
| BACKWARD | 2 + 2 | 84 | 2.71 | −0.551 to −0.408 m/s | 20% |
| LEFT_TURN | 1 + 1 | 110 | 2.29 | 0.598–0.799 m/s | 12.5% |
| RIGHT_TURN | 1 + 1 | 110 | 2.29 | 0.598–0.799 m/s | 12.5% |

¹ Union of the accepted time intervals summed across contributing source/side timelines. Mirroring adds no independent recording time.

² Hold and height adjustment each have a 15% scheduler probability. Their applied heights determine the actual static-bin frequencies.

Expert pool frequencies exactly follow the observed valid policy minibatch. Within a pool, each start initially receives its source's relative weight divided by twice its source's total enumerated starts. The eligible starts are renormalized. Each turn pool assigns half its mass to native geometry and half to reflected geometry. The paired left/right window probabilities agree under reflection. The JSON lists each contributor's conditional mass, measured vx, vy, yaw, height, grasp, and binned mass inside the requested command range. Match counts are logged for the actual discriminator draws. [Per-pool vx–yaw heatmaps](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/coverage.png) · [Reflected turns, straight yaw and static height](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/symmetry.png)

The two turn magnitudes cover 0.408–2.029 rad/s. Their sampling-weighted means are +1.477 and −1.477 rad/s, well above the scheduler's maximum turn magnitude of 0.7 rad/s. Gentle turns around 0.1–0.4, forward speeds near 1.2, and shallow backward speeds near −0.1 lack representative windows. The high static bin relies entirely on the height cycle. The low and middle pools obtain about 82% and 69% of their conditional weight from their single repeated holds. The cycle contributes varying poses in both bins. These limitations matter when interpreting a coarse style prior at the edges of the command range.

### Height feasibility

The height cycle, low hold and middle hold have combined robot–box CoM projections inside their support polygons with minimum margins of about 79, 103 and 97 mm respectively. Sole penetration was below 0.01 mm, and joint positions passed their limits. In 11-second Isaac Gym probes, native joint-target PD reached its torque limit, maintained zero sustained bilateral contact and lost the free box in all three trials. The historical PD reference baseline also failed. Root and box were initialized once and evolved dynamically under gravity without external support. These results leave stable learned execution of the reference postures unverified. The original `physics: not_run` source metadata is retained alongside the new failed probe reports. [Free-box results](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/free_box_probes.json)

## Student and discriminator contracts

The first 540 discriminator inputs are ten chronological 54D pose projections using `tuple(range(48)) + tuple(range(54,60))` on each 60D inherited frame. In order, each pose contains root-relative height, 29 joint angles, five body positions in pelvis coordinates, box position in pelvis coordinates, and six heading-invariant rotation components. Root linear and angular velocity are masked. The final nine inputs are six behavior indicators in the order STATIC, FORWARD, SLOW_FORWARD, BACKWARD, LEFT_TURN, RIGHT_TURN and three LOW, MID, HIGH indicators. Moving samples use zero height indicators. A supported static sample has one active height indicator. One shared 549D discriminator uses the original architecture, least-squares loss, reward mapping and disabled normalizer.

The environment snapshots the executed mode, velocity and height before physics. Its post-physics pose is labelled from that action's applied command. Applied zero height disables height control during locomotion. Signed yaw with appropriate forward velocity selects a turn. Zero-yaw straight commands use the scheduler's vx ranges, with 0.4 in FORWARD. Sideways commands, unsupported speed/yaw combinations and out-of-domain modes have no expert label. A right-turn command retains RIGHT_TURN even if the pelvis turns left. The sampler draws one indexed expert for each policy row on GPU and appends its exact nine condition values. An empty required pool or a changed source hash fails initialization.

The temporal counter starts with the first Student-owned post-step and restarts when a behavior or static bin changes. The tenth consecutive compatible frame becomes eligible. A valid terminal window uses the pre-reset terminal pose, then the counter is cleared. Handoff, Teacher and episode histories remain isolated. A change of condition has no effect on physical reset or PPO/task ownership. Invalid windows receive zero AMP bonus and zero discriminator exposure. Varying commands within the same pool maintain eligibility. The original least-squares penalty uses `0.1 × 5 × mean(||∂D/∂motion||²)` on expert rows. Taking the first 540 components of the input gradient holds the nine categorical inputs fixed for this regularizer.

### Velocity, height and style rewards

| Quantity | V4 |
|---|---|
| Linear and yaw tracking | Weights 3.0 and 4.0. Both squared-error denominators are 0.25. |
| Additional Student yaw penalty | Weight −1.0. Smooth L1 of (world-Z yaw rate − applied yaw)/0.25, multiplied by 2 when absolute applied yaw <0.05 rad/s. |
| Stationary height tracking | Weight 3.0, denominator 0.0025 m². Active in stationary height-control modes. |
| Bilateral contact and calibrated soft grasp | Weight 1.0 each, including box-local Z half-turn equivalence. |
| AMP | Style weight 2.5, gate floor 0.5, 0.02 s reward timestep. |

Measured vx and vy use the pelvis heading frame. Measured yaw uses pelvis angular velocity about world +Z, with positive yaw turning left. Quaternions use xyzw. Actor and Critic receive the same applied velocity in their last original three columns, now `[-6:-3]`. Finite differences of unwrapped heading are informative for upright motion. In the single-seed smoke fixed cases, 1,036 contiguous 0.2 s upright intervals gave a correlation of 0.978 and RMSE of 0.074 rad/s against trapezoidally averaged world-Z angular velocity. Sign agreement was 99.8% for |heading rate| >0.2 rad/s. Euler heading derivatives can differ from world-Z angular velocity when the pelvis rolls or pitches.

Let E_xy, E_yaw and E_h be the squared errors in planar velocity, yaw rate and active pelvis height. The tracking qualities are exp(−E_xy/0.25), exp(−E_yaw/0.25) and exp(−E_h/0.0025). Inactive height uses quality one. The gate is `0.5 + 0.5*q_linear*q_yaw*q_height`. The added bonus is `valid * dt * 2.5 * gate * max(0, 1 - 0.25*(D-1)^2)`. All task and regularization contributions retain their usual timestep scaling and are added independently.

### Height observations and migration

The Student Actor has 741 inputs and the Critic 129. Each appends three values to its original 738 or 126 inputs. The Actor's six-frame history and frozen Teacher's 738D observation retain their original ordering. The new suffix contains active flag, (applied height − center)/scale and (applied height − measured or estimated height)/scale. All three are zero when height control is inactive. Center and scale come from the exact configured endpoints and equal 0.7357728600502014 m and 0.05 m.

The deployable estimator uses the 12 leg encoder angles and pelvis-frame projected gravity from the IMU. FK projects both six-joint chains and their actual ankle-roll collision-sole hulls onto world-down. The more distant sole estimates the support plane on flat ground, including heel/toe offsets. The estimator needs no absolute root translation or simulated contact signal. Foot slip, airborne motion, uneven terrain and simultaneous penetration can bias it. The Critic uses simulator pelvis ground height. Across the 4,096-environment smoke rollout the estimator RMSE was 2.8 mm during hold and 5.2 mm during height adjustment. The command scheduler starts stationary height tracking after the *applied velocity command* reaches zero. At the two observed direct braking-to-lowering onsets in the smoke sequence, measured planar speeds were 0.062 and 0.219 m/s. The humanoid can begin lowering while it is still moving.

Fresh V4 training requires `--student_init_checkpoint` pointing to a trained V3 Student carrying the same frozen Teacher identity. All 738 history columns, the bias, downstream Actor layers and action standard deviations are copied. If the old absolute-height column is W_h, the three new columns receive W_h·center, W_h·scale and zero. This implements old_height = active·center + scale·normalized_command. The Critic, discriminator and optimizer start fresh. Across real rollout inputs the maximum absolute Actor-output differences before learning were 9.54e−7 with active height and 1.44e−6 with inactive height. V4-to-V4 resume uses the existing resume path. The V4 checkpoint records version 6, dimensions, feature ordering, FK estimator, reward and scheduler configuration, mirror map, pool boundaries, manifest and source hashes and Actor migration provenance. Playback infers the contract from the checkpoint.

## Reproduce and run

Run from the repository root on the verified Isaac Gym installation. The executable wrapper activates `physhsi_carrybox`, configures the Conda library path, and uses the two checkpoints verified in this workspace. These commands write kinematic reference videos under `/tmp/physhsi_v4_replay`. Supply any source basename for another pair.

```bash
./tools/temporal_pose_amp_v4.sh reference r1_loco_B12_grasp
./tools/temporal_pose_amp_v4.sh reference r1_height_cycle
```

To rebuild the audit independently and inspect all individual plots, run the following. The existing derived backward reference is committed. Its provenance builder is `tools/carry_reference/prepare_v4_backward.py`.

```bash
source /home/han/miniconda3/etc/profile.d/conda.sh
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
python tools/carry_reference/command_windows.py --output-dir /tmp/physhsi_v4_audit
cmp /tmp/physhsi_v4_audit/windows.npz evaluation/temporal_pose_amp_v4_command_aware/reference_audit/windows.npz
python tools/carry_reference/inspect_v4_pairs.py
```

The formal training command is `./tools/temporal_pose_amp_v4.sh train`. After the environment setup above, its expanded invocation is

```bash
python legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py \
  --temporal_pose_amp_v4_command_aware \
  --teacher_checkpoint legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --student_init_checkpoint legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v3_decoupled_grasp_7ddccd3_seed1/model_10000.pt \
  --amp_expert_config legged_gym/resources/config/temporal_pose_amp_v4_command_aware.yaml \
  --num_envs 4096 --steps_per_env 100 --max_iterations 20000 --seed 1 --headless \
  --run_name temporal_pose_amp_v4_command_aware_seed1 \
  --log_dir legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v4_command_aware_seed1
```

The default checkpoint interval is 500 iterations. The final expected file is `legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v4_command_aware_seed1/model_20000.pt`. The wrapper defaults to this checkpoint. Set `V4_CHECKPOINT` to play or evaluate another V4 checkpoint and `V4_EVAL_DIR` to choose a fresh evaluation destination.

```bash
./tools/temporal_pose_amp_v4.sh viewer-fixed
./tools/temporal_pose_amp_v4.sh viewer-mixed
./tools/temporal_pose_amp_v4.sh fixed v3
./tools/temporal_pose_amp_v4.sh fixed v4
./tools/temporal_pose_amp_v4.sh mixed v3
./tools/temporal_pose_amp_v4.sh mixed v4
./tools/temporal_pose_amp_v4.sh sequence v3
./tools/temporal_pose_amp_v4.sh sequence v4
./tools/temporal_pose_amp_v4.sh analyze
```

The fixed viewer requests vx=0.6, vy=0 and yaw=−0.3. The fixed sweep covers straight 0.3, 0.6, 0.8 and −0.3 m/s, 0.6 m/s at yaw ±0.3 and ±0.5 rad/s, and stationary minimum, center and maximum height. Mixed and sequence modes use 12 environments per seed. Four sequence programs include forward–hold–lower–raise–forward, forward–left–right, forward–right–left, and forward–brake–lower–raise–forward. Stage dwell and rate limiting use the production scheduler. The formal comparison runs seeds 1, 2 and 3 with a 60 s episode cap. Reports retain each first episode, Teacher failures/timeouts, handoff, Student outcomes and steady exposure. A five-second heading-drift or lateral-deviation result requires a continuous steady segment of that length. Short trials still contribute to failure and all-Student metrics. Analysis writes `comparison.json`, `fixed_comparison.csv` and `straight_trajectories.png` under `$V4_EVAL_DIR/comparison` or the default `experiments/temporal_pose_amp_v4_command_aware/acceptance/comparison`.

Training JSONL groups data by executed mode, including target/applied commands, heading-frame velocity, signed yaw response and zero-command drift, Huber penalty, height and estimation errors, validity, condition mix, sampled expert counts, discriminator outputs, three tracking qualities, gate, style bonus, weighted rewards, bilateral contact, grasp errors and termination reasons. Sweep CSV and per-trial JSON retain time series and sample counts.

## Verification and acceptance

To reproduce the focused suite and ordinary 64-environment GPU check after activating the Conda environment above, run

```bash
PYTHONPATH=tests python -m unittest test_command_aware test_temporal_pose_amp test_height_command test_decoupled_grasp test_vel_track_pose_amp test_height_tracking_evaluation test_velocity_sweep test_velocity_tracking_analysis test_carry_reference_extension
python tests/smoke_temporal_pose_amp.py --temporal_pose_amp_v4_command_aware \
  --teacher_checkpoint legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --student_init_checkpoint legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v3_decoupled_grasp_7ddccd3_seed1/model_10000.pt \
  --headless --seed 1 --num_envs 64 --steps_per_env 100 --max_iterations 3 \
  --log_dir experiments/temporal_pose_amp_v4_command_aware/recheck64
```

For a full-size rollout use 4,096 environments, two iterations and a separate log directory. The optional capacity probe additionally accepts `--stress_full_student`. To reproduce the three height probes from the repository root, run

```bash
for clip in r1_height_cycle r1_hold_low r1_hold_mid
do
  python tools/carry_reference/physics_probe.py \
    --clip "legged_gym/resources/dataset/dataset_carrybox/carry_reference_round1/${clip}.pt" \
    --seconds 11 --box-size 0.33000001311302185 0.27000001072883606 0.32500001788139343 \
    --box-mass 0.934346616268158 --output "/tmp/${clip}_free_box.json"
done
```

The 80 focused V4 and V1–V3 regression tests passed. Full Python 3.8 discovery ran 183 tests and reported eight assertion failures in the historical exact-equality reward fixture (seven step subtests and its total), plus two registry harness errors caused by subscripting the built-in tuple in Python 3.8. Both issues reproduced on a clean archive of the starting V3 commit. The original fixture and tolerances are intact.

Real Isaac Gym checks covered 64- and 4,096-environment runs, finite gradients, all command pools, terminal histories, Actor migration, frozen Teacher weights, saving, reloading, graphical fixed playback and headless mixed playback. At full size, 219,095 windows were valid, 290 were valid terminal windows and 21.6% of Student frames were ineligible over the two initial updates. Ineligibility was 24.5% for height adjustment, 17.8% for hold, 66.8% for velocity ramps and 1.3% for forward walking. The 4,096 × 100 natural rollout peaked at 14,725 MiB. A separate capacity check filled every PPO slot with sampled valid Student transitions and peaked at 17,879 MiB on a 24,564 MiB RTX 4090 D. A repeat after integrating executed mode into rollout storage passed with 202,417 valid windows and a 14,357 MiB peak. These are observed peaks for the tested software stack.

The trained V3 and a three-update V4 smoke checkpoint each ran 35 first episodes on one seed. All 35 reached handoff for both policies. Of 11 fixed cases, V3 completed nine and smoke V4 completed six through the horizon. In mixed mode the counts were seven and eight of 12. In sequence mode each completed seven of 12 through the horizon. Ten V3 and eight V4 episodes reached the final program stage. The CSV and plots identify missing steady intervals and actual responses. These smoke checkpoints establish the evaluation interface. Policy-level acceptance requires formal V4 training and paired evaluation of the resulting checkpoint. [Validation results](../evaluation/temporal_pose_amp_v4_command_aware/validation.json) · [Fixed-case comparison](../evaluation/temporal_pose_amp_v4_command_aware/smoke_vs_v3/fixed_comparison.csv) · [Heading and lateral trajectories](../evaluation/temporal_pose_amp_v4_command_aware/smoke_vs_v3/straight_trajectories.png)

Suggested acceptance targets are |mean signed straight yaw| <0.05 rad/s, <10° heading drift over five steady seconds, correct turn sign and representative yaw error <0.15 rad/s, and stationary height RMSE <0.02 m. Evaluate grasp loss, drops, survival and visually reviewed gait alongside tracking. For the exact changed-file inventory, run `git diff --name-status f725fc36e0316bd8e954e6bb058e6c0248f981f9..temporal_pose_amp_v4_command_aware`.

## Changed files

<details>
<summary>Full inventory relative to the verified V3 base</summary>

```text
docs/temporal_pose_amp_v4_command_aware.md
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/carrywith1.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/carrywith2.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/carrywith3.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/coverage.json
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/coverage.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/free_box_probes.json
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/hold_carrywith1.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/hold_carrywith2.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/hold_pickup2.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/hold_pickup3.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/manifest.json
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/pose_pairs.jpg
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_height_cycle.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_hold_low.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_hold_mid.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_loco_B12_grasp.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_loco_B1_grasp.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_loco_B2_grasp.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_loco_B3_grasp.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_loco_B9_grasp_repaired.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_omni_backward_1_reviewed.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/r1_omni_slow_walk_1_reviewed.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/symmetry.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/trajectories.npz
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/v4_backward_grasp.png
evaluation/temporal_pose_amp_v4_command_aware/reference_audit/windows.npz
evaluation/temporal_pose_amp_v4_command_aware/smoke_vs_v3/comparison.json
evaluation/temporal_pose_amp_v4_command_aware/smoke_vs_v3/fixed_comparison.csv
evaluation/temporal_pose_amp_v4_command_aware/smoke_vs_v3/straight_trajectories.png
evaluation/temporal_pose_amp_v4_command_aware/validation.json
legged_gym/legged_gym/command_aware.py
legged_gym/legged_gym/decoupled_command.py
legged_gym/legged_gym/decoupled_metrics.py
legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp.py
legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp_config.py
legged_gym/legged_gym/envs/motionlib/motionlib_pose_amp.py
legged_gym/legged_gym/height_command.py
legged_gym/legged_gym/pelvis_height.py
legged_gym/legged_gym/scripts/analyze_velocity_tracking.py
legged_gym/legged_gym/scripts/compare_command_aware.py
legged_gym/legged_gym/scripts/play_vel_track_pose_amp.py
legged_gym/legged_gym/scripts/sweep_velocity_tracking.py
legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py
legged_gym/legged_gym/utils/helpers.py
legged_gym/legged_gym/utils/task_registry.py
legged_gym/resources/config/temporal_pose_amp_v4_command_aware.yaml
legged_gym/resources/dataset/dataset_carrybox/carry_reference_v4/v4_backward_grasp.json
legged_gym/resources/dataset/dataset_carrybox/carry_reference_v4/v4_backward_grasp.pt
rsl_rl/rsl_rl/algorithms/mixed_handoff_ppo.py
rsl_rl/rsl_rl/modules/amp.py
rsl_rl/rsl_rl/runners/vel_track_pose_amp_on_policy_runner.py
rsl_rl/rsl_rl/storage/vel_track_pose_amp_rollout_storage.py
tests/smoke_temporal_pose_amp.py
tests/test_command_aware.py
tools/carry_reference/command_windows.py
tools/carry_reference/inspect_v4_pairs.py
tools/carry_reference/prepare_v4_backward.py
tools/temporal_pose_amp_v4.sh
```

</details>
