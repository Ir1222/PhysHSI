# Refined gentle turns and static carrying references

Branch `temporal_pose_amp_v4_reference_refinement` starts at `6b13743d71b605b75569fcce1d04403d9590820d`, verified against the remote V4 branch. This is a fresh V4 training configuration. The 18 historical references retain their hashes. Sixteen new physical clips bring the inventory to 34 native and 34 virtual mirrored timelines. Twenty-seven native sources contribute windows. Seven uncertain legacy sources remain available for inspection with zero sampling mass.

The refined bank puts 90.0% of each turning pool inside **both** the commanded forward-speed and yaw ranges. The original yaw-range fraction was 8.18%. Each static pool now allocates 30% to lowering and 30% to raising. The real GPU verification below tests the data path. The trained 10,000-iteration checkpoint has since completed 105 fixed, mixed and sequence trials. [Policy results and figures](../evaluation/temporal_pose_amp_v4_reference_refined/model_10000/README.md)

A subsequent matched evaluation covers 288 first episodes per checkpoint, including seven stationary heights, 32 speed–yaw combinations and full-range lowering and raising. [V3 versus refined V4 results, figures and replay commands](../evaluation/temporal_pose_amp_v4_reference_refined/paired_10000/README.md)

## Coverage and sampling

Durations below are the union of eligible intervals on each physical clip, counting overlapping windows and their mirrors once. Distinct adaptations from the same take share one source family. Captured seconds measure retained intervals on source recordings. Synthesized seconds include fixed poses and the adapted height trajectories. The left and right turning pools share the same physical time.

| Pool | V4 → refined windows | Refined source families / clips / mirrored timelines in pool | Captured / synthesized seconds | Weighted 5th–95th percentile vx (m/s) | Signed yaw (rad/s) |
|---|---:|---:|---:|---:|---:|
| STATIC_LOW | 496 → 978 | 4 / 5 / 5 | 1.96 / 7.00 | −0.015 to 0.009 | −0.004 to 0.004 |
| STATIC_MID | 776 → 1,538 | 6 / 7 / 7 | 4.80 / 9.48 | −0.031 to 0.024 | −0.019 to 0.019 |
| STATIC_HIGH | 320 → 1,146 | 6 / 6 / 6 | 1.03 / 9.66 | −0.046 to 0.023 | −0.023 to 0.023 |
| FORWARD | 384 → 222 | 5 / 5 / 5 | 4.79 / 0 | 0.632 to 0.861 | −0.111 to 0.111 |
| SLOW_FORWARD | 132 → 108 | 1 / 1 / 1 | 1.57 / 0 | 0.148 to 0.238 | −0.110 to 0.110 |
| BACKWARD | 84 → 50 | 2 / 2 / 2 | 0.91 / 0 | −0.479 to −0.410 | −0.112 to 0.112 |
| LEFT_TURN | 110 → 2,134 | 8 / 9 / 4 | 37.04 / 0 | 0.463 to 0.903 | 0.137 to 1.183 |
| RIGHT_TURN | 110 → 2,134 | 8 / 9 / 5 | 37.04 / 0 | 0.463 to 0.903 | −1.183 to −0.137 |

| Absolute yaw magnitude (rad/s) | Original mass per turn pool | Refined mass per turn pool | Refined starts per sign |
|---|---:|---:|---:|
| [0.10, 0.25) | 0% | 25% | 420 |
| [0.25, 0.50) | 7.27% | 35% | 819 |
| [0.50, 0.70] | 0.91% | 30% | 785 |
| Above 0.70 | 91.82% | 10% | 110 |

Weighted mean absolute yaw fell from 1.477 to 0.462 rad/s. Refined percentiles P05/P25/P50/P75/P95 are 0.137/0.250/0.432/0.562/1.183 rad/s. Per-source probabilities in each turn pool are B12 11.56%, B9 9.96%, B13 14.59%, S0 normal 9.73%, S1 gentle 7.26%, S1 normal 9.04%, S5 slow 12.13%, S8 slow 9.73%, and u4 slow 15.99%. Native windows have 45.73% of the left and 54.27% of the right mass. Every reflected counterpart has exactly the same probability.

The eight pools are still selected by the valid executed policy conditions. Within a turning pool the sampler divides each yaw stratum among independent donors, then clips and window starts, accounting for quality and support. Source contribution saturates at 0.55 seconds of starts. A band with fewer than 1.5 effective source families gets a reduced quota. Static pools use four within-pool classes, with 10% repeated poses, 30% variable holds, 30% lowering and 30% raising. A changing-height window needs at least 3.5 mm of displacement, 0.007 m/s mean speed and consistent direction. Repeated-pose mass in the original LOW/MID/HIGH bank was 84.4%/73.5%/25.0% under this same definition. The old fixed low and mid clips now account for 6.2% and 5.0% of their pools. The old height cycle supplies 42.6%/40.4%/45.5%.

Every pool’s source and family weights, velocity components, signed yaw, pelvis height, geometry, quality distribution and source durations are available in the comparison. The coverage report includes the joint vx–yaw histograms and each clip's reflection and rejection measurements. Per-clip PNGs show measured trajectories and admitted windows. [Before and after](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/before_after.json) · [Full coverage](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/coverage.json) · [Distribution plot](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/refined_distributions.png) · [Coverage heatmaps](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/coverage.png) · [Source / carrying / mirrored poses](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/source_carry_mirror.jpg)

## Walking donors

Local B10 and B13 changed heading by +53.77° in 4.20 s and −34.61° in 4.25 s. B10 had only 0.68 s meeting the preliminary screen. B13 provided a continuous right arc at the start. Existing B9 and B12 changed heading by +97.65° and −111.77° and still contribute sharper turns.

The external walking and squat donors come from **HOLD, RAI Institute and Boston Dynamics**, revision `f80b04d384d4ec8922c88deada878c88597a3cf9`, released under Creative Commons Attribution 4.0 International. Derived references use cropped, converted G1 poses, calibrated carrying geometry, and the adaptations described below. The published G1 walking files store SI positions, named joints, wxyz orientation and timestamps at about 134.17 Hz. Their sole body label `base` uses the torso convention. The decoder inverts the G1 URDF waist chain and derives the pelvis. Teleop files have explicit pelvis, base and torso poses, providing an independent check within 0.22 µm and 0.98 µrad. An additional MuJoCo test uses arbitrary global orientations and nonzero waist angles. Floor alignment applies one constant vertical offset estimated from the planted soles of the full take. [HOLD](https://github.com/rai-opensource/hold/tree/f80b04d384d4ec8922c88deada878c88597a3cf9) · [G1 schema](https://github.com/rai-opensource/hold/blob/f80b04d384d4ec8922c88deada878c88597a3cf9/docs/g1.md) · [License](https://github.com/rai-opensource/hold/blob/f80b04d384d4ec8922c88deada878c88597a3cf9/LICENSE)

| Accepted source filename | Original frame interval [start, end) | Carrying reference basename |
|---|---:|---|
| B13_-_walk_turn_right_(45)_stageii.pt | 0–135 | rf_turn_B13 |
| S0_normal_walk_0.h5 | 4059–4549 | rf_turn_S0_normal |
| S1_slow_walk_1.h5 | 6642–7567 | rf_turn_S1_slow_gentle |
| S1_slow_walk_1.h5 | 9352–10237 | rf_turn_S1_slow_normal |
| S5_slow_walk_0.h5 | 4562–6306 | rf_turn_S5_slow_arc |
| S8_slow_walk.h5 | 10553–11022 | rf_turn_S8_slow_gentle |
| u4_slow_walk.h5 | 3106–3636 | rf_turn_u4_slow |

S5 supplies 13 continuous seconds of clockwise walking. All seven clips retain the donor root and leg motion on the donor clock, resampled to 60 Hz by linear interpolation and shortest-path quaternion SLERP. The exporter transplants the calibrated waist/arm configuration, reconstructs the box, recomputes FK and velocities, and verifies the result against the donor and independent FK. The sampler reflects each result once using the existing sagittal joint and box mapping.

The screen also examined `u4_normal_walk.h5` (47.70–51.10 s failed the candidate joint speed/step audit), `s13_normal_walk_000.h5` (primarily backward), `s11_normal_walk_000.h5` and `s11_slow_walk_000.h5` (primarily lateral), and `S6_normal_walk.h5` (short forward matches among changes in direction). The selected G1 files provided six new independent turning takes, so additional BVH retargeting and other external datasets were unnecessary. [Candidate decisions, clocks and hashes](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/turn_donor_screen.json) · [Full donor paths](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/turn_donor_paths.png)

## Height donors and support

Static height uses pelvis Z above the ground and the original four bin edges from the YAML. All 12 bracketing frames must stay in the same bin. Actual indexed LOW, MID and HIGH height ranges are respectively 0.68577–0.70844, 0.71202–0.75740 and 0.76419–0.78577 m. Transition windows that straddle boundaries stay out. Every static pool has high-tier geometry. Its weighted P95 combined robot/box CoM projection is at least 4.79 cm inside its measured support polygon.

- The unchanged `r1_height_cycle.pt` has a measured peak vertical speed of 0.046867 m/s, below the 0.05 m/s scheduler limit. Velocity at joins is below 0.000009 m/s. It keeps the waist and pelvis orientation fixed. The original low and mid holds remain available.
- The HOLD teleop donors `squating_000.h5` [49,64) and `squatting_001.h5` [363,379) supplied shallow lowering and raising priors, including waist and torso variation. The full unloaded squats reached approximately 0.47–0.52 m. The shallow adaptation uses planted-foot constrained IK, the combined robot/box CoM, the calibrated grasp and quintic height timing capped at 0.042 m/s. The resulting support margin is 4.79–6.67 cm, with foot constraint residuals below 2.6 µm. These are kinematic references.
- Five real free-box excerpts retain the measured root, joints, box pose, forces, contact and action ownership in compact evidence files. The physical states of the historical V1 Student (env 0, steps [636,706)) and V3 static envs 1 [720,810) and 6 [620,710) supply three measured references. A Teacher after pickup (env 1, [520,590)) and a low V3 hold (env 4, [1264,1364)) supplied stable roots and legs. Both source grasps maintained bilateral contact with different hand placements. Their derived clips transplant the calibrated upper body and have `physics: not_run`. The low V3 source sustained 0.701–0.709 m for 1.98 s.
- Two historical high holds, `hold_carrywith1.pt` and `hold_carrywith2.pt`, had distinct joint configurations at about 0.777 and 0.764 m. Their transplants retain both lower-body postures with calibrated grips. The seven raw legacy entries retain their historical identity and unknown box-size caveat. `carrywith2` already has a V4 backward transplant, `carrywith1` would duplicate forward coverage, `carrywith3` has a brief pivot and a joint jump, and both pickup holds stand above the configured ceiling.
- The OmniRetarget screen covered 312 original robot-object takes at revision `135259130158f1cb1799e4ab9b6566c938285fc9`. Eight showed a sustained, elevated stationary interval. Checking the source large-box mesh found two with both hands within 15 mm throughout. The largest vertical excursion across all eight was 2.75 cm. No additional Omni motion entered this bank. [OmniRetarget source](https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset/tree/135259130158f1cb1799e4ab9b6566c938285fc9)

Native PD probes of the original low/mid/cycle and their historical baseline failed. The three directly recorded excerpts carry evidence of free-box support on the original simulation trajectories. The mirrors, transplants and complete lowered-to-raised IK trajectories have no learned-policy execution validation. [Height feasibility and source records](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/height_selection_and_feasibility.json) · [Height trajectories](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/height_review.png) · [Historical recovery](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/historical_recovery.json) · [Omni screening](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/omni_height_screen.json) · [Historical PD probes](../evaluation/temporal_pose_amp_v4_command_aware/reference_audit/free_box_probes.json)

## Classification and geometry screening

Expert windows contain ten 54D frames at 0.02 s spacing. A separate 1.5 s context estimates sustained unwrapped heading and XY ground-course rate. Ankle gait frequency helps remove periodic pelvis oscillation. Turning needs forward speed 0.4–1.0 m/s, lateral speed within ±0.18 m/s, absolute heading rate ≥0.10 rad/s, signed course rate ≥0.075 rad/s in the same direction, and course/yaw ratio 0.35–2.8. Require ≥0.95 s of context and at least 0.30 s of consecutive matching starts. The new straight criterion uses ≤0.09 rad/s and a consistent ground course. Existing straight membership retains the original V4 one-second yaw estimate only where the new orientation and path checks agree with straight travel. Sparse slow walks also use deviation from a fitted line. The gap between straight and turning criteria, unsupported velocities, and discontinuities can all yield ambiguous windows.

Both reflected partners must pass the same hard checks. A median grip score below 0.10, a wrong-side hand, a gap over 25 mm (P95 over 15 mm), or penetration over 12 mm (P95 over 6 mm) excludes a window. Other hard limits include joint position excess over 0.02 rad, joint speed above 1.25 times its limit, non-hand body/box penetration over 10 mm, non-sole ground penetration over 10 mm, and sole depth over 45 mm. Nonfinite input, invalid rotations, incorrect mappings and broken mirror identities stop the build. The original all-frame −3/+4 mm and score ≥0.5 diagnostic is retained. Recorded successful grips typically give gaps around 1 mm. The refined thresholds allow brief geometry variation in motion priors and provide no independent evidence of contact forces.

Accepted quality tiers have weights 0.35, 0.70 and 1.0. Good quality uses 10 mm gap, 5 mm overlap, median score ≥0.35 and at most 17% outlier frames, plus sole-depth and sliding limits. High quality also meets historical strict geometry. Of 4,217 classified, in-scope native starts, 4,188 meet historical strict geometry and 4,155 pass the refined hard screen. With mirrors included, the bank has 8,310 eligible and 6,556 excluded starts. Excluded starts represent 44.1% of this expanded inventory. The new body and ground checks can exclude windows even when strict hand geometry passes.

Turning hand separation stays near 1 mm and 94.7% of its sampling mass passes historical strict geometry. Only 1.34% is graded good overall. The remainder is graded usable, predominantly due to inherited foot-ground artifacts. The slip diagnostic includes **any** material point within 15 mm of the floor across successive frames, including a swinging foot near toe-off. The weighted median of window P95 speeds is 2.58 m/s by that conservative proxy. On the full S0 and S1 takes, the slower ankle during forward travel has a median horizontal speed of 0.022 and 0.021 m/s respectively. The worst accepted turning sole depth is 43.8 mm. These diagnostics limit confidence in exact foot contacts. Walking speed and yaw coverage are marginal distributions, and some combinations remain sparse. The new hard limits and course veto removed historical straight starts, including 31.8% of the old forward sampling mass that failed hard geometry. Slow forward still relies on one donor and backward on less than a second of indexed source time.

## Rebuild and inspect

Run from the repository root. Training and bank rebuilds use the checked-in payloads. The external cache is needed to regenerate donors and render the raw-source column. The HDF5 reader runs in a separate environment.

```bash
source /home/han/miniconda3/etc/profile.d/conda.sh
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
cfg=legged_gym/resources/config/temporal_pose_amp_v4_reference_refined.yaml
cache=../PhysHSI-data-cache
hdf=/home/han/miniconda3/envs/isaaclab/bin/python

# On a cold cache, fetch metadata and just the twelve HDF5 payloads inspected.
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/rai-opensource/hold.git "$cache/HOLD"
GIT_LFS_SKIP_SMUDGE=1 git -C "$cache/HOLD" checkout f80b04d384d4ec8922c88deada878c88597a3cf9
walks=(S0_normal_walk_0 S1_slow_walk_1 s13_normal_walk_000 s11_normal_walk_000 S6_normal_walk
       u4_normal_walk u4_slow_walk S8_slow_walk S5_slow_walk_0 s11_slow_walk_000)
files=(data/g1/teleop/squating_000.h5 data/g1/teleop/squatting_001.h5)
for take in "${walks[@]}"; do files+=("data/g1/locomotion/walk/$take.h5"); done
include=$(IFS=,; echo "${files[*]}")
git -C "$cache/HOLD" lfs pull --include="$include" --exclude=""
python tools/carry_reference/fetch_omni.py --cache "$cache/omni" --height-geometry

python tools/carry_reference/refine_turns.py --hold-cache "$cache/HOLD" --hdf-python "$hdf" --export
python tools/carry_reference/refine_heights.py all --cache "$cache" --h5-python "$hdf"
python tools/carry_reference/refine_legacy.py
python tools/carry_reference/configure_refined.py
python tools/carry_reference/command_windows.py --config "$cfg"
python tools/carry_reference/inspect_v4_pairs.py --config "$cfg" --hold-cache "$cache/HOLD" --hdf-python "$hdf"
```

Render any listed basename together with its virtual mirror. The following loop covers all new clips. Videos go to `/tmp/physhsi_v4_refined_replay/` or `V4_VIDEO_DIR`.

```bash
for clip in rf_turn_B13 rf_turn_S0_normal rf_turn_S1_slow_gentle rf_turn_S1_slow_normal \
            rf_turn_S5_slow_arc rf_turn_S8_slow_gentle rf_turn_u4_slow \
            ref_hold_carrywith1_grasp ref_hold_carrywith2_grasp rf_height_hold_lower \
            rf_height_hold_raise rf_static_historical rf_static_teacher rf_static_v3_1 \
            rf_static_v3_6 rf_static_v3_low; do
  ./tools/temporal_pose_amp_v4_refined.sh reference "$clip"
done
```

## Training and verification

Start a **fresh** run with `./tools/temporal_pose_amp_v4_refined.sh train`. The command below is its expansion after the environment setup above. The run has its own log directory. Prior V4 checkpoints continue to use their historical expert identities.

```bash
python legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py \
  --temporal_pose_amp_v4_command_aware \
  --teacher_checkpoint legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --student_init_checkpoint legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v3_decoupled_grasp_7ddccd3_seed1/model_10000.pt \
  --amp_expert_config legged_gym/resources/config/temporal_pose_amp_v4_reference_refined.yaml \
  --num_envs 4096 --steps_per_env 100 --max_iterations 20000 --seed 1 --headless \
  --run_name temporal_pose_amp_v4_reference_refined_seed1 \
  --log_dir legged_gym/logs/vel_track_pose_amp/temporal_pose_amp_v4_reference_refined_seed1
```

```bash
./tools/temporal_pose_amp_v4_refined.sh smoke
V4_CHECKPOINT=experiments/temporal_pose_amp_v4_reference_refined/smoke4096/model_2.pt \
  ./tools/temporal_pose_amp_v4_refined.sh viewer-fixed
# After formal training the wrapper defaults to the refined run's model_20000.pt.
./tools/temporal_pose_amp_v4_refined.sh viewer-mixed

PYTHONPATH=tests python -m unittest -v test_refined_expert_bank test_reference_refined_pools \
  test_refined_height_references test_refined_hold_frames test_command_aware test_temporal_pose_amp \
  test_height_command test_decoupled_grasp test_vel_track_pose_amp test_height_tracking_evaluation \
  test_velocity_sweep test_velocity_tracking_analysis test_carry_reference_extension
```

All 90 focused regression and reference tests passed. Independent rebuilds reproduced all 16 new motion files and their sidecars, the refined YAML, bank, manifest and trajectories byte-for-byte. The historical V4 outputs also reproduced with their original hashes. The RTX 4090 D smoke used 4,096 environments × 100 steps × two iterations. It completed two PPO updates, 40 discriminator minibatches with sample-by-sample matched conditions, and 203,453 valid Student windows including 294 terminal windows. Observed peak GPU usage was 14,435 MiB. Largest differences from the migrated V3 Actor at initialization were 9.54e−7 (height active) and 1.43e−6 (inactive). The checkpoint reloaded in the graphical viewer for 750 steps in two environments, including two handoffs and 911 Student steps. The S5 source-pair video was rendered at 1600×600 for 13 seconds. These runs exercised the frozen Teacher, 741D Actor, 129D Critic, 549D discriminator and finite gradients with the usual free-box physics. [Machine-readable validation](../evaluation/temporal_pose_amp_v4_reference_refined/validation.json) · [Refined expert manifest](../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/manifest.json)
