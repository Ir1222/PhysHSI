# PhysHSI reference expansion tools

Run from the repository root with the existing `physhsi_carrybox` environment.
No dependency installation, Torch/CUDA replacement, policy changes, or training
is required. Outputs are isolated under `carry_reference_round1`.

## Native Isaac Gym reference viewer

The familiar `play.py --task carrybox --play_dataset` command now accepts
`--reference_motion`. Omitting this option retains the existing playback path.
The new path loads no policy/checkpoint and uses the training URDF visual meshes,
the recorded template box dimensions, full stored `box_quat`, and unshifted root Z.
It assigns root and joint poses in Isaac Gym and compares all native body poses
with independent URDF FK before displaying them. This is **kinematic reference
replay**, not free-box physics validation. One initialization simulation step
prepares the scene; there are zero simulation steps during reference playback.

```bash
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd /home/han/pyx/PhysHSI-carrybox/legged_gym

# Loop through the 10 currently selected new references (review exclusions apply).
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion round1

# A single clip: loco carry, Omni slow walk, or the squat/stand trajectory.
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion r1_loco_B3_grasp.pt
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion r1_omni_slow_walk_1_reviewed.pt
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion r1_omni_backward_1_reviewed.pt
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion r1_height_cycle.pt

# Reproduce the executed 2,752-frame native scene verification without a window.
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion round1 --headless --reference_cycles 1 \
  --reference_report ../evaluation/carry_reference_round1/native_reference_headless.json

# Windowed validation and screenshot (requires an active display).
python legged_gym/scripts/play.py --task carrybox --play_dataset \
  --reference_motion r1_omni_backward_1_reviewed.pt,r1_omni_slow_walk_1_reviewed.pt,r1_height_cycle.pt,r1_loco_B3_grasp.pt \
  --reference_cycles 1 \
  --reference_report ../evaluation/carry_reference_round1/native_reference_viewer.json \
  --reference_screenshot ../evaluation/carry_reference_round1/replays/native_backward_reviewed.png
```

Keys: **Space** pause/resume, **N** next clip, **F** toggle camera following,
**Esc** quit. Turn camera following off before using the normal viewer mouse
controls. `--reference_speed 0.5` shows half-speed playback; it does not modify
the saved data. `--reference_cycles 1` plays the playlist once; default 0 loops.
Comma-separated basenames or `.pt` paths select a custom playlist. Every selected
file requires its matching generated JSON metadata; explicitly selecting a failed
candidate permits diagnostic viewing and prints its actual acceptance status.

Without a display, open
[`evaluation/carry_reference_round1/replays/index.html`](../../evaluation/carry_reference_round1/replays/index.html)
for the already rendered MP4s. The `visualize.py` commands below regenerate them.

## Omni visual-review revision

`r1_omni_slow_walk_1_reviewed.pt` uses original source frames `[18,129)`:
3.667 seconds, up from 2.5. `r1_omni_backward_1_reviewed.pt` uses `[93,153)`:
1.967 seconds, up from 1.5. It adds earlier real backward steps and removes the
bending tail `[153,166)`. No loops, time scaling, mirroring, root-angle edits,
or fabricated continuation are used. All FK/velocity fields are recomputed.

The right-turn candidate is excluded because its pelvis pitch is about 50–59°.
The original files and metadata remain available for diagnostics. Explicit
selection decisions in `evaluation/carry_reference_round1/omni_review_decisions.json`
prevent `configure.py` from reintroducing superseded/withdrawn candidates.
Geometry acceptance and visual suitability are reported separately.

Reproduce this revision after the initial batch exists, from the repository root:

```bash
export PHYS_REF_PY=/home/han/miniconda3/envs/physhsi_carrybox/bin/python
export PHYS_REF_CACHE=/home/han/pyx/PhysHSI-data-cache/omni
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
$PHYS_REF_PY tools/carry_reference/review_omni.py --cache "$PHYS_REF_CACHE"
$PHYS_REF_PY tools/carry_reference/configure.py
$PHYS_REF_PY tools/carry_reference/review_sampling.py
MUJOCO_GL=egl $PHYS_REF_PY tools/carry_reference/visualize.py
```

Reviewed motion criteria are explicit in each new sidecar: pelvis tilt at most
20°, at least two knee-flexion peaks per leg, 80% qualifying frames, bad runs at
most 0.4 s, 0.2 s velocity smoothing. Slow walk allows smoothed yaw rate up to
0.50 rad/s (previously 0.35). Backward requires `|vy| <= 0.5 |vx|` instead of the
previous absolute `|vy| <= 0.08 m/s`; it remains backward-dominant with some lateral
drift, not a pure straight reverse. Neither change edits the source trajectory.

Current default Moving budgets: legacy 66.667%, local 20%, Omni 13.333%; each
retained Omni clip remains 6.667%. Removed turn mass returns to legacy CarryWith
in its existing 5:2:5 ratio. Explicit CLI budget flags override these defaults.
Stand/height weights are unchanged. The actual single-frame sampler was run for
131,072 Moving samples per before/after config; halving valid clip lengths in
memory with fixed weights/RNG gave identical clip IDs. These are sampling checks,
not evidence of better trained Student performance.

## Data processing and acceptance commands

```bash
export PHYS_REF_PY=/home/han/miniconda3/envs/physhsi_carrybox/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export LD_LIBRARY_PATH=/home/han/miniconda3/envs/physhsi_carrybox/lib:${LD_LIBRARY_PATH:-}
export PHYS_REF_CACHE=/home/han/pyx/PhysHSI-data-cache/omni

# Official pinned robot-object data; raw archive/extraction stays outside git.
$PHYS_REF_PY tools/carry_reference/fetch_omni.py --cache "$PHYS_REF_CACHE"
$PHYS_REF_PY tools/carry_reference/select_omni.py --cache "$PHYS_REF_CACHE" \
  --min-duration-s 1.5 --window-step-s .1 --lateral-vx-max .15 \
  --lateral-dominance 1.5 --yaw-leak-max .35 --fraction .8 \
  --max-bad-run-s .4 --smooth-sigma-s .2 --knee-prominence .03

# Reuse the archived real free-box rollout. To recapture, see below.
$PHYS_REF_PY tools/carry_reference/build.py template
$PHYS_REF_PY tools/carry_reference/contact_geometry.py
$PHYS_REF_PY tools/carry_reference/build.py local --only B3
$PHYS_REF_PY tools/carry_reference/audit.py --only B3
$PHYS_REF_PY tools/carry_reference/configure.py
$PHYS_REF_PY tools/carry_reference/audit.py --load \
  legged_gym/resources/config/carrybox_pose_amp_r1_expanded.yaml

# Full batch; retain the original failed B9 as diagnostic evidence.
$PHYS_REF_PY tools/carry_reference/build.py local
$PHYS_REF_PY tools/carry_reference/build.py omni --cache "$PHYS_REF_CACHE"
$PHYS_REF_PY tools/carry_reference/select_omni.py --cache "$PHYS_REF_CACHE" \
  --min-duration-s 1.5 --window-step-s .1 --lateral-vx-max .15 \
  --lateral-dominance 1.5 --yaw-leak-max .35 --fraction .8 \
  --max-bad-run-s .4 --smooth-sigma-s .2 --knee-prominence .03 \
  --include-source-augmentations \
  --output evaluation/carry_reference_round1/omni_screening_augmented.json
$PHYS_REF_PY tools/carry_reference/build.py omni_augmented --cache "$PHYS_REF_CACHE"
$PHYS_REF_PY tools/carry_reference/build.py heights
$PHYS_REF_PY tools/carry_reference/repair.py \
  legged_gym/resources/dataset/dataset_carrybox/carry_reference_round1/r1_loco_B9_grasp.pt
$PHYS_REF_PY tools/carry_reference/audit.py
$PHYS_REF_PY tools/carry_reference/review_omni.py --cache "$PHYS_REF_CACHE"
$PHYS_REF_PY tools/carry_reference/configure.py --height-budget 30

# Both modes are sampled through the real PoseAMPMotionLib (55D including mode).
$PHYS_REF_PY tools/carry_reference/audit.py --load \
  legged_gym/resources/config/carrybox_hold_carrywith_amp.yaml \
  legged_gym/resources/config/carrybox_pose_amp_r1_expanded.yaml \
  legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml
$PHYS_REF_PY tools/carry_reference/audit.py --load \
  legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml \
  --motion-root legged_gym/resources/dataset/dataset_carrybox

# Native registry and runner initialization, no collect_step/learn/update calls.
$PHYS_REF_PY tools/carry_reference/load_registry.py \
  --config legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml \
  --output evaluation/carry_reference_round1/registry_load.json

MUJOCO_GL=egl $PHYS_REF_PY tools/carry_reference/visualize.py
mkdir -p .test-tmp
$PHYS_REF_PY -m unittest discover -s tests -p test_carry_reference_extension.py -v
$PHYS_REF_PY tools/carry_reference/report.py
```

The existing `train_vel_track_pose_amp.py` CLI already accepts
`--amp_expert_config` and `--amp_motion_root`.
The optional expanded configs use `schema_version: 2`, `dataset_root`, complete
data hashes, adjacent metadata hashes, verified joint names, and unique
basenames. The motion-root override points to the entire dataset root, not just
the generated directory. Version 1 retains the original exact file and weight
contract. No training command is executed by these tools.

`configure.py` includes only kinematically passed files and rejects known physics
failures. It keeps original CarryWith weights internally 5:2:5. Budgets are
conditional on Moving/Stand labels; these YAMLs do not change mode probabilities.
Generated references are physics-unverified unless separately qualified.

To recapture the template with frozen existing policies (20 seconds simulated):

```bash
cd legged_gym
$PHYS_REF_PY ../tools/carry_reference/capture_template.py \
  --teacher_checkpoint logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt \
  --student_checkpoint logs/vel_track_pose_amp/Nov03_11-48-17_pose_amp_v1/model_8000.pt \
  --mode stand --num_envs 1 --seed 1 --steps 1000 --headless \
  --csv ../evaluation/carry_reference_round1/template_rollout_with_mass.csv
cd ..
```

Recapture changes source file hashes; regenerate the template, all clips, audits,
and configs together. Source frame indices include the evaluator's initial reset
step. No frame from `contact_index` alone is assumed to be a stable hold.

The native free-box joint-PD diagnostic is executable, but failed the original
HOLD baseline in this round and is **not a qualified reference tracking
controller**. It initializes root/object/dofs once, then applies native clipped
torques with a free base and free box; it never teleports states during actions.
For a future candidate probe, pass its dimensions/mass from the grasp template.

```bash
$PHYS_REF_PY tools/carry_reference/physics_probe.py \
  --clip legged_gym/resources/dataset/dataset_carrybox/hold_synthetic/hold_carrywith1.pt \
  --seconds 3 --box-size .3 .3 .25 --box-mass 1.125 \
  --output evaluation/carry_reference_round1/physics_baseline_pd.json
```

Audit acceptance uses actual robot mesh geometry, independent URDF FK and
matched-donor comparison. The user authorized acceptance of inherited contact
artifacts if they do not materially worsen: at most 2 mm additional penetration
and 0.02 m/s additional inferred slip. Absolute artifact magnitudes remain in the
report. The 0.005 rad joint-limit numerical tolerance is reported separately.
Height clips use absolute ground/foot/COM checks, with no donor exemption.
MuJoCo 3.1.6 `mj_geomDistance(mesh, box)` was inconsistent with collision contacts
and mesh vertices; the tools use actual collision contacts plus convex SAT.
Neither that geometry audit nor the rendered videos establish dynamic grasp
stability. The current single-frame Pose AMP learns pose coverage, not playback
order, gait frequency, or dwell time.
