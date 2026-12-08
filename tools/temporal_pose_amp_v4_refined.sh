#!/usr/bin/env bash
# Run the existing V4 policy against the separately versioned expert bank.
set -eo pipefail
cd "$(dirname "$0")/.."
source /home/han/miniconda3/etc/profile.d/conda.sh
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
name=temporal_pose_amp_v4_reference_refined
config="legged_gym/resources/config/$name.yaml"
logs=legged_gym/logs/vel_track_pose_amp
run_name="${name}_seed1"
run="$logs/$run_name"
teacher=legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
v3="$logs/temporal_pose_amp_v3_decoupled_grasp_7ddccd3_seed1/model_10000.pt"
args=(--temporal_pose_amp_v4_command_aware --teacher_checkpoint "$teacher" --student_init_checkpoint "$v3"
      --amp_expert_config "$config" --steps_per_env 100 --seed 1 --headless)
case "${1:-}" in
  train)
    python legged_gym/legged_gym/scripts/train_vel_track_pose_amp.py "${args[@]}" \
      --num_envs 4096 --max_iterations 20000 --run_name "$run_name" --log_dir "$run"
    ;;
  smoke)
    python tests/smoke_temporal_pose_amp.py "${args[@]}" --num_envs 4096 --max_iterations 2 \
      --log_dir "${REFINED_SMOKE_DIR:-experiments/$name/smoke4096}"
    ;;
  reference)
    clip="${2:?Supply a reference basename from the refined YAML}"
    clip="${clip%.pt}"
    dir="${V4_VIDEO_DIR:-/tmp/physhsi_v4_refined_replay}"
    python tools/carry_reference/command_windows.py --config "$config" --replay "$clip" --video-dir "$dir"
    ffmpeg -y -loglevel error -i "$dir/${clip}_original.mp4" -i "$dir/${clip}_mirrored.mp4" \
      -filter_complex hstack=inputs=2 "$dir/${clip}_pair.mp4"
    echo "$dir/${clip}_pair.mp4"
    ;;
  viewer-fixed|viewer-mixed)
    export V4_CHECKPOINT="${V4_CHECKPOINT:-$run/model_20000.pt}"
    exec ./tools/temporal_pose_amp_v4.sh "$1"
    ;;
  *) echo 'Use train, smoke, reference BASENAME, viewer-fixed, or viewer-mixed.' >&2
     exit 2 ;;
esac
