#!/usr/bin/env bash
# V4 training and acceptance entrypoints. Run from any directory.
set -eo pipefail
cd "$(dirname "$0")/.."
source /home/han/miniconda3/etc/profile.d/conda.sh
conda activate physhsi_carrybox
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1
experiment=temporal_pose_amp_v4_command_aware
scripts=legged_gym/legged_gym/scripts
logs=legged_gym/logs/vel_track_pose_amp
teacher=legged_gym/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt
v3="$logs/temporal_pose_amp_v3_decoupled_grasp_7ddccd3_seed1/model_10000.pt"
run="$logs/${experiment}_seed1"
v4="${V4_CHECKPOINT:-$run/model_20000.pt}"
out="${V4_EVAL_DIR:-experiments/$experiment/acceptance}"
case "${1:-}" in
    train)
        python "$scripts/train_vel_track_pose_amp.py" --temporal_pose_amp_v4_command_aware \
            --teacher_checkpoint "$teacher" --student_init_checkpoint "$v3" \
            --amp_expert_config "legged_gym/resources/config/$experiment.yaml" \
            --num_envs 4096 --steps_per_env 100 --max_iterations 20000 --seed 1 --headless \
            --run_name "${experiment}_seed1" --log_dir "$run"
        ;;
    reference)
        clip="${2:-r1_loco_B12_grasp}"
        clip="${clip%.pt}"
        video_dir="${V4_VIDEO_DIR:-/tmp/physhsi_v4_replay}"
        python tools/carry_reference/command_windows.py --replay "$clip" --video-dir "$video_dir"
        ffmpeg -y -loglevel error -i "$video_dir/${clip}_original.mp4" -i "$video_dir/${clip}_mirrored.mp4" \
            -filter_complex hstack=inputs=2 "$video_dir/${clip}_pair.mp4"
        echo "$video_dir/${clip}_pair.mp4"
        ;;
    viewer-fixed|viewer-mixed)
        mode="${1#viewer-}"
        python "$scripts/play_vel_track_pose_amp.py" --teacher_checkpoint "$teacher" --student_checkpoint "$v4" \
            --mode "$mode" --fixed_command .6 0 -.3 --num_envs 1 --steps 3000
        ;;
    fixed|mixed|sequence)
        policy="${2:-v4}"
        case "$policy" in
            v4) student="$v4" ;;
            v3) student="$v3" ;;
            *) echo 'Expected v3 or v4' >&2; exit 2 ;;
        esac
        python "$scripts/sweep_velocity_tracking.py" --teacher_checkpoint "$teacher" --student_checkpoint "$student" \
            --mode "$1" --command_aware_cases --seeds 1 2 3 --mixed_envs 12 --episode_length_s 60 \
            --output_dir "$out/$policy/$1"
        ;;
    analyze)
        python "$scripts/compare_command_aware.py" "$out/v3" "$out/v4" "$out/comparison"
        ;;
    *) echo 'Choose train, reference [clip], viewer-fixed, viewer-mixed, fixed|mixed|sequence [v3|v4], or analyze.' >&2
       exit 2 ;;
esac
