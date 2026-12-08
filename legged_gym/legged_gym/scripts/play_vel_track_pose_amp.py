"""Frozen Teacher -> physical gate -> Student stand -> smooth SE(2) commands."""
import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import isaacgym  # Must precede torch on the Isaac Gym training machine.
from isaacgym import gymapi, gymutil
import torch

from legged_gym.envs import *  # Register the independent task.
from legged_gym.utils import task_registry
from legged_gym.mixed_handoff import load_actor, STUDENT_CONTROL
from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import (
    read_checkpoint, load_student_actor, is_height_checkpoint, TEMPORAL_TRAINING_CONTRACT,
    DECOUPLED_CONTRACTS, STATIONARY_HEIGHT_CONTRACT, COMMAND_AWARE_CONTRACT)


def get_args():
    parameters = [
        {"name": "--teacher_checkpoint", "type": str, "required": True},
        {"name": "--student_checkpoint", "type": str, "required": True},
        {"name": "--num_envs", "type": int, "default": 1},
        {"name": "--seed", "type": int, "default": 1},
        {"name": "--rl_device", "type": str, "default": "cuda:0"},
        {"name": "--headless", "action": "store_true"},
        {"name": "--steps", "type": int, "default": 3000},
        {"name": "--episode_length_s", "type": float, "default": 60.},
        {"name": "--mode", "choices": ["stand", "fixed", "mixed"], "default": "mixed"},
        {"name": "--fixed_command", "type": float, "nargs": 3, "default": [0., 0., 0.]},
        {"name": "--fixed_height", "type": float, "help": "Fixed pelvis ground height (m), for a height Student checkpoint"},
        {"name": "--handoff_height", "type": float, "default": .72},
        {"name": "--stable_duration_s", "type": float, "default": .3},
        {"name": "--student_initial_stand_duration_s", "type": float, "default": .5},
        {"name": "--command_rates", "type": float, "nargs": 3, "default": [.8, .6, 1.2]},
        {"name": "--contact_force", "type": float, "default": 1.},
        {"name": "--hand_box_margin", "type": float, "default": .08},
        {"name": "--min_clearance", "type": float, "default": .01},
        {"name": "--csv", "type": str, "help": "Optional per-control-step, per-environment diagnostics"},
    ]
    # Isaac Gym's custom-parameter adapter only supports name/type/default/
    # action/help. Parse our CLI with argparse so choices, required and nargs
    # retain their normal semantics; forward only Gym's own flags to gymutil.
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for parameter in parameters:
        parser.add_argument(parameter["name"], **{k: v for k, v in parameter.items() if k != "name"})
    custom_args, gym_args = parser.parse_known_args()
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *gym_args]
        args = gymutil.parse_arguments(description=__doc__)
    finally:
        sys.argv = original_argv
    vars(args).update(vars(custom_args))
    args.sim_device = args.rl_device
    args.play_dataset = False
    if args.physics_engine != gymapi.SIM_PHYSX:
        raise ValueError("Vel-track Pose AMP requires PhysX")
    if args.num_envs < 1 or args.steps < 1 or not args.episode_length_s > 0:
        raise ValueError("num_envs, steps and episode_length_s must be positive")
    return args


def print_student_commands(values, previous):
    """Show the command consumed by each Student when its displayed value changes."""
    heights = values.get("executed_height")
    for env_id, phase in enumerate(values["executed_phase"]):
        if phase != STUDENT_CONTROL:
            previous[env_id] = None
            continue
        velocity = [round(v, 3) for v in values["executed_command"][env_id]]
        height = round(heights[env_id], 3) if heights is not None else None
        command = [velocity, height]
        if command != previous[env_id]:
            prefix = f"env {env_id} " if len(previous) > 1 else ""
            print(prefix + json.dumps(command), flush=True)
            previous[env_id] = command


def play(args):
    from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import VelTrackPoseAMPCfg, enable_height_command
    cfg = VelTrackPoseAMPCfg()  # Viewer retains full Approach and its original gate.
    cfg.asset.box.ground_level_platforms = True
    checkpoint = read_checkpoint(args.student_checkpoint)
    if is_height_checkpoint(checkpoint):
        for key, value in checkpoint["train_cfg"]["environment"]["height_command"].items():
            setattr(cfg.height_command, key, value)
        cfg.height_command.fixed_height = args.fixed_height
        enable_height_command(env_cfg=cfg)
        if args.fixed_command[1] != 0:
            raise ValueError("Height experiment requires fixed_command vy=0")
        if checkpoint.get("training_contract") == COMMAND_AWARE_CONTRACT:
            from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import configure_command_aware_playback
            if hashlib.sha256(Path(args.teacher_checkpoint).read_bytes()).hexdigest() != checkpoint["teacher"]["sha256"]:
                raise ValueError("V4 playback Teacher differs from the training Teacher")
            configure_command_aware_playback(cfg, checkpoint)
        elif checkpoint.get("training_contract") in DECOUPLED_CONTRACTS:
            from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import enable_decoupled_grasp
            enable_decoupled_grasp(env_cfg=cfg, stationary_height_only=checkpoint["training_contract"] == STATIONARY_HEIGHT_CONTRACT)
        else:
            cfg.temporal_pose_amp = checkpoint.get("training_contract") == TEMPORAL_TRAINING_CONTRACT
    elif args.fixed_height is not None:
        raise ValueError("--fixed_height requires a height Student checkpoint")
    cfg.diagnostics.detailed = bool(args.csv)
    cfg.env.episode_length_s = args.episode_length_s
    cfg.handoff.height = args.handoff_height
    for name in ("stable_duration_s", "student_initial_stand_duration_s", "mode",
                 "fixed_command", "contact_force", "hand_box_margin", "min_clearance"):
        setattr(cfg.handoff, name, getattr(args, name))
    cfg.handoff.rates = args.command_rates
    env, _ = task_registry.make_env("carrybox_vel_track_pose_amp", args=args, env_cfg=cfg)
    stream = None
    try:
        teacher, _ = load_actor(args.teacher_checkpoint, env.device)
        student, _ = load_student_actor(args.student_checkpoint, env.device)
        if args.csv:
            Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
            metadata = dict(
                created_utc=datetime.now(timezone.utc).isoformat(),
                control_dt=env.dt, seed=args.seed, mode=args.mode,
                fixed_command=args.fixed_command, num_envs=env.num_envs,
                requested_steps=args.steps, episode_length_s=args.episode_length_s,
                ground_level_platforms=cfg.asset.box.ground_level_platforms,
                handoff=vars(env.handoff.settings),
                height_command=vars(cfg.height_command),
                velocity_frame="pelvis heading XY; world-Z angular velocity",
            )
            for name in ("teacher_checkpoint", "student_checkpoint"):
                checkpoint = Path(getattr(args, name)).resolve()
                metadata[name] = str(checkpoint)
                metadata[name + "_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            Path(args.csv).with_suffix(".metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            stream = open(args.csv, "w", newline="", encoding="utf-8")
        writer = None
        previous_commands = [None] * env.num_envs
        with torch.no_grad():
            obs, _ = env.reset()  # Normal default initialization, before Teacher pickup.
            for step in range(args.steps):
                student_ids = env.handoff.phase == STUDENT_CONTROL
                actions = torch.empty_like(env.actions)
                if (~student_ids).any():
                    actions[~student_ids] = teacher(obs[~student_ids, :738])
                if student_ids.any():
                    actions[student_ids] = student(obs[student_ids])
                obs, _, _, _, infos, _, _, _ = env.step(actions)
                diagnostics = infos["handoff"]
                values = {k: v.tolist() for k, v in diagnostics.items()
                          if stream or k in ("executed_phase", "executed_command", "executed_height")}
                print_student_commands(values, previous_commands)
                if stream is None:
                    continue
                for env_id in range(env.num_envs):
                    row = {"step": step, "env_id": env_id,
                           "control_dt": env.dt, "time_s": (step + 1) * env.dt,
                           **{k: v[env_id] for k, v in values.items()}}
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow({k: json.dumps(v) if isinstance(v, list) else v
                                     for k, v in row.items()})
    finally:
        if stream:
            stream.close()
        if env.viewer:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    play(get_args())
