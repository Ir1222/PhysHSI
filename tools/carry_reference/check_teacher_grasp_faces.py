"""First-episode face diagnostics at the native PickUp RSI -> Student handoff."""
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import isaacgym
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "legged_gym/legged_gym/scripts"))
from train_vel_track_pose_amp import (get_args, configure_environment, VelTrackPoseAMPTrainingCfg,
                                      enable_decoupled_grasp, task_registry)
from legged_gym.mixed_handoff import load_actor


@torch.no_grad()
def check(args):
    cfg = VelTrackPoseAMPTrainingCfg()
    enable_decoupled_grasp(env_cfg=cfg)
    configure_environment(cfg, args)
    env, _ = task_registry.make_env("carrybox_vel_track_pose_amp", args=args, env_cfg=cfg)
    try:
        teacher, _ = load_actor(args.teacher_checkpoint, env.device)
        flipped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        original_reset = env._reset_boxes

        def record_reset(ids):
            original_reset(ids)
            refs = env._reset_ref_env_ids["pickUp"]
            _, q, _, _ = env.motionlib.get_obj_motion_state(
                "pickUp", env._reset_ref_motion_ids["pickUp"], env._reset_ref_motion_times["pickUp"])
            alignment = (q * env.box_states[refs, 3:7]).sum(-1).abs()
            assert ((alignment < 1e-4) | ((alignment - 1).abs() < 1e-4)).all()
            flipped[refs] = alignment < .5

        with patch.object(env, "_reset_boxes", side_effect=record_reset):
            obs, _ = env.reset()
        pending = torch.ones_like(flipped)
        batches = []
        for _ in range(300):
            # Only the first gate in the initial episode of each env is scored.
            obs, _, _, done, info, _, _, _ = env.step(teacher(obs[:, :738]))
            diag = info["handoff"]
            gate = pending & diag["handoff_trigger"]
            if gate.any():
                palms = env.rigid_body_states[gate][:, env.gate_palm_indices]
                old, _, old_wrong = env.grasp_region.measure(palms, env.box_states[gate], env._box_size[gate])
                assert diag["hand_contact"][gate].all()
                batches.append(torch.stack((flipped[gate], diag["grasp_half_turn"][gate], old,
                                            env.grasp_score[gate], *old_wrong.T, *diag["wrong_side"][gate].T), 1))
            pending &= ~(gate | done.bool())
            if not pending.any():
                break
        observed = torch.cat(batches).cpu()
        report = {}
        for flip in (False, True):
            rows = observed[observed[:, 0] == flip]
            assert len(rows)
            report[str(flip)] = dict(initial_envs=int((flipped == flip).sum()), handoffs=len(rows),
                                     latched_half_turns=int(rows[:, 1].sum()),
                                     fixed_reward=float(rows[:, 2].mean()), latched_reward=float(rows[:, 3].mean()),
                                     fixed_wrong_fraction_lr=rows[:, 4:6].mean(0).tolist(),
                                     latched_wrong_fraction_lr=rows[:, 6:8].mean(0).tolist())
        return dict(checkpoint=args.teacher_checkpoint, sha256=hashlib.sha256(Path(args.teacher_checkpoint).read_bytes()).hexdigest(),
                    seed=args.seed, num_envs=env.num_envs, max_steps=300, group_by_local_z_reset_flip=report)
    finally:
        if env.viewer:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    result = check(get_args())
    print(json.dumps(result, indent=2))
    (ROOT / "evaluation/temporal_pose_amp_v3_decoupled_grasp/teacher_grasp_faces.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n")
