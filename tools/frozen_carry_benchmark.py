"""Matched, frozen-Actor Isaac Gym benchmark. Run one job per process (see result README)."""

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "legged_gym/logs"
TEACHER = LOG / "minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt"
TEACHER_HASH = "09f1a9bdab3471f00a895ae164354ee04384cd13a407998e93af51dd2fde9b0f"
# The recording metadata pins weights independently of the training code revision.
MODELS = {
    "V1": (
        "Nov03_11-48-17_pose_amp_v1/model_8000.pt",
        "c75efd8",
        738,
        "0704b4bb34363ebadb43d331e0605fa2953ae5ac36f9e9208f6e9eb579179248",
    ),
    "V1H": (
        "Dec03_12-58-30_pose_amp_v1_height_teacher_init/model_20000.pt",
        "0968c58",
        739,
        "0014fddc8fd7db8aa90f03d9b5d26d7a0819f33c11845747d77ea623c5f17a9c",
    ),
    "V3": (
        "temporal_pose_amp_v3_decoupled_grasp_7ddccd3_seed1/model_10000.pt",
        "7ddccd3",
        739,
        "93b19c9245ee7a91d4605bb1e659cb09e71119a101ea6bc85102936b6fb03436",
    ),
    "V4": (
        "temporal_pose_amp_v4_reference_refined_seed1/model_10000.pt",
        "2aaedbc",
        741,
        "e69e0e59407aec6f78121c674823f0cb814ea4aaf1d3a527fbcd71ae7e0c2d67",
    ),
}
LOW, HIGH = 0.6857728600502014, 0.7857728600502014
MID = (LOW + HIGH) / 2
DT = 0.02
CASES = (
    [("speed", v) for v in [-0.6, -0.3, -0.1, 0.1, 0.3, 0.6, 0.8, 1.2]]
    + [("turn", w) for w in [-0.5, -0.3, -0.1, 0.1, 0.3, 0.5]]
    + [("height", h) for h in [LOW, MID, HIGH]]
    + [("sequence", w) for w in [-0.3, 0.3]]
)
REPEATS = 4
SLOTS = CASES * REPEATS
STEPS = 750
# Native per-environment state read by the controller, sensors and contact bookkeeping.
BUFFERS = (
    "platform_states tar_platform_states box_states root_states dof_pos dof_vel obs_buf "
    "projected_gravity feet_pos has_seen_tag has_reached_box goal_pos last_box_contacts "
    "last_contacts feet_air_time last_actions last_last_actions actions last_dof_vel last_root_vel "
    "Kp_factors Kd_factors motor_strength actuation_offset hfov_rad vfov_rad facing_angle "
    "far_pos_offset thresh_tag episode_length_buf"
).split()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scene_identity(env):
    # Includes PhysX body properties after asset creation, e.g. actual randomized masses.
    h = hashlib.sha256()
    for handle in env.envs:
        for actor in range(env.gym.get_actor_count(handle)):
            a = env.gym.get_actor_handle(handle, actor)
            props = env.gym.get_actor_rigid_body_properties(handle, a)
            for p in props:
                values = [p.mass, p.com.x, p.com.y, p.com.z]
                for col in (p.inertia.x, p.inertia.y, p.inertia.z):
                    values.extend((col.x, col.y, col.z))
                h.update(np.asarray(values, dtype="<f4").tobytes())
            shapes = env.gym.get_actor_rigid_shape_properties(handle, a)
            h.update(
                np.array(
                    [
                        (p.friction, p.restitution, p.rolling_friction, p.torsion_friction)
                        for p in shapes
                    ],
                    dtype="<f4",
                ).tobytes()
            )
    for value in (env.env_origins, env._box_size, env._box_density, env.box_masses):
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def make_env(model, seed):
    from isaacgym import gymutil
    from legged_gym.envs import task_registry
    from legged_gym.utils.helpers import class_to_dict
    from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import (
        VelTrackPoseAMPCfg,
        enable_height_command,
        enable_decoupled_grasp,
        configure_command_aware_playback,
    )
    from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import read_checkpoint, is_height_checkpoint

    cfg = VelTrackPoseAMPCfg()
    cfg.diagnostics.detailed = True
    cfg.trajectory_evaluation = True
    cfg.asset.box.ground_level_platforms = True
    cfg.handoff.mode = "fixed"
    if model != "teacher":
        name, _, dim, expected = MODELS[model]
        path = LOG / "vel_track_pose_amp" / name
        assert digest(path) == expected
        ck = read_checkpoint(path)
        assert (
            ck["teacher"]["sha256"] == TEACHER_HASH
            and ck["model_state_dict"]["actor.0.weight"].shape[1] == dim
        )
        if is_height_checkpoint(ck):
            for key, value in ck["train_cfg"]["environment"]["height_command"].items():
                setattr(cfg.height_command, key, value)
            enable_height_command(env_cfg=cfg)
        if model == "V3":
            enable_decoupled_grasp(env_cfg=cfg, stationary_height_only=True)
        elif model == "V4":
            configure_command_aware_playback(cfg, ck)
        environment = ck["train_cfg"]["environment"]
        for key in ("student_rewards", "student_termination"):
            assert class_to_dict(getattr(cfg, key)) == environment[key], key
    argv = sys.argv
    try:
        sys.argv = [argv[0]]
        args = gymutil.parse_arguments()
    finally:
        sys.argv = argv
    args.rl_device = args.sim_device = "cuda:0"
    args.num_envs, args.seed, args.headless, args.play_dataset = len(SLOTS), seed, True, False
    cfg.seed = seed
    env, _ = task_registry.make_env("carrybox_vel_track_pose_amp", args=args, env_cfg=cfg)
    assert abs(env.dt - DT) < 1e-7 and not cfg.domain_rand.delay and not cfg.domain_rand.disturbance
    return env


def capture_bank(env, seed, path):
    import torch
    from legged_gym.mixed_handoff import load_actor

    teacher, _ = load_actor(TEACHER, env.device)
    obs, _ = env.reset()
    state = {key: torch.zeros_like(getattr(env, key)) for key in BUFFERS}
    n = env.num_envs
    state["pelvis_h"] = torch.zeros(n, device=env.device)
    result = torch.zeros(n, dtype=torch.int32, device=env.device)
    gate_step = torch.zeros_like(result)
    for tick in range(1000):
        obs, _, _, done, info, *_ = env.step(teacher(obs[:, :738]))
        d = info["handoff"]
        gate = (result == 0) & d["handoff_trigger"] & ~done.bool()
        for key in BUFFERS:
            state[key][gate] = getattr(env, key)[gate]
        state["pelvis_h"][gate] = env._pelvis_ground_height()[gate]
        gate_step[gate] = tick + 1
        result[gate] = 1
        result[(result == 0) & done.bool()] = -1
        if (result != 0).all():
            break
    # 1 = gate; -1 = first-episode Teacher failure; 0 = Teacher budget exhausted.
    np.savez_compressed(
        path,
        **{k: v.cpu().numpy() for k, v in state.items()},
        result=result.cpu().numpy(),
        gate_step=gate_step.cpu().numpy(),
        scene=scene_identity(env),
        seed=seed,
        teacher=TEACHER_HASH
    )
    print("Captured", int((result == 1).sum()), "/", n, "handoffs", flush=True)


def commands(anchor, model):
    """Precompute a Student-clock tape. 'goal' and 'applied' rows are vx, wz, height."""
    n = len(SLOTS)
    goal = np.zeros((STEPS + 1, n, 3), np.float32)
    applied = np.zeros_like(goal)
    applied[0, :, 2] = anchor
    for i, (axis, value) in enumerate(SLOTS):
        for k in range(STEPS + 1):
            vx = yaw = 0.0
            h = value if axis == "height" else MID
            if k < 25:
                h = anchor[i]
            elif axis == "speed":
                vx = value
            elif axis == "turn":
                vx, yaw = 0.6, value
            elif axis == "sequence":
                vx, yaw = ((0.6, 0.0), (0.0, 0.0), (0.6, 0.0), (-0.3, 0.0), (0.6, value))[
                    min(k // 150, 4)
                ]
            goal[k, i] = vx, yaw, h
            if k:
                old = applied[k - 1, i]
                applied[k, i] = old + np.clip(
                    goal[k, i] - old, [-0.8 * DT, -1.2 * DT, -0.05 * DT], [0.8 * DT, 1.2 * DT, 0.05 * DT]
                )
            if model == "V1":
                applied[k, i, 2] = goal[k, i, 2] = 0.0
    if model in ("V3", "V4"):
        move = (goal[:, :, :2] != 0).any(2) | (applied[:, :, :2] != 0).any(2)
        goal[:, :, 2][move] = 0.0
        applied[:, :, 2][move] = 0.0
    return goal, applied


COLUMNS = (
    "vx vy yaw height heading contact tilt box_omega acc_mse action_rate_mse "
    "stance_l stance_r slip_l slip_r cmd_vx cmd_yaw cmd_h done reason"
).split()


def evaluate(env, model, seed, path, work):
    import torch
    from isaacgym import gymapi
    from isaacgym.torch_utils import quat_apply, quat_rotate_inverse
    from legged_gym import LEGGED_GYM_ROOT_DIR
    from legged_gym.decoupled_command import (
        HOLD,
        HEIGHT,
        SLOW,
        FORWARD,
        BACKWARD,
        LEFT,
        RIGHT,
        RAMP,
        BRAKE,
    )
    from legged_gym.pelvis_height import SoleHeightEstimator
    from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import load_student_actor

    filename, _, dim, model_hash = MODELS[model]
    actor, _ = load_student_actor(LOG / "vel_track_pose_amp" / filename, env.device)
    bank = np.load(path, allow_pickle=False)
    assert str(bank["teacher"]) == TEACHER_HASH and int(bank["seed"]) == seed
    assert str(bank["scene"]) == scene_identity(env), "Paired simulation assets differ"
    env.reset()
    device = env.device
    tensor = lambda a: torch.as_tensor(a, device=device)
    mask = tensor(bank["result"] == 1)
    ids = mask.nonzero().flatten()
    for key in BUFFERS:
        dest = getattr(env, key)
        dest[ids] = tensor(bank[key])[ids]
    env._reset_env_tensors(ids)
    env._refresh_sim_tensors()
    for key in (
        "root_states",
        "box_states",
        "platform_states",
        "tar_platform_states",
        "dof_pos",
        "dof_vel",
        "obs_buf",
    ):
        assert torch.equal(getattr(env, key)[ids], tensor(bank[key])[ids]), (
            "State replay mismatch: " + key
        )
    env.reset_buf[ids] = False
    env.handoff.phase[ids] = 1
    env.handoff.handoff_time[ids] = env.episode_length_buf[ids] * env.dt
    env.handoff.student_time[ids] = 0.0
    if env.scheduler is not None:
        env.grasp_half_turn[ids] = env.grasp_region.handoff_half_turn(
            env.root_states[ids, 3:7], env.box_states[ids, 3:7]
        )
    sole = SoleHeightEstimator(
        env.cfg.asset.file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR), env.dof_names, device
    )
    if model == "V4":
        env.estimated_height = env.height_estimator(env.dof_pos, env.projected_gravity)
    feet = [
        env.gym.find_actor_rigid_body_index(
            env.envs[0], env.actor_handles[0], side + "_ankle_roll_link", gymapi.DOMAIN_ENV
        )
        for side in ("left", "right")
    ]
    assert min(feet) >= 0 and feet[0] != feet[1]
    goal, apply = commands(bank["pelvis_h"], model)
    goals, applied = tensor(goal), tensor(apply)

    def set_next(step):
        g, a = goals[step], applied[step]
        h = env.handoff
        h.student_target_command[:, 0] = g[:, 0]
        h.student_target_command[:, 1] = 0.0
        h.student_target_command[:, 2] = g[:, 1]
        h.student_applied_command[:, 0] = a[:, 0]
        h.student_applied_command[:, 1] = 0.0
        h.student_applied_command[:, 2] = a[:, 1]
        if env.height_command is not None:
            env.height_command.target.copy_(g[:, 2])
            env.height_command.applied.copy_(a[:, 2])
        if env.scheduler is not None:
            v, w = g[:, 0], g[:, 1]
            mode = torch.full_like(env.scheduler.mode, HOLD)
            mode[g[:, 2] > 0] = HEIGHT
            mode[(v > 0) & (v < 0.4)] = SLOW
            mode[v >= 0.4] = FORWARD
            mode[v < 0] = BACKWARD
            mode[w > 0] = LEFT
            mode[w < 0] = RIGHT
            env.scheduler.mode.copy_(mode)
            ramp = (g[:, :2] != a[:, :2]).any(1)
            env.scheduler.executed_mode.copy_(torch.where(ramp, torch.where(v == 0, BRAKE, RAMP), mode))

    set_next(0)
    env.commands[ids, :3] = 0.0
    assert env.obs_buf[ids, -3:].eq(0).all()
    obs = env.get_observations()
    assert obs.shape == (env.num_envs, dim)
    supported = tensor(np.array([axis != "height" or model != "V1" for axis, _ in SLOTS]))
    live = mask & supported
    limits = tensor(np.array([STEPS if axis == "sequence" else 500 for axis, _ in SLOTS]))
    data = torch.zeros((STEPS, env.num_envs, len(COLUMNS)), device=device)
    length = torch.zeros(env.num_envs, dtype=torch.long, device=device)
    original = env.check_termination
    old_feet = None
    old_stance = None
    down = torch.zeros((env.num_envs, 3), device=device)
    down[:, 2] = -1.0

    def measured_step():
        nonlocal old_feet, old_stance
        original()  # native failure flags and diagnostics, before physical reset
        d = env.extras["handoff"]
        poses = env.rigid_body_states[:, feet, :7]
        stance = env.contact_forces[:, feet, 2] > 5.0
        slip = torch.full_like(poses[:, :, 0], float("nan"))
        if old_feet is not None:
            for j, hull in enumerate(sole.soles):
                q = poses[:, j, 3:7].contiguous()
                depth = quat_rotate_inverse(q, down) @ hull
                near = (depth >= depth.amax(1, keepdim=True) - 0.001).float()
                point = near @ hull.T / near.sum(1, keepdim=True)
                # Displacement of the SAME material point on the loaded sole over dt.
                now = poses[:, j, :3] + quat_apply(q, point)
                before = old_feet[:, j, :3] + quat_apply(old_feet[:, j, 3:7].contiguous(), point)
                both = stance[:, j] & old_stance[:, j]
                slip[both, j] = (now - before)[both, :2].norm(dim=1) / env.dt
        old_feet = poses.clone()
        old_stance = stance
        vx, vy = d["student/measured_velocity_yaw"].unbind(1)
        ax, ay, aw = d["executed_command"].unbind(1)
        ah = d.get("executed_height", torch.zeros_like(vx))
        values = [
            vx,
            vy,
            d["student/measured_yaw_rate_world"],
            env._pelvis_ground_height(),
            d["pelvis_heading"],
            d["student/bilateral_contact"],
            d["box_tilt"],
            env.box_states[:, 10:13].norm(dim=1),
            ((env.dof_vel - env.last_dof_vel) / env.dt).square().mean(1),
            ((env.actions - env.last_actions) / env.dt).square().mean(1),
            stance[:, 0],
            stance[:, 1],
            slip[:, 0],
            slip[:, 1],
            ax,
            aw,
            ah,
            d["robot_reset"],
            d["student/termination_reason"],
        ]
        data[k] = torch.stack(values, dim=1)
        assert torch.equal(data[k, live, 14:17], applied[k, live]) and ay[live].eq(0).all()
        assert d["executed_phase"][live].eq(1).all()
        set_next(k + 1)

    env.check_termination = measured_step
    # Give each slot the same native observation noise per Student tick, irrespective
    # of other environments' resets or the checkpoint's scheduler RNG consumption.
    native_observations = env.compute_observations

    def observations():
        torch.cuda.manual_seed(seed * 100000 + k)
        native_observations()

    env.compute_observations = observations
    for k in range(STEPS):
        assert torch.equal(obs[live, 735:738], env.handoff.student_applied_command[live])
        if dim == 739:
            assert torch.equal(obs[live, -1], applied[k, live, 2])
        elif dim == 741:
            from legged_gym.height_command import height_features

            expected = height_features(applied[k, :, 2], env.estimated_height, (LOW, HIGH))
            assert torch.equal(obs[live, -3:], expected[live])
        actions = torch.zeros_like(env.actions)
        actions[live] = actor(obs[live])
        obs, _, _, done, *_ = env.step(actions)
        length += live.long()
        live &= ~done.bool() & (length < limits)
        if not live.any():
            break
    output = work / ("%s_%d.npz" % (model, seed))
    np.savez_compressed(
        output,
        data=data.cpu().numpy(),
        length=length.cpu().numpy(),
        columns=COLUMNS,
        seed=seed,
        model=model,
        bank_hash=digest(path),
        checkpoint_hash=model_hash,
    )
    print("Finished", model, seed, int(length.sum()), "Student frames", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["teacher", *MODELS])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--work", type=Path, default=ROOT / "experiments/four_frozen_carry")
    parser.add_argument("--banks", type=Path, help="Read or write common Teacher handoff states here")
    args = parser.parse_args()
    import isaacgym  # must precede torch
    import torch

    args.work.mkdir(parents=True, exist_ok=True)
    assert digest(TEACHER) == TEACHER_HASH
    banks = args.banks or args.work
    banks.mkdir(parents=True, exist_ok=True)
    path = banks / ("handoffs_%d.npz" % args.seed)
    env = make_env(args.model, args.seed)
    try:
        with torch.inference_mode():
            if args.model == "teacher":
                capture_bank(env, args.seed, path)
            else:
                evaluate(env, args.model, args.seed, path, args.work)
    finally:
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
