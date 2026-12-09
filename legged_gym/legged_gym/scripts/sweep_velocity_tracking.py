"""Evaluate velocity/height commands, one complete episode per case/seed.

Each seed runs independent first episodes in parallel PhysX environments.
Decoupled checkpoints use the locomotion height semantics recorded at training.
The original height grid is available with --command_subset all. Mixed mode
uses the training scheduler. Sequence mode exercises its ordered transitions.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from itertools import product
from pathlib import Path
import subprocess
import sys


DEFAULT_GRID = {
    "vx": [-.6, -.4, -.2, -.1, .1, .3, .6, .8, 1., 1.2],
    "vy": [-.5, -.3, -.2, -.1, .1, .2, .3, .5],
    "wz": [-.7, -.5, -.3, -.1, .1, .3, .5, .7],
}


def temporal_command_distribution(command, height=None, nominal_height=None):
    """Classify steady targets only; ramps are deliberately unrestricted."""
    vx, vy, yaw = command
    eps = 1e-7
    if (nominal_height is not None and any(command) and
            not math.isclose(height, nominal_height, abs_tol=eps)):
        return "ood"
    if abs(vy) > eps:
        return "ood"
    straight = abs(yaw) <= eps and (abs(vx) <= eps or
        .1 - eps <= vx <= 1.2 + eps or -.6 - eps <= vx <= -.1 + eps)
    forward_turn = .4 - eps <= vx <= 1. + eps and .1 - eps <= abs(yaw) <= .7 + eps
    return "in_distribution" if straight or forward_turn else "ood"


def cases_from_grid(grid):
    cases = [dict(name="stand", axis="stand", value=0., command=[0., 0., 0.])]
    for axis_id, axis in enumerate(("vx", "vy", "wz")):
        for value in sorted(set(grid[axis])):
            if value == 0:
                continue
            command = [0., 0., 0.]
            command[axis_id] = value
            cases.append(dict(name="{}_{}{:04d}".format(axis, "p" if value > 0 else "m", round(abs(value) * 1000)),
                              axis=axis, value=value, command=command))
    if len({c["name"] for c in cases}) != len(cases):
        raise ValueError("Command values must differ by at least 0.001")
    return cases


def height_cases_from_grid(grid, height_range):
    """Full vx x yaw x height coverage, including stand and single-axis slices."""
    for axis, limits in (("vx", (-.6, 1.2)), ("wz", (-.7, .7)), ("height", height_range)):
        values = grid[axis]
        if not values or not all(math.isfinite(x) and limits[0] <= x <= limits[1] for x in values):
            raise ValueError("Empty or out-of-training-range grid: " + axis)
        if axis != "height" and any(0 < abs(x) < .1 for x in values):
            raise ValueError("Nonzero velocity targets must avoid the training dead zone: " + axis)
    if any(x != 0 for x in grid.get("vy", [])):
        raise ValueError("Height Student requires vy=0")
    cases = []
    for height, vx, wz in product(*(sorted(set(grid[a])) for a in ("height", "vx", "wz"))):
        axis = "coupled" if vx and wz else "vx" if vx else "wz" if wz else "stand"
        cases.append(dict(name="vx_{:+.3f}_wz_{:+.3f}_h_{:.6f}".format(vx, wz, height),
                          axis=axis, value=vx if vx else wz, command=[vx, 0., wz], height=height))
    if len({c["name"] for c in cases}) != len(cases):
        raise ValueError("Grid values collide at velocity 0.001 or height 0.000001 precision")
    return cases


def stationary_height_cases(cases):
    """A moving velocity is a single trial regardless of the height grid."""
    unique = {}
    for case in cases:
        if any(case["command"]):
            name = case["name"].rsplit("_h_", 1)[0]
            case = dict(case, name=name, height=None)
        unique[case["name"]] = case
    return list(unique.values())


def save_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


# Tokens describe successive targets; the stationary-only scheduler owns the ramps and dwell times.
HEIGHT_CYCLES = ("L-H-L", "H-L-H", "F-H-L-H-F", "F-L-H-L-F")


def set_height_cycle_programs(scheduler, cases, height_range):
    from legged_gym.decoupled_command import FORWARD, HEIGHT

    low, high = height_range
    stages = {"L": (HEIGHT, 0., 0., low), "H": (HEIGHT, 0., 0., high), "F": (FORWARD, .6, 0., 0.)}
    programs = [[stages[token] for token in case["program"].split("-")] for case in cases]
    width = max(map(len, programs))
    scheduler.sequence_end = scheduler.mode.new_tensor([len(p) - 1 for p in programs])
    scheduler.sequence_programs = scheduler.dwell.new_tensor([p + [p[-1]] * (width - len(p)) for p in programs])


def worker(manifest_path, seed):
    # No torch import may precede Isaac Gym in this process.
    import isaacgym
    from isaacgym import gymutil
    import torch
    from legged_gym.envs import task_registry
    from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import VelTrackPoseAMPCfg, enable_height_command
    from legged_gym.mixed_handoff import load_actor, STUDENT_CONTROL
    from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import load_student_actor
    from analyze_velocity_tracking import REQUIRED, HEIGHT_COLUMNS, metrics as tracking_metrics, read_samples, summarize
    from legged_gym.utils.helpers import class_to_dict

    manifest = json.loads(manifest_path.read_text())
    cases = manifest["cases"]
    directory = manifest_path.parent / ("seed_" + str(seed))
    directory.mkdir(exist_ok=True)
    original_argv = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        args = gymutil.parse_arguments(description=__doc__)
    finally:
        sys.argv = original_argv
    args.num_envs, args.seed = len(cases), seed
    args.rl_device = args.sim_device = manifest["rl_device"]
    args.headless, args.play_dataset = True, False
    cfg = VelTrackPoseAMPCfg()
    cfg.temporal_pose_amp = manifest.get("temporal_pose_amp", False)
    height_cfg = manifest.get("height_command")
    if height_cfg:
        for key, value in height_cfg.items():
            setattr(cfg.height_command, key, value)
        enable_height_command(env_cfg=cfg)
    decoupled = manifest.get("decoupled_grasp", False)
    stationary_only = manifest.get("stationary_height_only", False)
    v4 = manifest.get("command_aware", False)
    suite = manifest.get("command_aware_cases", False)
    cfg.trajectory_evaluation = suite
    if v4:
        from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import configure_command_aware_playback
        from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import read_checkpoint
        configure_command_aware_playback(cfg, read_checkpoint(manifest["student_checkpoint"]))
    elif decoupled:
        from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import enable_decoupled_grasp
        enable_decoupled_grasp(env_cfg=cfg, stationary_height_only=stationary_only)
    cfg.diagnostics.detailed = True
    cfg.env.episode_length_s = manifest["episode_length_s"]
    sequence = manifest.get("mode") == "sequence"
    cfg.handoff.mode = "mixed" if sequence else manifest.get("mode", "fixed")
    env, _ = task_registry.make_env("carrybox_vel_track_pose_amp", args=args, env_cfg=cfg)
    if sequence:
        env.scheduler.enable_evaluation_sequence(command_aware=suite)
        if manifest.get("height_cycle_cases"):
            set_height_cycle_programs(env.scheduler, cases, height_cfg["range_m"])
    streams = []
    try:
        if cfg.handoff.mode == "fixed":
            env.handoff.set_fixed_commands([c["command"] for c in cases])
            if height_cfg:
                # The fixed-height table is dense. The scheduler ignores moving rows.
                env.height_command.set_fixed_heights([c["height"] if c["height"] is not None else height_cfg["range_m"][0]
                                                      for c in cases])
        teacher, _ = load_actor(manifest["teacher_checkpoint"], env.device)
        student, _ = load_student_actor(manifest["student_checkpoint"], env.device)
        save_json(directory / "environment.json", dict(
            seed=seed, num_envs=env.num_envs, control_dt=env.dt,
            handoff=vars(env.handoff.settings), domain_rand=class_to_dict(cfg.domain_rand),
            box=class_to_dict(cfg.asset.box), noise=class_to_dict(cfg.noise),
            height_command=class_to_dict(cfg.height_command), environment=class_to_dict(cfg),
            profile="full approach viewer; first complete episode per case; later resets not scored",
        ))
        fields = ["step", "env_id", "control_dt", "time_s"] + sorted(
            (REQUIRED - {"step", "env_id"}) | {"handoff_time", "handoff_trigger",
             "student/bilateral_contact", "box_height", "student/linear_tracking_error",
             "student/yaw_tracking_error"})
        if height_cfg:
            fields += sorted(HEIGHT_COLUMNS)
        if stationary_only:
            fields.append("height_command_active")
        if decoupled:
            from legged_gym.decoupled_metrics import CommandModeMetrics
            from rsl_rl.modules import AMP
            from rsl_rl.modules.masked_pose_amp import TemporalPoseValidity, project_temporal_pose_amp
            from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import read_checkpoint
            checkpoint = read_checkpoint(manifest["student_checkpoint"])
            amp = None
            if checkpoint["amp_state_dict"] is not None:
                amp = AMP(checkpoint["training_contract"]["amp_discriminator_obs"], 0., device=env.device).to(env.device)
                amp.load_state_dict(checkpoint["amp_state_dict"])
            style = checkpoint["train_cfg"]["amp"]["pose_style_weight"]
            validity = TemporalPoseValidity(env.num_envs, env.device)
            metrics = CommandModeMetrics()
            scoring = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            fields += ["command_mode", "target_mode", "next_transition_seconds", "grasp_error", "wrong_side",
                       "amp_valid", "amp_score", "amp_raw", "amp_bonus"]
        if suite:
            fields += ["pelvis_heading","pelvis_xy","pelvis_upright"]
        if v4:
            from legged_gym.command_aware import ConditionalHistory, tracking_gate
            validity = ConditionalHistory(env.num_envs, env.device)
            settings = checkpoint["expert"]["conditions"]
            from legged_gym import LEGGED_GYM_ROOT_DIR
            from legged_gym.envs.motionlib.motionlib_pose_amp import CommandAwareMotionLib
            config_path=Path(checkpoint["expert"]["config"])
            if not config_path.is_file():
                config_path=Path(LEGGED_GYM_ROOT_DIR)/"resources/config"/config_path.name
            mapping=cfg.dataset.joint_mapping_file.format(LEGGED_GYM_ROOT_DIR=LEGGED_GYM_ROOT_DIR)
            expert=CommandAwareMotionLib(config_path,mapping,env.dof_names,cfg.dataset.frame_rate,
                                         env.device,env.dt,cfg.rewards.thresh_robot2object)
            if expert.identity["manifest_sha256"]!=checkpoint["expert"]["manifest_sha256"]:
                raise ValueError("Evaluation expert bank differs from training")
            expert_rng=torch.Generator(device=env.device).manual_seed(seed)
            fields += ["expert_score","estimated_pelvis_height","amp_pool","q_linear","q_yaw","q_height","amp_gate",
                       "student_reward_raw/carry_yaw_error","student_reward_raw/carry_soft_grasp"]
        if sequence:
            fields.append("sequence_stage")
            completed_sequence = torch.zeros_like(scoring)
            previous_student = torch.zeros_like(scoring)
            previous_velocity = torch.zeros_like(env.handoff.student_applied_command)
            previous_height = torch.zeros_like(env.height_command.applied)
        writers = []
        for case in cases:
            stream = (directory / (case["name"] + ".csv")).open("w", newline="", encoding="utf-8")
            streams.append(stream)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writers.append(writer)
            metadata = {k: v for k, v in manifest.items() if k not in ("cases", "seeds")}
            metadata.update(seed=seed, num_envs=len(cases), control_dt=env.dt, mode=manifest["mode"],
                            fixed_command=case["command"], case=case,
                            fixed_height=case.get("height"),
                            handoff=dict(vars(env.handoff.settings), fixed_command=case["command"]))
            save_json(directory / (case["name"] + ".metadata.json"), metadata)
        finished = [False] * len(cases)
        with torch.no_grad():
            obs, _ = env.reset()
            # Allow a full horizon even with the extra initialization physics step.
            max_steps = int(manifest["episode_length_s"] / env.dt) + 10
            for step in range(max_steps):
                owned = env.handoff.phase == STUDENT_CONTROL
                actions = torch.empty_like(env.actions)
                if (~owned).any():
                    actions[~owned] = teacher(obs[~owned, :738])
                if owned.any():
                    actions[owned] = student(obs[owned])
                obs, _, _, done, info, _, _, amp_state = env.step(actions)
                if decoupled:
                    diag = info["handoff"]
                    motion = project_temporal_pose_amp(amp_state)
                    if v4:
                        motion, valid, diag["amp_pool"] = validity.observe(motion, diag, owned, done, settings)
                        gate = tracking_gate(diag,cfg.student_rewards,checkpoint["train_cfg"]["amp"]["pose_gate_floor"])
                    else:
                        valid = validity.step(owned, done.bool(), diag["first_student_step"], diag["handoff_trigger"])
                        gate = 1.
                    raw = torch.zeros_like(diag["executed_height"])
                    score = torch.zeros_like(raw)
                    if amp is None:
                        valid.zero_()
                    else:
                        rewards, logits = amp.predict_reward(motion[valid], None,
                                                             return_score=True)
                        raw[valid], score[valid] = rewards.flatten(), logits.flatten()
                    if v4:
                        demo_score = torch.zeros_like(raw)
                        selected = motion[valid,540:]
                        if amp is not None and len(selected):
                            matched = expert.get_expert_obs(len(selected),selected[:,:6],selected[:,6:],generator=expert_rng)
                            demo_score[valid] = amp(matched).flatten()
                        diag["expert_score"] = demo_score
                    bonus = env.dt * style * raw * gate
                    diag.update(amp_valid=valid, amp_score=score, amp_raw=raw, amp_bonus=bonus)
                    metrics.add(diag, scoring & owned, valid, score, raw, bonus)
                    if sequence:
                        velocity, height = diag["executed_command"], diag["executed_height"]
                        moving = velocity.ne(0).any(-1)
                        if stationary_only:
                            invalid = moving & ((height != 0) | diag["height_command_active"])
                        else:
                            nominal = checkpoint["training_contract"]["nominal_height_m"]
                            adjusting = previous_student & (height != previous_height)
                            invalid = ((adjusting & (moving | previous_velocity.ne(0).any(-1)))
                                       | (moving & (height != nominal)))
                        if (scoring & owned & invalid).any():
                            raise RuntimeError("Overlapping velocity/height transitions in sequence evaluation")
                        if suite:
                            reached = (velocity == diag["target_command"]).all(-1) & (height == diag["target_height"])
                            completed_sequence |= scoring & owned & (diag["sequence_stage"] == env.scheduler.sequence_end) & reached
                        else:
                            completed_sequence |= scoring & owned & (diag["sequence_stage"] == 2) & (velocity[:, 0] == .6)
                        previous_student, previous_height, previous_velocity = owned, height, velocity
                    scoring &= ~done.bool()
                values = {k: info["handoff"][k].cpu().tolist() for k in fields
                          if k not in ("step", "env_id", "control_dt", "time_s")}
                for i, case in enumerate(cases):
                    if finished[i]:
                        continue
                    row = dict(step=step, env_id=i, control_dt=env.dt, time_s=(step + 1) * env.dt,
                               **{k: v[i] for k, v in values.items()})
                    writers[i].writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})
                    if row["robot_reset"]:
                        finished[i] = True
                        streams[i].flush()
                if step % 250 == 0 or all(finished):
                    save_json(directory / "progress.json", dict(step=step, finished=sum(finished), total=len(cases)))
                if all(finished):
                    break
    finally:
        for stream in streams:
            stream.close()
        if env.viewer:
            env.gym.destroy_viewer(env.viewer)
        env.gym.destroy_sim(env.sim)
    if decoupled:
        save_json(directory / "executed_command_modes.json", metrics.finish())
    if sequence:
        save_json(directory / "sequence_completion.json",
                  dict(trials=len(cases), completed=int(completed_sequence.sum()),
                       completed_by_env=completed_sequence.tolist()))
    reports = []
    for case in cases:
        path = directory / (case["name"] + ".csv")
        samples, dt = read_samples(path, manifest["settle_seconds"])
        report = summarize(samples, dt, manifest["settle_seconds"])
        if stationary_only and manifest["mode"] == "fixed" and any(case["command"]):
            locomotion = [s for s in samples if s["student"] and not s["height_command_active"]]
            report["velocity_only_student"] = tracking_metrics(locomotion, dt)
        if suite:
            from analyze_velocity_tracking import trajectory_metrics
            report["trajectory"] = trajectory_metrics(path, samples, dt)
        report.update(case=case, seed=seed, source_csv=str(path.resolve()),
                      source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if report["observed_episodes"] != 1 or report["incomplete_episodes"]:
            raise RuntimeError("Sweep did not record exactly one completed episode: " + case["name"])
        save_json(directory / (case["name"] + ".summary.json"), report)
        reports.append(report)
    save_json(directory / "complete.json", dict(seed=seed, cases=len(reports),
              manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher_checkpoint", type=Path)
    parser.add_argument("--student_checkpoint", type=Path)
    parser.add_argument("--output_dir", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--episode_length_s", type=float, default=60.)
    parser.add_argument("--settle_seconds", type=float, default=2.)
    parser.add_argument("--rl_device", default="cuda:0")
    parser.add_argument("--grid_json", type=Path, help="Fixed grid: vx/vy/wz for legacy; vx/wz/height for height checkpoints")
    parser.add_argument("--mode", choices=("fixed", "mixed", "sequence"), default="fixed",
                        help="Fixed grid, native random commands, or a decoupled forward/lower/forward sequence")
    parser.add_argument("--mixed_envs", type=int, default=16, help="Independent first episodes per seed in mixed mode")
    parser.add_argument("--height_cycle_cases", action="store_true",
                        help="Sequence evaluation: full-range stationary height round trips, with and without walking")
    parser.add_argument("--command_aware_cases", action="store_true", help="Run V4 acceptance cases on a compatible V3/V4 checkpoint")
    parser.add_argument("--command_subset", choices=("all", "in_distribution", "ood"), default=None,
                        help="Temporal checkpoints: retain the legacy grid, or select its in-distribution/OOD targets")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--worker_seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--manifest", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_seed is not None:
        worker(args.manifest, args.worker_seed)
        return
    if (not math.isfinite(args.episode_length_s) or args.episode_length_s <= 0
            or not math.isfinite(args.settle_seconds) or args.settle_seconds < 0):
        parser.error("Durations must be finite; episode length positive and settling delay nonnegative")
    if not args.output_dir or not args.teacher_checkpoint or not args.student_checkpoint:
        parser.error("Provide --output_dir, --teacher_checkpoint and --student_checkpoint")
    output = args.output_dir.resolve()
    manifest = dict(seeds=sorted(set(args.seeds)), mode=args.mode,
                    episode_length_s=args.episode_length_s, settle_seconds=args.settle_seconds,
                    rl_device=args.rl_device)
    for name in ("teacher_checkpoint", "student_checkpoint"):
        path = getattr(args, name).resolve()
        if not path.is_file():
            parser.error("Missing checkpoint: " + str(path))
        manifest[name] = str(path)
        manifest[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    # Parent process inspects weights only; simulation runs in fresh Gym-first workers.
    from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import (read_checkpoint, is_height_checkpoint,
        TEMPORAL_TRAINING_CONTRACT, DECOUPLED_CONTRACTS, DECOUPLED_TRAINING_CONTRACT, STATIONARY_HEIGHT_CONTRACT, COMMAND_AWARE_CONTRACT)
    checkpoint = read_checkpoint(manifest["student_checkpoint"])
    height_cfg = None
    contract = checkpoint.get("training_contract")
    decoupled = contract in DECOUPLED_CONTRACTS
    v4 = contract == COMMAND_AWARE_CONTRACT
    stationary_only = contract in (STATIONARY_HEIGHT_CONTRACT, COMMAND_AWARE_CONTRACT)
    if args.height_cycle_cases:
        if args.mode != "sequence" or not stationary_only or not args.command_aware_cases:
            parser.error("--height_cycle_cases requires --mode sequence --command_aware_cases and a stationary-height checkpoint")
        manifest["height_cycle_cases"] = True
    if args.command_aware_cases and not stationary_only:
        parser.error("--command_aware_cases requires stationary-only V3 or V4")
    if v4:
        manifest["command_aware"] = True
    if args.command_aware_cases or v4:
        manifest["command_aware_cases"] = True
    if stationary_only:
        manifest["stationary_height_only"] = True
    temporal = decoupled or checkpoint.get("training_contract") == TEMPORAL_TRAINING_CONTRACT
    if args.command_subset is None:
        args.command_subset = "in_distribution" if decoupled and args.mode == "fixed" else "all"
    if decoupled:
        manifest["decoupled_grasp"] = True
    if temporal:
        manifest.update(temporal_pose_amp=True, command_subset=args.command_subset)
    if args.command_subset != "all" and (not temporal or args.mode != "fixed"):
        parser.error("--command_subset requires a temporal checkpoint and fixed mode")
    if is_height_checkpoint(checkpoint):
        height_cfg = dict(checkpoint["train_cfg"]["environment"]["height_command"], fixed_height=None)
        if checkpoint["teacher"]["sha256"] != manifest["teacher_checkpoint_sha256"]:
            parser.error("Teacher differs from the height Student's training Teacher")
        manifest.update(height_command=height_cfg, student_training_contract=checkpoint["training_contract"])
    if args.mode == "sequence" and not decoupled:
        parser.error("Sequence requires a decoupled grasp checkpoint")
    if args.mode in ("mixed", "sequence"):
        if args.mixed_envs < 1 or args.grid_json:
            parser.error("Mixed mode requires positive --mixed_envs and does not accept a fixed grid")
        cases = [dict(name="{}_{:03d}".format(args.mode, i), axis=args.mode, value=0., command=None,
                      **({"height": None} if height_cfg else {})) for i in range(args.mixed_envs)]
        if args.height_cycle_cases:
            for i, case in enumerate(cases):
                case["program"] = HEIGHT_CYCLES[i % len(HEIGHT_CYCLES)]
    elif height_cfg:
        low, high = height_cfg["range_m"]
        grid = (json.loads(args.grid_json.read_text()) if args.grid_json else
                dict(vx=[0.] + DEFAULT_GRID["vx"], wz=[0.] + DEFAULT_GRID["wz"],
                     height=[low + (high - low) * i / 4 for i in range(5)]))
        if decoupled and args.command_subset == "in_distribution" and not args.grid_json:
            grid["height"].append(DECOUPLED_TRAINING_CONTRACT["nominal_height_m"])
        try:
            cases = height_cases_from_grid(grid, (low, high))
            if stationary_only:
                cases = stationary_height_cases(cases)
            if manifest.get("command_aware_cases") and not args.grid_json:
                commands = [(.3,0),(.6,0),(.8,0),(-.3,0),(.6,.3),(.6,-.3),(.6,.5),(.6,-.5)]
                cases = [dict(name=f"vx_{vx:+.3f}_wz_{yaw:+.3f}",axis="coupled" if yaw else "vx",
                              value=vx, command=[vx,0.,yaw], height=None) for vx,yaw in commands]
                cases += [dict(name=f"stand_h_{h:.6f}",axis="stand",value=0.,command=[0.,0.,0.],height=h)
                          for h in (low,(low+high)/2,high)]
        except (ValueError, KeyError) as exc:
            parser.error(str(exc))
    else:
        grid = json.loads(args.grid_json.read_text()) if args.grid_json else DEFAULT_GRID
        for axis, limits in zip(("vx", "vy", "wz"), ((-.6, 1.2), (-.5, .5), (-.7, .7))):
            if not all(math.isfinite(x) and limits[0] <= x <= limits[1] for x in grid[axis]):
                parser.error("Grid outside training range for " + axis)
        cases = cases_from_grid(grid)
    if temporal:
        for case in cases:
            if args.mode == "fixed":
                nominal = contract.get("nominal_height_m") if decoupled else None
                case["command_distribution"] = temporal_command_distribution(case["command"], case["height"], nominal)
            elif args.mode == "sequence":
                case["command_distribution"] = "scripted_sequence"
            else:
                case["command_distribution"] = "mixed_training_distribution"
        if args.command_subset != "all":
            cases = [c for c in cases if c["command_distribution"] == args.command_subset]
        if not cases:
            parser.error("Selected command subset is empty")
    manifest["cases"] = cases
    # Refuse to silently resume a different model, grid, or evaluator.
    sources = [Path(__file__), Path(__file__).with_name("analyze_velocity_tracking.py"),
               Path(__file__).with_name("summarize_velocity_sweep.py"),
               Path(__file__).with_name("height_sweep_figures.py"),
               Path(__file__).parents[1] / "mixed_handoff.py",
               Path(__file__).parents[1] / "height_command.py",
               Path(__file__).parents[1] / "envs/g1/carrybox_vel_track_pose_amp.py",
               Path(__file__).parents[1] / "envs/g1/carrybox_vel_track_pose_amp_config.py",
               Path(__file__).parents[1] / "envs/g1/carrybox.py",
               Path(__file__).parents[1] / "envs/g1/carrybox_config.py",
               Path(__file__).parents[3] / "rsl_rl/rsl_rl/runners/vel_track_pose_amp_on_policy_runner.py"]
    if decoupled:
        sources += [Path(__file__).parents[1] / name for name in
                    ("decoupled_command.py", "decoupled_metrics.py", "soft_grasp.py")]
    if manifest.get("command_aware_cases"):
        sources += [Path(__file__).parents[1] / name for name in ("command_aware.py","pelvis_height.py")]
    manifest["source_sha256"] = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        previous.pop("created_utc", None)
        if not args.resume or previous != manifest:
            parser.error("Output exists; use --resume with identical settings or choose a new output directory")
    else:
        output.mkdir(parents=True, exist_ok=True)
        manifest["created_utc"] = datetime.now(timezone.utc).isoformat()
        save_json(manifest_path, manifest)
    for seed in manifest["seeds"]:
        directory = output / ("seed_" + str(seed))
        directory.mkdir(exist_ok=True)
        completed = directory / "complete.json"
        if completed.exists() and json.loads(completed.read_text())["manifest_sha256"] == hashlib.sha256(manifest_path.read_bytes()).hexdigest():
            print("Already completed seed", seed, flush=True)
            continue
        print("Running seed {}: {} commands".format(seed, len(manifest["cases"])), flush=True)
        with (directory / "simulation.log").open("w") as stream:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker_seed", str(seed),
                            "--manifest", str(manifest_path)], stdout=stream, stderr=subprocess.STDOUT, check=True)
        print("Completed seed", seed, flush=True)
    subprocess.run([sys.executable, str(Path(__file__).with_name("summarize_velocity_sweep.py")), str(output)], check=True)


if __name__ == "__main__":
    main()
