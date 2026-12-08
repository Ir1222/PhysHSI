"""Frozen Teacher collection with independently optimized Student PPO + Pose AMP."""
import hashlib
import json
import math
from pathlib import Path
import time

import torch

from legged_gym.soft_grasp import TEMPLATE_SHA256
from legged_gym.decoupled_command import NOMINAL_HEIGHT
from legged_gym.mixed_handoff import STUDENT_CONTROL, load_actor
from rsl_rl.algorithms.mixed_handoff_ppo import MixedHandoffPPO
from rsl_rl.modules import ActorCritic, AMP
from rsl_rl.modules.masked_pose_amp import (add_gated_pose_reward, classify_pose_mode,
    compute_pose_tracking_gate, condition_pose_observation, pose_amp_valid,
    project_pose_amp, project_temporal_pose_amp, TemporalPoseValidity)
from rsl_rl.storage.vel_track_pose_amp_rollout_storage import VelTrackPoseAMPRolloutStorage


TRAINING_CONTRACT = dict(actor_obs=738, critic_obs=126, actions=29, history_frames=6,
                         amp_motion_obs=54, amp_discriminator_obs=55,
                         amp_frame_features=54, amp_history=1,
                         expert_source="Pose-HOLD+CarryWith-mode-conditioned", version=1)
HEIGHT_TRAINING_CONTRACT = dict(TRAINING_CONTRACT, actor_obs=739, critic_obs=127, version=2,
                               student_command="append_applied_pelvis_ground_height_m",
                               history_frame_features=123, teacher_actor_obs=738,
                               velocity_command="vx,vy=0,wz")
TEMPORAL_TRAINING_CONTRACT = dict(HEIGHT_TRAINING_CONTRACT, version=3,
    experiment="temporal_pose_amp_v2", amp_motion_obs=540, amp_discriminator_obs=540,
    amp_history=10, expert_source="Task-Agnostic-Temporal-Pose-HOLD+CarryWith",
    amp_condition=None, amp_order="oldest_to_newest", amp_validity="10_student_post_steps",
    velocity_sampling="stand30_forward25_backward20_forward_turn25")


DECOUPLED_TRAINING_CONTRACT = dict(TEMPORAL_TRAINING_CONTRACT, version=4,
    experiment="temporal_pose_amp_v3_decoupled_grasp", velocity_sampling="decoupled_student_scheduler",
    nominal_height_m=NOMINAL_HEIGHT, grasp_template_sha256=TEMPLATE_SHA256)

STATIONARY_HEIGHT_CONTRACT = dict(TEMPORAL_TRAINING_CONTRACT, version=5,
    experiment="temporal_pose_amp_v3_decoupled_grasp", velocity_sampling="decoupled_student_scheduler",
    student_command="stationary_pelvis_ground_height_m_zero_when_inactive", grasp_template_sha256=TEMPLATE_SHA256)
COMMAND_AWARE_CONTRACT = dict(STATIONARY_HEIGHT_CONTRACT, version=6,
    experiment="temporal_pose_amp_v4_command_aware", actor_obs=741, critic_obs=129,
    amp_discriminator_obs=549, amp_condition="six_behavior_plus_three_static_height",
    amp_validity="ten_consecutive_compatible_student_post_steps",
    expert_source="Command-conditioned temporal carry poses",
    student_command="velocity_xyz_then_height_active_normalized_command_normalized_error",
    actor_height_estimator="pelvis_projected_gravity_leg_fk_lowest_urdf_sole_v1")
DECOUPLED_CONTRACTS = (DECOUPLED_TRAINING_CONTRACT, STATIONARY_HEIGHT_CONTRACT, COMMAND_AWARE_CONTRACT)


def is_height_checkpoint(checkpoint):
    return checkpoint.get("training_contract") in (HEIGHT_TRAINING_CONTRACT, TEMPORAL_TRAINING_CONTRACT, *DECOUPLED_CONTRACTS)


def read_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def file_identity(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return dict(path=str(path), sha256=digest.hexdigest())


def initialize_student(student, path, device="cpu", append_height=False):
    source, _ = load_actor(path, device)
    actor_state = source.state_dict()
    if append_height:
        weight = actor_state["0.weight"]
        actor_state["0.weight"] = torch.cat((weight, torch.zeros_like(weight[:, :1])), dim=1)
    student.actor.load_state_dict(actor_state, strict=True)
    std = read_checkpoint(path)["model_state_dict"].get("std")
    std_source = "configured init_noise_std"
    if std is not None and std.shape == student.std.shape:
        if not torch.isfinite(std).all() or not (std > 0).all():
            raise ValueError("Checkpoint action std must be finite and positive")
        with torch.no_grad():
            student.std.copy_(std.to(device))
        std_source = "checkpoint model_state_dict.std"
    return dict(**file_identity(path), action_std=std_source)


def initialize_height_student(student, amp, path):
    """One-time 738/126 -> 739/127 Student migration; never restore optimizer."""
    if not path:
        raise ValueError("Height initialization requires explicit --student_init_checkpoint (Nov03 Student)")
    checkpoint = read_checkpoint(path)
    if (checkpoint.get("format") != "vel_track_pose_amp_student_v1"
            or checkpoint.get("training_contract") != TRAINING_CONTRACT):
        raise ValueError("Height initialization requires a 738/126 Pose AMP Student checkpoint")
    source, target = checkpoint["model_state_dict"], student.state_dict()
    if source.keys() != target.keys():
        raise ValueError("Height initialization Student parameter names differ")
    for key, value in source.items():
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite initialization parameter: " + key)
        if key in ("actor.0.weight", "critic.0.weight"):
            if target[key].shape != (value.shape[0], value.shape[1] + 1):
                raise ValueError("Height initialization input shape differs: " + key)
            target[key].zero_()
            target[key][:, :-1].copy_(value)
        else:
            if target[key].shape != value.shape:
                raise ValueError("Height initialization shape differs: " + key)
            target[key].copy_(value)
    if not (source["std"] > 0).all():
        raise ValueError("Checkpoint action std must be positive")
    student.load_state_dict(target, strict=True)
    if amp is not None:
        amp.load_state_dict(checkpoint["amp_state_dict"], strict=True)
    return dict(**file_identity(path), migration="append_zero_height_input_v1",
                source_contract=checkpoint["training_contract"],
                source_collection_iteration=checkpoint["collection_iteration"],
                action_std="checkpoint model_state_dict.std", critic="copied",
                amp="copied" if amp is not None else "disabled", optimizer="fresh")


def initialize_command_aware_student(student, path, bounds, teacher_digest):
    if not path:
        raise ValueError("V4 fresh runs require --student_init_checkpoint PATH_TO_TRAINED_V3")
    checkpoint = read_checkpoint(path)
    if (checkpoint.get("training_contract") not in (DECOUPLED_TRAINING_CONTRACT, STATIONARY_HEIGHT_CONTRACT)
            or checkpoint.get("format") != "vel_track_pose_amp_student_v1"
            or checkpoint["teacher"]["sha256"] != teacher_digest):
        raise ValueError("Actor migration requires a V3 Student with the same frozen Teacher")
    state = checkpoint["model_state_dict"]
    actor = {k[6:]:v for k,v in state.items() if k.startswith("actor.")}
    weight = actor["0.weight"]
    if weight.shape[1] != 739 or not all(torch.isfinite(v).all() for v in actor.values()):
        raise ValueError("Invalid V3 Actor")
    low, high = bounds
    h = weight[:, -1:]
    actor["0.weight"] = torch.cat((weight[:, :738], h*((high+low)/2), h*((high-low)/2),
                                   torch.zeros_like(h)), 1)
    student.actor.load_state_dict(actor, strict=True)
    std = state["std"]
    if std.shape != student.std.shape or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Invalid V3 action standard deviation")
    with torch.no_grad():
        student.std.copy_(std)
    return dict(**file_identity(path), migration="v3_actor_height_affine_split", action_std="copied",
                source_contract=checkpoint["training_contract"], source_collection_iteration=checkpoint["collection_iteration"],
                critic="fresh", amp="fresh", optimizer="fresh")


def validate_command_aware_checkpoint(checkpoint):
    """Version 6 binds network semantics, content-addressed data and Actor provenance."""
    if checkpoint.get("training_contract") != COMMAND_AWARE_CONTRACT:
        return
    source = checkpoint["student_init"]
    expert = checkpoint["expert"]
    env = checkpoint["train_cfg"]["environment"]
    amp = checkpoint["train_cfg"]["amp"]
    edges = expert["conditions"]["height_edges"]
    if (source["migration"] != "v3_actor_height_affine_split"
            or source["source_contract"] not in (DECOUPLED_TRAINING_CONTRACT, STATIONARY_HEIGHT_CONTRACT)
            or len(source["sha256"]) != 64 or len(expert["manifest_sha256"]) != 64
            or env["height_command"]["range_m"] not in ([edges[0], edges[-1]], (edges[0], edges[-1]))
            or not env["stationary_height_only"] or not amp["command_aware"] or amp["use_normalizer"]
            or checkpoint["normalizer"] is not None or amp["num_obs"] != 540
            or amp["discriminator_num_obs"] != 549 or expert["reflection"] != [[1,0,0],[0,-1,0],[0,0,1]]):
        raise ValueError("Invalid V4 observation, expert, or initialization contract")


def load_student_actor(path, device="cpu"):
    """Playback supports the explicit height contract without changing Teacher loading."""
    checkpoint = read_checkpoint(path)
    validate_command_aware_checkpoint(checkpoint)
    if not is_height_checkpoint(checkpoint):
        return load_actor(path, device)
    contract = checkpoint["training_contract"]
    ac = ActorCritic(contract["actor_obs"], contract["critic_obs"], 6, 29, **checkpoint["train_cfg"]["policy"])
    ac.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if not all(torch.isfinite(p).all() for p in ac.parameters()):
        raise ValueError("Non-finite Student weights")
    return ac.actor.to(device).eval().requires_grad_(False), dict(
        dims=[contract["actor_obs"], 512, 256, 256, 29], activation="elu", height_command=True)


class VelTrackPoseAMPOnPolicyRunner:
    def __init__(self, env, train_cfg, teacher_checkpoint,
                 student_init_checkpoint=None, expert=None, log_dir=None,
                 device="cpu", initialize=True):
        self.env, self.train_cfg = env, train_cfg
        self.device, self.log_dir = torch.device(device), Path(log_dir) if log_dir else None
        self.cfg, amp_cfg = train_cfg["runner"], train_cfg["amp"]
        self.mode_metrics = None
        self.command_aware = amp_cfg.get("command_aware", False)
        self.temporal_pose_amp = amp_cfg.get("temporal_pose_amp", False)
        # Retain runtime semantics that static network dimensions cannot check.
        self.environment_signature = dict(dof_names=list(getattr(env, "dof_names", [])),
                                          dt=getattr(env, "dt", .02))
        self.detailed_diagnostics = self.cfg.get("detailed_handoff_events", False)
        for name in ("num_steps_per_env", "save_interval", "max_iterations", "max_optimizer_updates"):
            value = self.cfg.get(name)
            if value is None and name in ("max_iterations", "max_optimizer_updates"):
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(name + " must be a positive integer")
        self.terminal_log_interval = self.cfg.get("terminal_log_interval", 100)
        if (isinstance(self.terminal_log_interval, bool)
                or not isinstance(self.terminal_log_interval, int) or self.terminal_log_interval < 1):
            raise ValueError("terminal_log_interval must be a positive integer")
        for retired in ("amp_coef", "reward_scale", "style_weight", "gate_floor"):
            if retired in amp_cfg:
                raise ValueError(retired + " is retired; Pose AMP uses pose_style_weight and pose_gate_floor")
        motion_dim, discriminator_dim, history = (540, 540, 10) if self.temporal_pose_amp else (54, 55, 1)
        if self.command_aware:
            discriminator_dim = 549
        if (amp_cfg.get("num_obs") != motion_dim or amp_cfg.get("discriminator_num_obs") != discriminator_dim
                or amp_cfg.get("num_one_step_obs") != 54 or amp_cfg.get("window_length") != history):
            raise ValueError("Pose AMP observation/history contract differs from selected experiment")
        parameters = ("pose_style_weight", "pose_gate_floor")
        if not self.temporal_pose_amp:
            parameters += ("stand_linear_threshold", "stand_yaw_threshold")
        for name in parameters:
            value = amp_cfg.get(name)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("Invalid gated AMP parameter: " + name)
        if amp_cfg["pose_style_weight"] < 0 or not 0 <= amp_cfg["pose_gate_floor"] <= 1:
            raise ValueError("pose_style_weight must be nonnegative and pose_gate_floor in [0, 1]")
        if not self.temporal_pose_amp and (amp_cfg["stand_linear_threshold"] < 0 or amp_cfg["stand_yaw_threshold"] < 0):
            raise ValueError("AMP Stand thresholds must be nonnegative")
        self.teacher, _ = load_actor(teacher_checkpoint, device)
        self.teacher_identity = file_identity(teacher_checkpoint)
        self.teacher_snapshot = {k: p.detach().clone() for k, p in self.teacher.state_dict().items()}
        height_enabled = train_cfg.get("environment", {}).get("height_command", {}).get("enabled", False)
        self.training_contract = dict(HEIGHT_TRAINING_CONTRACT if height_enabled else TRAINING_CONTRACT)
        if self.temporal_pose_amp:
            if not height_enabled or not train_cfg.get("environment", {}).get("temporal_pose_amp", False):
                raise ValueError("Temporal Pose AMP requires its height and command sampling environment overlay")
            if student_init_checkpoint is not None and not self.command_aware:
                raise ValueError("Temporal Pose AMP fresh initialization must use the frozen Teacher only")
            if amp_cfg["use_normalizer"] or list(amp_cfg["ratio_random_range"]) != [1., 1.]:
                raise ValueError("Temporal Pose AMP v2 uses no normalizer or temporal augmentation")
            self.training_contract = dict(TEMPORAL_TRAINING_CONTRACT)
            if train_cfg["environment"].get("decoupled_grasp", False):
                from legged_gym.decoupled_metrics import CommandModeMetrics
                self.mode_metrics = CommandModeMetrics()
                self.training_contract = dict(STATIONARY_HEIGHT_CONTRACT if env.cfg.stationary_height_only
                                              else DECOUPLED_TRAINING_CONTRACT)
                if self.teacher_identity["sha256"] != "09f1a9bdab3471f00a895ae164354ee04384cd13a407998e93af51dd2fde9b0f":
                    raise ValueError("Decoupled grasp requires the original frozen model_17000")
        if self.command_aware:
            from legged_gym.command_aware import ConditionalHistory
            if expert is None or not getattr(env.cfg, "command_aware", False):
                raise ValueError("V4 requires its audited expert bank and environment overlay")
            self.condition_settings = expert.settings
            edges = self.condition_settings["height_edges"]
            if list(env.cfg.height_command.range_m) != [edges[0], edges[-1]]:
                raise ValueError("Command height range differs from the expert index")
            self.training_contract = dict(COMMAND_AWARE_CONTRACT)
        ac = ActorCritic(self.training_contract["actor_obs"], self.training_contract["critic_obs"],
                         6, 29, **train_cfg["policy"]).to(device)
        self.student_init = None
        if initialize and self.command_aware:
            self.student_init = initialize_command_aware_student(ac, student_init_checkpoint, env.cfg.height_command.range_m,
                                                                self.teacher_identity["sha256"])
        elif initialize and (not height_enabled or student_init_checkpoint is None):
            self.student_init = initialize_student(ac, student_init_checkpoint or teacher_checkpoint,
                                                  device, append_height=height_enabled)
            if height_enabled:
                self.student_init.update(source_type="teacher", migration="teacher_actor_append_zero_height_v1",
                                         critic="random", amp="random" if amp_cfg["enabled"] else "disabled",
                                         optimizer="fresh")
        amp = AMP(discriminator_dim, 0., device=device, condition_dim=9 if self.command_aware else 0).to(device) if amp_cfg["enabled"] else None
        if initialize and height_enabled and student_init_checkpoint is not None and not self.command_aware:
            self.student_init = initialize_height_student(ac, amp, student_init_checkpoint)
        normalizer = None
        if amp is not None and expert is None:
            raise ValueError("Enabled AMP requires an independent HOLD/CarryWith expert motion library")
        if amp is not None and amp_cfg["use_normalizer"]:
            from rsl_rl.utils.utils import AmpNormalizer
            normalizer = AmpNormalizer(55, device=device)
        self.alg = MixedHandoffPPO(ac, amp, normalizer, expert,
                                   task_agnostic_amp=self.temporal_pose_amp, command_aware=self.command_aware, **train_cfg["algorithm"])
        self.storage = VelTrackPoseAMPRolloutStorage(
            env.num_envs, self.cfg["num_steps_per_env"], actor_obs=self.training_contract["actor_obs"],
            critic_obs=self.training_contract["critic_obs"], device=device, amp_obs=discriminator_dim,
            store_command_modes=self.command_aware)
        self.temporal_validity = TemporalPoseValidity(env.num_envs, self.device) if self.temporal_pose_amp else None
        if self.command_aware:
            self.temporal_validity = ConditionalHistory(env.num_envs, self.device)
        self.collection_iteration = 0
        self.teacher_steps = self.student_steps = 0
        self.amp_steps = 0
        self.handoff_successes = self.handoff_failures = 0
        self._pending_counts = torch.zeros(5, dtype=torch.long, device=self.device)
        self.writer = None
        if self.log_dir:
            from torch.utils.tensorboard import SummaryWriter
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(str(self.log_dir))
        self.obs = self.critic_obs = None
        self.episode_teacher_steps = torch.zeros(env.num_envs, device=self.device)
        self.episode_student_steps = torch.zeros_like(self.episode_teacher_steps)
        self.episode_amp_steps = torch.zeros_like(self.episode_teacher_steps)
        # TensorBoard-only episode returns; never enter PPO or JSON diagnostics.
        self._tb_episode_returns = torch.zeros(env.num_envs, 3, device=self.device)
        self._tb_completed = []
        self._tb_episode_info = []

    def reset(self):
        obs, critic = self.env.reset()
        self.obs, self.critic_obs = obs.to(self.device).clone(), critic.to(self.device).clone()
        self.episode_teacher_steps.zero_()
        self.episode_student_steps.zero_()
        self.episode_amp_steps.zero_()
        self._tb_episode_returns.zero_()
        if self.temporal_validity is not None:
            self.temporal_validity.reset()

    @torch.no_grad()
    def collect_step(self):
        env, ac = self.env, self.alg.actor_critic
        student = env.handoff.phase.to(self.device) == STUDENT_CONTROL
        n = env.num_envs
        actions = torch.zeros(n, 29, device=self.device)
        # Teacher rows are placeholders, never sampled or evaluated by Student.
        values, log_prob = torch.zeros(n, device=self.device), torch.zeros(n, device=self.device)
        mu, sigma = torch.zeros_like(actions), torch.ones_like(actions)
        if (~student).any():
            actions[~student] = self.teacher(self.obs[~student, :738])
        if student.any():
            sampled = ac.act(self.obs[student])
            actions[student] = sampled
            values[student] = ac.evaluate(self.critic_obs[student]).squeeze(-1)
            log_prob[student] = ac.get_actions_log_prob(sampled)
            mu[student], sigma[student] = ac.action_mean, ac.action_std
        obs, critic, task_reward, dones, infos, terminal_ids, terminal_critic, amp_state = env.step(actions.to(env.device))
        diag = infos["handoff"]
        executed_student = diag["executed_phase"].to(self.device) == STUDENT_CONTROL
        if not torch.equal(student, executed_student):
            raise RuntimeError("Pre-step phase and executed action ownership differ")
        obs, critic = obs.to(self.device).clone(), critic.to(self.device).clone()
        dones = dones.to(self.device).bool().clone()
        task_reward = task_reward.to(self.device)
        timeouts = diag["timeout"].to(self.device).bool()
        failures = diag["failure"].to(self.device).bool()
        next_student = env.handoff.phase.to(self.device) == STUDENT_CONTROL
        next_critic = critic.clone()
        terminal_ids = terminal_ids.to(self.device).long()
        next_critic[terminal_ids] = terminal_critic.to(self.device).clamp(
            -env.cfg.normalization.clip_observations, env.cfg.normalization.clip_observations)
        next_values = torch.zeros_like(values)
        bootstrap = student & ~failures & ((~dones & next_student) | (dones & timeouts))
        if bootstrap.any():
            next_values[bootstrap] = ac.evaluate(next_critic[bootstrap]).squeeze(-1)
        if self.temporal_pose_amp:
            amp_obs = project_temporal_pose_amp(amp_state.to(self.device))
            if self.command_aware:
                amp_obs, amp_valid, pool = self.temporal_validity.observe(
                    amp_obs, diag, student, dones, self.condition_settings)
                diag["amp_pool"] = pool
            else:
                amp_valid = self.temporal_validity.step(student, dones,
                    diag["first_student_step"].to(self.device).bool(),
                    diag["handoff_trigger"].to(self.device).bool())
        else:
            amp_motion = project_pose_amp(amp_state.to(self.device))
            executed_command = diag["executed_command"].to(self.device)
            stand_mode = classify_pose_mode(executed_command,
                self.train_cfg["amp"]["stand_linear_threshold"],
                self.train_cfg["amp"]["stand_yaw_threshold"])
            amp_valid = pose_amp_valid(student, dones)
            amp_obs = condition_pose_observation(amp_motion, stand_mode)
        linear_error = diag["student/linear_tracking_error"].to(self.device)
        yaw_error = diag["student/yaw_tracking_error"].to(self.device)
        floor = self.train_cfg["amp"]["pose_gate_floor"]
        if self.command_aware:
            from legged_gym.command_aware import tracking_gate
            gate = tracking_gate(diag, env.cfg.student_rewards, floor)
        else:
            gate = compute_pose_tracking_gate(linear_error, yaw_error,
                env.cfg.student_rewards.carry_lin_vel_sigma, env.cfg.student_rewards.carry_yaw_vel_sigma, floor)
        amp_raw = torch.zeros_like(task_reward)
        enabled = self.alg.amp is not None
        if self.mode_metrics is not None:
            amp_score = torch.zeros_like(amp_raw)
            if enabled and amp_valid.any():
                raw, score = self.alg.amp.predict_reward(amp_obs[amp_valid], None, return_score=True)
                amp_raw[amp_valid], amp_score[amp_valid] = raw.flatten(), score.flatten()
        elif enabled and amp_valid.any():
            amp_raw[amp_valid] = self.alg.amp.predict_reward(
                amp_obs[amp_valid], self.alg.amp_normalizer).squeeze(-1)
        reward, amp_bonus = add_gated_pose_reward(task_reward, amp_raw, gate, amp_valid,
            getattr(env, "dt", .02), self.train_cfg["amp"]["pose_style_weight"])
        # Both inputs are pre-reset when used for timeouts. Smoothness excludes
        # every done and phase boundary, so reset actor observations are harmless.
        self.storage.add(observations=self.obs, next_observations=obs,
                         critic_observations=self.critic_obs, next_critic_observations=next_critic,
                         actions=torch.where(student[:, None], actions, 0.), mu=mu, sigma=sigma,
                         values=values, next_values=next_values, log_prob=log_prob,
                         rewards=reward, dones=dones, timeouts=timeouts, failures=failures,
                         student_valid=student, next_student=next_student, amp_valid=amp_valid,
                         amp_observations=amp_obs,
                         **({"command_mode": diag["command_mode"]} if self.command_aware else {}))
        self.obs, self.critic_obs = obs, critic
        trigger = diag["handoff_trigger"].to(self.device).bool()
        failed = diag["handoff_failure"].to(self.device).bool()
        self._pending_counts += torch.stack(((~student).sum(), student.sum(), amp_valid.sum(),
                                            trigger.sum(), failed.sum()))
        samples = dict(task_reward=task_reward[student], amp_reward=amp_raw[student], combined_reward=reward[student],
                       amp_reward_valid=amp_raw[amp_valid] if enabled else amp_raw[:0],
                       amp_raw_valid=amp_raw[amp_valid] if enabled else amp_raw[:0],
                       tracking_gate=gate[amp_valid] if enabled else gate[:0],
                       amp_bonus=amp_bonus[amp_valid] if enabled else amp_bonus[:0],
                       pose_raw_nonzero=(amp_raw[amp_valid] != 0).float() if enabled else amp_raw[:0],
                       pose_bonus_abs=amp_bonus[amp_valid].abs() if enabled else amp_bonus[:0],
                       task_reward_abs_pose=task_reward[amp_valid].abs() if enabled else task_reward[:0],
                       handoff_time=diag["handoff_time"].to(self.device)[trigger])
        if not self.temporal_pose_amp:
            samples.update(pose_stand_raw=amp_raw[amp_valid & stand_mode] if enabled else amp_raw[:0],
                           pose_moving_raw=amp_raw[amp_valid & ~stand_mode] if enabled else amp_raw[:0])
        if self.mode_metrics is not None:
            self.mode_metrics.add(diag, student, amp_valid & enabled, amp_score, amp_raw, amp_bonus)
        self.episode_teacher_steps += ~student
        self.episode_student_steps += student
        self.episode_amp_steps += amp_valid
        dt = getattr(env, "dt", .02)
        reached = self.episode_student_steps > 0
        segments = dones & reached
        samples.update({
            "gate/teacher_steps": self.episode_teacher_steps[trigger].clone(),
            "gate/teacher_warmup_s": (self.episode_teacher_steps[trigger] * dt).clone(),
            "episode/teacher_steps": self.episode_teacher_steps[dones].clone(),
            "episode/teacher_warmup_s": (self.episode_teacher_steps[dones] * dt).clone(),
            "episode/zero_student_fraction": (~reached[dones]).float(),
            # Include completed Teacher-only episodes with ratio zero. Counters
            # persist across rollouts and are cleared only for asynchronous dones.
            "episode_student_fraction": (self.episode_student_steps[dones] /
                (self.episode_teacher_steps[dones] + self.episode_student_steps[dones]).clamp_min(1)),
            "student/segment_frames": self.episode_student_steps[segments].clone(),
            "student/segment_duration_s": self.episode_student_steps[segments] * dt,
            "student/episode_reached_amp_fraction": (self.episode_amp_steps[segments] > 0).float(),
            # Timeout is a right-censored survival observation, even though its
            # episode has ended. Physical failures are observed survival events.
            "student/completed_survival_s": (self.episode_student_steps[segments & failures] * dt).clone(),
            "student/censored_timeout_s": (self.episode_student_steps[segments & timeouts & ~failures] * dt).clone(),
            "termination/teacher_before_handoff": failed[dones].float(),
            "termination/teacher_physical_failure": (failures & ~student)[dones].float(),
            "termination/episode_timeout": timeouts[dones].float(),
        })
        if self.writer:
            self._tb_episode_returns += torch.where(
                student[:, None], torch.stack((reward, task_reward, amp_bonus), dim=1), 0.)
            self._tb_completed.append(torch.cat((self._tb_episode_returns[segments],
                self.episode_student_steps[segments, None], self.episode_amp_steps[segments, None]), dim=1))
            self._tb_episode_returns[dones] = 0
            if "episode" in infos:
                self._tb_episode_info.append(infos["episode"])
        self.episode_teacher_steps[dones] = 0
        self.episode_student_steps[dones] = 0
        self.episode_amp_steps[dones] = 0
        # Sparse physical snapshots preserve vectors and actual actions, without
        # averaging Teacher placeholders into first-Student discontinuities.
        first = diag.get("first_student_step", torch.zeros_like(dones)).to(self.device).bool()
        physical = ("box_height", "box_clearance", "hand_contact", "hand_force", "hand_surface_distance",
                    "base_linear_velocity", "base_angular_velocity", "box_linear_velocity", "box_angular_velocity",
                    "box_tilt", "teacher_last_action", "student_first_action", "action_discontinuity",
                    "action_discontinuity_l2")
        for key in physical if self.detailed_diagnostics else ():
            if key in diag:
                mask = first if key.startswith(("student_first", "action_discontinuity")) else trigger
                samples["gate/" + key] = diag[key].to(self.device)[mask].float().flatten()
        if self.log_dir and self.detailed_diagnostics:
            event_ids = (trigger | first | dones).nonzero().flatten()
            if event_ids.numel():
                rows = {k: v.detach().index_select(0, event_ids.to(v.device)).cpu().tolist()
                        for k, v in diag.items()}
                events = event_ids.cpu().tolist()
                first_rows = first[event_ids].cpu().tolist()
                with (self.log_dir / "handoff_events.jsonl").open("a", encoding="utf-8") as stream:
                    for row, index in enumerate(events):
                        event = {k: values[row] for k, values in rows.items()}
                        event.update(collection_iteration=self.collection_iteration, env_id=index)
                        if not first_rows[row]:
                            for key in ("student_first_action", "action_discontinuity", "action_discontinuity_l2"):
                                event.pop(key, None)
                        stream.write(json.dumps(event) + "\n")
        for k, v in diag.items():
            if k.startswith(("student/", "student_reward_raw/", "student_reward_weighted/")):
                samples[k] = v.to(self.device)[student].float().flatten()
        for key, value in infos.get("episode", {}).items():
            if key.startswith("student/"):
                samples["episode/" + key] = torch.as_tensor(value, device=self.device).detach().reshape(-1)
        reasons = diag["student/termination_reason"].to(self.device).long()
        for bit, name in ((1, "box_drop"), (2, "separation"), (4, "grasp_loss"), (8, "tilt"), (16, "physical"), (32, "timeout")):
            samples["termination/" + name] = ((reasons[student & dones] & bit) != 0).float()
        return samples

    def _flush_counts(self):
        counts = self._pending_counts.cpu().tolist()
        for name, count in zip(("teacher_steps", "student_steps", "amp_steps",
                                "handoff_successes", "handoff_failures"), counts):
            setattr(self, name, getattr(self, name) + count)
        self._pending_counts.zero_()

    def assert_teacher_frozen(self, check_weights=True):
        if self.teacher.training or any(p.requires_grad or p.grad is not None for p in self.teacher.parameters()):
            raise RuntimeError("Teacher is no longer frozen")
        if check_weights and any(not torch.equal(p, self.teacher_snapshot[k]) for k, p in self.teacher.state_dict().items()):
            raise RuntimeError("Frozen Teacher weights changed")

    def _synchronize_timing(self):
        # perf_counter alone measures CUDA dispatch, not completed GPU work.
        devices = {torch.device(self.device), torch.device(self.env.device)}
        for device in devices:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    def log(self, metrics, total_iterations, elapsed_time, eta, final=False, width=80, pad=35):
        """Compact native PhysHSI panel; detailed metrics stay in file/TensorBoard."""
        def number(value, spec=".4f", suffix=""):
            if value is None or not math.isfinite(value):
                return "N/A"
            return f"{value:{spec}}{suffix}"

        def row(label, value):
            return f"{label + ':':>{pad}} {value}"

        title = f" Learning/Collection iteration {self.collection_iteration}/{total_iterations}"
        title += " (final) " if final else " "
        lines = ["#" * width, title.center(width), "",
                 row("Computation", number(metrics.get("Perf/total_fps"), ".0f", " steps/s")),
                 row("Collection time", number(metrics.get("Perf/collection_time"), ".3f", "s")),
                 row("Learning time", number(metrics.get("Perf/learning_time"), ".3f", "s")),
                 row("Value function loss", number(metrics.get("value"))),
                 row("Surrogate loss", number(metrics.get("surrogate"))),
                 row("Mean action noise std", number(metrics.get("Policy/mean_noise_std"), ".2f")),
                 row("Learning rate", number(metrics.get("learning_rate"), ".2e")),
                 row("PPO KL", number(metrics.get("kl"), ".6f")),
                 row("Mean Student task reward", number(metrics.get("performance/task_reward"))),
                 row("Mean raw Pose AMP reward", number(metrics.get("performance/amp_raw_valid"))),
                 row("Mean Pose AMP gate", number(metrics.get("performance/tracking_gate"))),
                 row("Mean Pose AMP bonus", number(metrics.get("performance/amp_bonus"))),
                 row("Student-valid ratio", number(metrics.get("student_valid_ratio"), ".2%")),
                 row("Cumulative Student ratio", number(metrics.get("student_step_fraction"), ".2%")),
                 row("Completed episode Student ratio", number(metrics.get("episode_student_fraction")
                     if metrics.get("episode_student_fraction_count", 0) else None, ".2%")),
                 row("AMP-valid fraction", number(metrics.get("amp_valid_fraction")
                                                 if metrics.get("student_valid_count", 0) else None, ".2%")),
                 row("Handoff success rate", number(metrics.get("handoff_success_rate")
                                                  if self.handoff_successes + self.handoff_failures else None, ".2%")),
                 row("Mean completed Student survival", number(metrics.get("performance/student/completed_survival_s"), ".3f", "s")),
                 row("Actual PPO optimizer updates", str(self.alg.optimizer_updates)),
                 "-" * width,
                 row("Total timesteps", str(self.teacher_steps + self.student_steps)),
                 row("Total time (this run)", number(elapsed_time, ".2f", "s")),
                 row("ETA (collection limit)", number(eta, ".1f", "s"))]
        print("\n".join(lines), flush=True)

    def learn(self, iterations, optimize=True, max_optimizer_updates=None):
        if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 1:
            raise ValueError("iterations must be a positive integer")
        if max_optimizer_updates is not None and (isinstance(max_optimizer_updates, bool)
                or not isinstance(max_optimizer_updates, int) or max_optimizer_updates < 1):
            raise ValueError("max_optimizer_updates must be None or a positive integer")
        if self.obs is None:
            self.reset()
        start_updates = self.alg.optimizer_updates
        total_iterations = self.collection_iteration + iterations
        run_start = time.perf_counter()
        try:
            for completed in range(1, iterations + 1):
                self._synchronize_timing()
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                collection_start = time.perf_counter()
                stats = {}
                distributions = {}
                self._tb_completed.clear()
                self._tb_episode_info.clear()
                for _ in range(self.cfg["num_steps_per_env"]):
                    for k, v in self.collect_step().items():
                        if v.numel():
                            # Float64 accumulation matches the former Python
                            # double accumulator; reductions remain float32.
                            reduced = torch.stack((v.sum(), v.square().sum())).double()
                            if k not in stats:
                                stats[k] = [reduced, v.numel()]
                            else:
                                stats[k][0] += reduced
                                stats[k][1] += v.numel()
                            if k in ("handoff_time", "episode/teacher_steps", "episode/teacher_warmup_s",
                                     "student/segment_frames", "student/segment_duration_s",
                                     "student/completed_survival_s", "student/censored_timeout_s"):
                                distributions.setdefault(k, []).append(v.detach().float())
                self._synchronize_timing()
                learning_start = time.perf_counter()
                collection_time = learning_start - collection_start
                self.storage.compute_returns(self.alg.gamma, self.alg.lam)
                if optimize:
                    metrics = self.alg.update(self.storage)
                else:
                    count = int(self.storage.data["student_valid"][:self.storage.step].sum())
                    amp_count = int(self.storage.data["amp_valid"][:self.storage.step].sum())
                    self.storage.clear()
                    metrics = dict(student_valid_count=count, amp_valid_count=amp_count, updated=0)
                self._synchronize_timing()
                learning_time = time.perf_counter() - learning_start
                self.assert_teacher_frozen(check_weights=self.detailed_diagnostics)
                self._flush_counts()
                self.collection_iteration += 1
                count, amp_count = metrics["student_valid_count"], metrics["amp_valid_count"]
                attempts = self.handoff_successes + self.handoff_failures
                metrics.update(collection_iterations=self.collection_iteration, optimizer_updates=self.alg.optimizer_updates,
                               optimizer_steps=self.alg.optimizer_steps, teacher_steps=self.teacher_steps, student_steps=self.student_steps,
                               amp_valid_steps=self.amp_steps,
                               student_step_fraction=self.student_steps / max(1, self.teacher_steps+self.student_steps),
                               student_valid_ratio=count / (self.env.num_envs * self.cfg["num_steps_per_env"]),
                               amp_valid_fraction=amp_count / max(1, count),
                               cumulative_amp_valid_fraction=self.amp_steps / max(1, self.student_steps),
                               handoff_success_rate=self.handoff_successes / max(1, attempts),
                               handoff_failure_rate=self.handoff_failures / max(1, attempts))
                active = self.episode_student_steps > 0
                metrics.update(student_incomplete_segments=int(active.sum()),
                               student_incomplete_mean_frames=float(self.episode_student_steps[active].mean()) if active.any() else 0.,
                               teacher_incomplete_episodes=int((self.env.handoff.phase != STUDENT_CONTROL).sum()),
                               pending_first_student_segments=int(((self.env.handoff.phase == STUDENT_CONTROL) & ~active).sum()))
                reduced_stats = torch.stack([s[0] for s in stats.values()]).cpu().tolist() if stats else []
                for (k, (_, number)), (total, square) in zip(stats.items(), reduced_stats):
                    metrics["performance/" + k] = total / number
                    if "reward" in k:
                        metrics["performance/" + k + "_std"] = max(0., square / number - (total / number)**2)**.5
                if self.mode_metrics is not None:
                    metrics["executed_command_modes"] = self.mode_metrics.finish()
                pose_task = metrics.get("performance/task_reward_abs_pose")
                metrics["pose_amp_bonus_to_task_reward"] = (
                    metrics.get("performance/pose_bonus_abs", 0.) / max(pose_task, 1e-12)
                    if pose_task is not None else 0.)
                # These means/counts cover episodes/segments ending in THIS
                # rollout, including portions collected in earlier rollouts.
                metrics["episode_student_fraction"] = metrics.get("performance/episode_student_fraction", 0.)
                metrics["episode_student_fraction_count"] = stats.get("episode_student_fraction", (None, 0))[1]
                for key in ("student/segment_duration_s", "student/completed_survival_s", "student/censored_timeout_s"):
                    metrics[key + "/count"] = stats.get(key, (None, 0))[1]
                    if key in stats:
                        metrics[key] = metrics["performance/" + key]
                for k, batches in distributions.items():
                    values = torch.cat(batches).cpu()
                    metrics["distribution/" + k + "/count"] = values.numel()
                    for label, q in (("min", 0.), ("p10", .1), ("median", .5), ("p90", .9), ("max", 1.)):
                        metrics["distribution/" + k + "/" + label] = float(torch.quantile(values, q))
                elapsed_time = time.perf_counter() - run_start
                reached_limit = (max_optimizer_updates is not None
                                 and self.alg.optimizer_updates-start_updates >= max_optimizer_updates)
                final = completed == iterations or reached_limit
                eta = 0. if final else elapsed_time / completed * (iterations - completed)
                metrics.update({"Perf/collection_time": collection_time, "Perf/learning_time": learning_time,
                                "Perf/gpu_peak_memory_bytes": torch.cuda.max_memory_allocated(self.device)
                                if self.device.type == "cuda" else 0,
                                "Perf/total_fps": self.env.num_envs * self.cfg["num_steps_per_env"] /
                                                  max(collection_time + learning_time, 1e-9),
                                "Policy/mean_noise_std": self.alg.actor_critic.std.detach().mean().item(),
                                "learning_rate": self.alg.learning_rate})
                if self.writer:
                    # Fixed native-style whitelist. Full diagnostics stay in JSONL.
                    scalars = {
                        "Loss/value_function": metrics.get("value"),
                        "Loss/surrogate": metrics.get("surrogate"),
                        "Loss/learning_rate": metrics["learning_rate"],
                        "Loss/amp_expert_loss": metrics.get("amp_expert_loss"),
                        "Loss/amp_policy_loss": metrics.get("amp_policy_loss"),
                        "Train/student_ratio": metrics["student_valid_ratio"],
                        "Train/handoff_success_rate": metrics["handoff_success_rate"] if attempts else None,
                        # Observed failure endpoints only; censored timeouts stay in JSONL.
                        "Train/student_survival_s": metrics.get("student/completed_survival_s"),
                        "Policy/mean_noise_std": metrics["Policy/mean_noise_std"],
                        "Perf/total_fps": metrics["Perf/total_fps"],
                        "Perf/collection_time": metrics["Perf/collection_time"],
                        "Perf/learning_time": metrics["Perf/learning_time"],
                        "Train/mean_pose_amp_raw": metrics.get("performance/amp_raw_valid"),
                        "Train/mean_pose_amp_gate": metrics.get("performance/tracking_gate"),
                        "Train/mean_pose_amp_bonus": metrics.get("performance/amp_bonus"),
                        "Train/pose_amp_bonus_to_task_reward": metrics.get("pose_amp_bonus_to_task_reward"),
                        "Train/pose_amp_nonzero_fraction": metrics.get("performance/pose_raw_nonzero"),
                        "Train/mean_pose_amp_raw_stand": metrics.get("performance/pose_stand_raw"),
                        "Train/mean_pose_amp_raw_moving": metrics.get("performance/pose_moving_raw"),
                    }
                    if "amp_gradient_penalty" in metrics:
                        scalars["Loss/amp_loss"] = (metrics["amp_expert_loss"] +
                            metrics["amp_policy_loss"] + metrics["amp_gradient_penalty"])
                    ended = torch.cat(self._tb_completed)
                    if ended.numel():
                        # Same completed Student cohort, including timeouts, across
                        # rollout boundaries. Length is Student frames, not Teacher warmup.
                        combined, raw, amp, length, amp_frames = ended.mean(0).cpu().tolist()
                        scalars.update({"Train/mean_reward": combined, "Train/mean_raw_reward": raw,
                                        "Train/mean_episode_length": length})
                        # Only valid Student frames receive the AMP bonus.
                        if self.alg.amp is not None and amp_frames > 0:
                            scalars["Train/mean_pose_amp_reward"] = amp
                    for name in ("carry_lin_vel_tracking", "carry_yaw_vel_tracking", "carry_bilateral_contact", "carry_height_tracking", "carry_soft_grasp",
                                 "lin_vel_z", "ang_vel_xy", "orientation", "dof_acc", "action_rate", "torques",
                                 "dof_vel", "dof_pos_limits", "dof_vel_limits", "torque_limits"):
                        key = "student/mean_step_reward/" + name
                        # Weight reset-batch means by completed Student episode count;
                        # exclude Teacher-only episodes. Match Policy1's per-second rew_*.
                        entries = [torch.stack((torch.as_tensor(info[key], device=self.device),
                                    torch.as_tensor(info["student/episodes_with_student"], device=self.device)))
                                   for info in self._tb_episode_info
                                   if key in info and "student/episodes_with_student" in info]
                        if entries:
                            entries = torch.stack(entries)
                            total, episodes = torch.stack(((entries[:, 0] * entries[:, 1]).sum(),
                                                            entries[:, 1].sum())).cpu().tolist()
                            if episodes > 0:
                                scalars["Episode/rew_" + name] = total / episodes / getattr(self.env, "dt", .02)
                    for tag, value in scalars.items():
                        if value is not None and math.isfinite(value):
                            self.writer.add_scalar(tag, value, self.collection_iteration)
                    self.writer.flush()
                if self.log_dir:
                    with (self.log_dir / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(metrics, sort_keys=True) + "\n")
                if self.collection_iteration % self.terminal_log_interval == 0 or final:
                    self.log(metrics, total_iterations, elapsed_time, eta, final=final)
                if self.log_dir and self.collection_iteration % self.cfg["save_interval"] == 0:
                    self.save(self.log_dir / f"model_{self.collection_iteration}.pt")
                if reached_limit:
                    break
            self.assert_teacher_frozen()
            if self.log_dir and self.collection_iteration % self.cfg["save_interval"] != 0:
                self.save(self.log_dir / f"model_{self.collection_iteration}.pt")
        finally:
            if self.writer:
                self.writer.close()

    def save(self, path):
        self._flush_counts()
        normalizer = self.alg.amp_normalizer
        torch.save(dict(format="vel_track_pose_amp_student_v1", environment_signature=self.environment_signature,
                        training_contract=self.training_contract, train_cfg=self.train_cfg,
                        teacher=self.teacher_identity, student_init=self.student_init,
                        expert=self.alg.motion_buffer.identity if self.alg.motion_buffer else None,
                        model_state_dict=self.alg.actor_critic.state_dict(),
                        amp_state_dict=self.alg.amp.state_dict() if self.alg.amp else None,
                        optimizer_state_dict=self.alg.optimizer.state_dict(),
                        normalizer={k: getattr(normalizer, k) for k in ("mean", "var", "count")} if normalizer else None,
                        collection_iteration=self.collection_iteration,
                        optimizer_updates=self.alg.optimizer_updates, optimizer_steps=self.alg.optimizer_steps,
                        learning_rate=self.alg.learning_rate,
                        teacher_steps=self.teacher_steps, student_steps=self.student_steps,
                        amp_steps=self.amp_steps,
                        handoff_successes=self.handoff_successes, handoff_failures=self.handoff_failures), path)

    def load(self, path):
        checkpoint = read_checkpoint(path)
        validate_command_aware_checkpoint(checkpoint)
        if checkpoint.get("format") != "vel_track_pose_amp_student_v1":
            raise ValueError("Full Student resume requires a vel_track_pose_amp_student_v1 checkpoint; use --student_init_checkpoint for Actor/std weights")
        if checkpoint["training_contract"] != self.training_contract:
            raise ValueError("Student resume observation/AMP contracts differ")
        saved_signature = checkpoint.get("environment_signature")
        if saved_signature is not None and saved_signature != self.environment_signature:
            raise ValueError("Student resume runtime environment signature differs")
        # Old Student exports may carry these runtime checks in scope1_contract.
        # Its synthetic feature descriptions are no longer a loading requirement.
        legacy = checkpoint.get("scope1_contract")
        if saved_signature is None and isinstance(legacy, dict):
            for key, current in self.environment_signature.items():
                if key in legacy and legacy[key] != current:
                    raise ValueError("Student resume runtime environment differs: " + key)
            angles = self.train_cfg.get("environment", {}).get("init_state", {}).get("default_joint_angles")
            if "default_joint_angles" in legacy and legacy["default_joint_angles"] != angles:
                raise ValueError("Student resume default joint angles differ")
        if checkpoint["teacher"]["sha256"] != self.teacher_identity["sha256"]:
            raise ValueError("Student resume frozen Teacher identity differs")
        for key in ("algorithm", "policy", "amp"):
            saved_cfg, current_cfg = checkpoint["train_cfg"][key], self.train_cfg[key]
            if key == "amp":
                saved_cfg = {k: v for k, v in saved_cfg.items() if k != "expert_config"}
                current_cfg = {k: v for k, v in current_cfg.items() if k != "expert_config"}
            if saved_cfg != current_cfg:
                raise ValueError("Student resume configuration differs: " + key)
        for key in ("control", "sim", "init_state", "handoff", "student_rewards", "student_termination", "domain_rand", "asset", "commands", "normalization", "dataset"):
            if checkpoint["train_cfg"].get("environment", {}).get(key) != self.train_cfg.get("environment", {}).get(key):
                raise ValueError("Student resume environment configuration differs: " + key)
        # Reset-window semantics belong to the environment contract; printing
        # reset diagnostics does not. Older exports have no training RSI field.
        def rsi_settings(config):
            settings = config.get("environment", {}).get("pickup_rsi", {})
            return {k: v for k, v in settings.items() if k != "log_resets"} if settings.get("enabled", False) else {}
        if rsi_settings(checkpoint["train_cfg"]) != rsi_settings(self.train_cfg):
            raise ValueError("Student resume environment configuration differs: pickup_rsi")
        def height_settings(config):
            settings = config.get("environment", {}).get("height_command", {})
            return settings if settings.get("enabled", False) else {}
        if height_settings(checkpoint["train_cfg"]) != height_settings(self.train_cfg):
            raise ValueError("Student resume environment configuration differs: height_command")
        if checkpoint["train_cfg"].get("environment", {}).get("temporal_pose_amp", False) != self.temporal_pose_amp:
            raise ValueError("Student resume command sampler differs: temporal_pose_amp")
        expert = self.alg.motion_buffer.identity if self.alg.motion_buffer else None
        if (checkpoint["expert"] is None) != (expert is None):
            raise ValueError("Student resume expert identity differs")
        if checkpoint["expert"] is not None:
            # Allow moving a checkout; source hashes, weights and timing must match.
            saved_expert = {k: v for k, v in checkpoint["expert"].items() if k != "config"}
            if expert is None or saved_expert != {k: v for k, v in expert.items() if k != "config"}:
                raise ValueError("Student resume expert identity differs")
        self.alg.actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
        if self.alg.amp is not None:
            self.alg.amp.load_state_dict(checkpoint["amp_state_dict"], strict=True)
        self.alg.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.alg.amp_normalizer is not None:
            for k, v in checkpoint["normalizer"].items():
                setattr(self.alg.amp_normalizer, k, v.to(self.device))
        self.collection_iteration = checkpoint["collection_iteration"]
        self.alg.optimizer_updates = checkpoint["optimizer_updates"]
        self.alg.optimizer_steps = checkpoint["optimizer_steps"]
        self.alg.learning_rate = checkpoint["learning_rate"]
        self.student_init = checkpoint["student_init"]
        for k in ("teacher_steps", "student_steps", "handoff_successes", "handoff_failures"):
            setattr(self, k, checkpoint[k])
        self.amp_steps = checkpoint.get("amp_steps", 0)
        self._pending_counts.zero_()
        # Simulator state is not restored: resume begins a real Teacher episode.
        self.obs = self.critic_obs = None
        self.storage.clear()
