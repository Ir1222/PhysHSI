"""Configuration for the continuous frozen-Teacher / Student task."""

from .carrybox_config import G1Cfg, G1CfgPPO


class VelTrackPoseAMPCfg(G1Cfg):

    class env(G1Cfg.env):
        num_envs = 1
        episode_length_s = 60
        test = True

    class asset(G1Cfg.asset):

        class box(G1Cfg.asset.box):
            reset_mode = "default"
            ground_level_platforms = False

    class domain_rand(G1Cfg.domain_rand):
        disturbance = False
        delay = False
        push_robots = False

    class handoff:
        height = 0.72
        stable_duration_s = 0.3
        student_initial_stand_duration_s = 0.5
        rates = (0.8, 0.6, 1.2)
        mode = "mixed"
        fixed_command = (0.0, 0.0, 0.0)
        contact_force = 1.0
        hand_box_margin = 0.08
        min_clearance = 0.01

    class diagnostics:
        detailed = False  # Opt in for Viewer CSV / detailed reward debugging.

    class height_command:
        enabled = False  # --height_command opts in; existing tasks retain their contract.
        range_m = (0.6857728600502014, 0.7857728600502014)
        rate_m_s = 0.05
        resampling_time_s = (4.0, 6.0)
        fixed_height = None  # Playback override, independent of velocity mode.
        reward_scale = 1.0
        reward_sigma = 0.0025  # m^2: exp(-(pelvis_height - executed_height)^2 / sigma)

    class student_rewards:
        class scales:
            carry_lin_vel_tracking = 3.0
            carry_yaw_vel_tracking = 2.5
            carry_bilateral_contact = 0.5
            lin_vel_z = -1.0
            ang_vel_xy = -0.05
            orientation = -1.0
            dof_acc = -1e-7
            action_rate = -0.03
            torques = -1e-4
            dof_vel = -2e-4
            dof_pos_limits = -5.0
            dof_vel_limits = -1e-3
            torque_limits = -0.03

        carry_lin_vel_sigma = 0.25  # (m/s)^2, pelvis heading frame
        carry_yaw_vel_sigma = 0.25  # (rad/s)^2, world-Z yaw rate

    class student_termination:
        box_drop_height = 0.15  # Rotated box bottom above ground, m
        robot_box_max_distance = 1.0  # Pelvis-to-box XY distance, m
        grasp_loss_grace_s = 0.3  # s of complete filtered contact loss
        box_tilt_termination_deg = 70.0
        terminate_box_tilt = False  # Existing successful handoff can exceed 70 degrees.


class VelTrackPoseAMPTrainingCfg(VelTrackPoseAMPCfg):
    """Candidate D; Viewer and original carrybox retain full Approach resets."""
    class env(VelTrackPoseAMPCfg.env):
        num_envs = G1Cfg.env.num_envs
        episode_length_s = 30.0
        test = False

    class asset(VelTrackPoseAMPCfg.asset):
        class box(VelTrackPoseAMPCfg.asset.box):
            reset_mode = "random"
            skill = ["pickUp"]
            skill_init_prob = [1.0]

    class pickup_rsi:
        enabled = True
        window = "contact"  # "full" delegates to the original full-clip sampler.
        contact_window_s = (-0.2, 0.2)
        log_resets = False

    class handoff(VelTrackPoseAMPCfg.handoff):
        stable_duration_s = 0.1
        student_initial_stand_duration_s = 0.0


class VelTrackPoseAMPCfgPPO(G1CfgPPO):
    runner_class_name = "VelTrackPoseAMPOnPolicyRunner"

    class algorithm(G1CfgPPO.algorithm):
        learning_rate = 2e-4  # Carry12 velocity-tracking baseline
        value_smoothness_coef = .1
        smoothness_upper_bound = 1.
        smoothness_lower_bound = .1
        amp_batch_size = 256

    class runner(G1CfgPPO.runner):
        algorithm_class_name = "MixedHandoffPPO"
        num_steps_per_env = 100
        max_iterations = G1CfgPPO.runner.max_iterations
        max_optimizer_updates = None  # No extra limit on nonempty rollout updates.
        terminal_log_interval = 100
        save_interval = 500
        experiment_name = "vel_track_pose_amp"
        run_name = "pose_amp_v1"
        teacher_checkpoint = "{LEGGED_GYM_ROOT_DIR}/logs/minimal_carrybox/Oct25_19-58-13_loco_pickup_hold_resume/model_17000.pt"
        student_init_checkpoint = None  # Same pretrained Actor/std as Teacher.
        collect_only = False
        detailed_handoff_events = False

    class amp:
        enabled = True
        num_obs = 54
        num_one_step_obs = 54
        window_length = 1
        discriminator_num_obs = 55  # 54D pose + one Stand(1)/Moving(0) condition.
        pose_style_weight = 2.5  # dt * 2.5 * gate=1 = 0.05 * pose_raw
        pose_gate_floor = 1.0
        stand_linear_threshold = 0.05
        stand_yaw_threshold = 0.05
        use_normalizer = False
        expert_config = "{LEGGED_GYM_ROOT_DIR}/resources/config/carrybox_hold_carrywith_amp.yaml"


def enable_height_command(env_cfg=None, train_cfg=None):
    """Minimal experiment overlay on the verified Nov03 configuration."""
    if env_cfg is not None:
        env_cfg.height_command.enabled = True
        env_cfg.student_rewards.scales.carry_height_tracking = env_cfg.height_command.reward_scale
        env_cfg.student_rewards.carry_height_sigma = env_cfg.height_command.reward_sigma
    if train_cfg is not None:
        train_cfg.runner.run_name = "pose_amp_v1_height_min"
        train_cfg.amp.expert_config = "{LEGGED_GYM_ROOT_DIR}/resources/config/carrybox_pose_amp_r1_expanded_height.yaml"


def enable_temporal_pose_amp(env_cfg=None, train_cfg=None):
    """Independent opt-in overlay; preserve native 600D environment AMP history."""
    enable_height_command(env_cfg, train_cfg)
    if env_cfg is not None:
        env_cfg.temporal_pose_amp = True
    if train_cfg is not None:
        train_cfg.runner.run_name = "temporal_pose_amp_v2"
        train_cfg.amp.temporal_pose_amp = True
        train_cfg.amp.num_one_step_obs = 54
        train_cfg.amp.window_length = 10
        train_cfg.amp.num_obs = 540
        train_cfg.amp.discriminator_num_obs = 540
        train_cfg.amp.use_normalizer = False
        train_cfg.amp.carrywith_ratio = .70
        train_cfg.amp.hold_ratio = .30
        train_cfg.amp.ratio_random_range = [1., 1.]


def configure_command_aware_playback(env_cfg, checkpoint):
    enable_command_aware(env_cfg=env_cfg)
    rewards = checkpoint["train_cfg"]["environment"]["student_rewards"]
    for name, value in rewards.items():
        if name == "scales":
            for term, coefficient in value.items():
                setattr(env_cfg.student_rewards.scales, term, coefficient)
        else:
            setattr(env_cfg.student_rewards, name, value)


def enable_command_aware(env_cfg=None, train_cfg=None):
    enable_decoupled_grasp(env_cfg, train_cfg)
    if env_cfg is not None:
        env_cfg.command_aware = True
        env_cfg.height_command.reward_scale = 3.
        env_cfg.student_rewards.scales.carry_height_tracking = 3.
        env_cfg.student_rewards.scales.carry_yaw_error = -1.
        env_cfg.student_rewards.yaw_huber_error_scale = .25
        env_cfg.student_rewards.zero_yaw_threshold = .05
        env_cfg.student_rewards.zero_yaw_multiplier = 2.
    if train_cfg is not None:
        name = "temporal_pose_amp_v4_command_aware"
        train_cfg.runner.run_name = name
        train_cfg.amp.expert_config = "{LEGGED_GYM_ROOT_DIR}/resources/config/" + name + ".yaml"
        train_cfg.amp.command_aware = True
        train_cfg.amp.pose_gate_floor = .5
        train_cfg.amp.discriminator_num_obs = 549


def enable_decoupled_grasp(env_cfg=None, train_cfg=None, stationary_height_only=True):
    enable_temporal_pose_amp(env_cfg, train_cfg)
    if env_cfg is not None:
        env_cfg.decoupled_grasp = True
        env_cfg.stationary_height_only = stationary_height_only
        env_cfg.height_command.reward_scale = 1.5
        scales = env_cfg.student_rewards.scales
        scales.carry_height_tracking = env_cfg.height_command.reward_scale
        scales.carry_lin_vel_tracking = 3.
        scales.carry_yaw_vel_tracking = 4.
        scales.carry_bilateral_contact = 1.
        scales.carry_soft_grasp = 1.
    if train_cfg is not None:
        train_cfg.runner.run_name = "temporal_pose_amp_v3_decoupled_grasp"
        train_cfg.amp.expert_config = "{LEGGED_GYM_ROOT_DIR}/resources/config/temporal_pose_amp_v3_decoupled_grasp.yaml"
