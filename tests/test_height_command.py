"""Height-only contracts using the real command, environment hooks and PPO runner."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

from test_mixed_handoff import ROOT, classes_from_source, environment_fixture
from test_mixed_handoff_training import TensorEnvironment, actor_critic
from test_vel_track_pose_amp import PoseExpert, pose_configuration
from legged_gym.height_command import HeightCommand, append_height
from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import (
    HEIGHT_TRAINING_CONTRACT, VelTrackPoseAMPOnPolicyRunner, load_student_actor, initialize_student)
from rsl_rl.modules import ActorCritic, AMP


def settings(**overrides):
    return NS(**dict(dict(enabled=True, range_m=(.68577286, .78577286), rate_m_s=.05,
                         resampling_time_s=(4., 6.), fixed_height=None), **overrides))


def height_environment():
    env = environment_fixture()
    namespace = dict(env.check_termination.__globals__)
    namespace.update(HeightCommand=HeightCommand, append_height=append_height)
    classes_from_source(ROOT / "legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp.py",
                        ["VelTrackPoseAMP"], namespace)
    env.__class__ = namespace["VelTrackPoseAMP"]
    env.height_command = HeightCommand(2, "cpu", .02, settings())
    env.cfg.student_rewards = NS(carry_lin_vel_sigma=.25, carry_yaw_vel_sigma=.25,
                                carry_height_sigma=.0025, scales=NS(carry_height_tracking=1.))
    env._init_student_carry_buffers()
    env._prepare_student_reward_function()
    env.executed_height = torch.tensor([.7, .75])
    env.executed_target_height = torch.tensor([.7, .75])
    return env


class HeightTensorEnvironment(TensorEnvironment):
    def reset(self):
        actor, critic = super().reset()
        return append_height(actor, torch.zeros(2)), append_height(critic, torch.zeros(2))

    def step(self, actions):
        actor, critic, reward, dones, info, ids, terminal, amp = super().step(actions)
        height = torch.where(self.handoff.phase == 1, .71 + self.t * .001, 0.)
        return (append_height(actor, height), append_height(critic, height), reward, dones,
                info, ids, append_height(terminal, torch.full((len(ids),), .779)), amp)


class HeightCommandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_full_range_sampling_at_gate_all_velocity_modes_and_rate(self):
        n = 10000
        h = HeightCommand(n, "cpu", .02, settings())
        yes, no = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        actual = torch.full((n,), .81)  # Do not clamp handoff to requested range.
        h.complete_step(yes, no, no, actual)
        torch.testing.assert_close(h.applied, actual)
        self.assertLess(h.target.min(), .686)
        self.assertGreater(h.target.max(), .7855)
        # No velocity input: stand, straight, turn and mixed rows all sample height.
        for subset in h.target.reshape(4, -1):
            self.assertLess(subset.min(), .687)
            self.assertGreater(subset.max(), .784)
        self.assertTrue(((h.resample_time >= 4) & (h.resample_time <= 6)).all())
        h.complete_step(no, yes, no, actual)
        torch.testing.assert_close(h.applied, actual - .001)
        h.reset([0, 7])
        self.assertEqual(h.applied[[0, 7]].sum(), 0)
        self.assertEqual(h.target[[0, 7]].sum(), 0)

    def test_action_reward_next_command_and_terminal_before_reset(self):
        env = height_environment()
        env.handoff.phase[:] = 1
        env.handoff.settings.mode = "fixed"
        env.handoff.settings.fixed_command = (.3, .4, .2)
        env.executed_phase = env.handoff.phase.clone()
        env.height_command.applied[:] = env.executed_height
        env.height_command.target[:] = .785
        env.height_command.resample_time[:] = 5.
        env.check_termination()  # Advances NEXT command before computing reward.
        torch.testing.assert_close(env.extras["handoff"]["target_height"], env.executed_target_height)
        self.assertTrue((env.handoff.student_target_command[:, 1] == 0).all())
        self.assertTrue((env.handoff.student_applied_command[:, 1] == 0).all())
        torch.testing.assert_close(env.height_command.applied, env.executed_height + .001)
        expected = torch.exp(-(torch.tensor([.8, .8]) - env.executed_height).square() / .0025)
        torch.testing.assert_close(env._reward_carry_height_tracking(), expected)
        self.assertAlmostEqual(env.student_reward_scales["carry_height_tracking"], .02)
        env.reward_names, env.reward_functions, env.reward_scales = [], [], {}
        env.episode_sums = {}
        env.rew_buf = torch.zeros(2)
        env.executed_phase[1] = 0
        env.compute_reward()
        torch.testing.assert_close(env.rew_buf, torch.tensor([expected[0] * .02, 0.]))
        # Real terminal hook appends before reset; subsequent mutation cannot alter it.
        parent = env.__class__.__mro__[1]
        with patch.object(parent, "compute_termination_observations", return_value=torch.ones(1, 126)):
            terminal = env.compute_termination_observations(torch.tensor([0]))
        env.height_command.reset([0])
        self.assertEqual(terminal.shape, (1, 127))
        self.assertAlmostEqual(terminal[0, -1].item(), .701, places=6)

    def test_history_features_unchanged_and_one_height_appended(self):
        env = height_environment()
        env.height_command.applied[:] = torch.tensor([.7, .78])
        before = env.obs_buf.clone()
        parent = env.__class__.__mro__[1]
        with patch.object(env, "compute_task_observations", return_value=(torch.zeros(2, 15), torch.zeros(2, 15))):
            parent.compute_observations(env)
        torch.testing.assert_close(env.obs_buf[:, :615], before[:, 123:])
        actor, critic = env.get_observations(), env.get_privileged_observations()
        self.assertEqual(actor.shape, (2, 739))
        self.assertEqual(critic.shape, (2, 127))
        torch.testing.assert_close(actor[:, :738], env.obs_buf)
        torch.testing.assert_close(critic[:, :126], env.privileged_obs_buf)
        torch.testing.assert_close(actor[:, -1], env.height_command.applied)
        self.assertEqual(env.obs_buf.shape[-1], 738)

    def test_teacher_default_actor_only_fresh_critic_amp_optimizer_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher, saved = [Path(directory) / n for n in ("teacher.pt", "height.pt")]
            source = actor_critic()
            with torch.no_grad():
                source.std.fill_(.31)
                for value in source.critic.parameters():
                    value.fill_(42.)
            # Teacher Critic/AMP/optimizer payloads must never enter this Student.
            torch.save(dict(model_state_dict=source.state_dict(), amp_state_dict={"invalid": True},
                            optimizer_state_dict={"invalid": True}, iter=17000), teacher)
            cfg = pose_configuration(steps=6)
            cfg["environment"] = dict(height_command=vars(settings()))
            initial = {}

            def create_ac(*args, **kwargs):
                ac = ActorCritic(*args, **kwargs)
                initial["critic"] = copy.deepcopy(ac.critic.state_dict())
                return ac

            def create_amp(*args, **kwargs):
                amp = AMP(*args, **kwargs)
                initial["amp"] = copy.deepcopy(amp.state_dict())
                return amp

            module = "rsl_rl.runners.vel_track_pose_amp_on_policy_runner"
            with patch(module + ".ActorCritic", side_effect=create_ac), patch(module + ".AMP", side_effect=create_amp):
                runner = VelTrackPoseAMPOnPolicyRunner(HeightTensorEnvironment(), cfg, teacher, expert=PoseExpert())
            ac = runner.alg.actor_critic
            self.assertEqual(ac.critic[0].in_features, 127)
            for key, value in initial["critic"].items():
                torch.testing.assert_close(ac.critic.state_dict()[key], value, rtol=0, atol=0)
            for key, value in initial["amp"].items():
                torch.testing.assert_close(runner.alg.amp.state_dict()[key], value, rtol=0, atol=0)
            for key, value in source.actor.state_dict().items():
                actual = ac.actor.state_dict()[key]
                torch.testing.assert_close(actual[:, :738] if key == "0.weight" else actual, value, rtol=0, atol=0)
            self.assertTrue((ac.actor[0].weight[:, -1] == 0).all())
            obs = torch.randn(32, 738)
            for height in (.685773, .735773, .785773):
                torch.testing.assert_close(ac.actor(append_height(obs, torch.full((32,), height))),
                                           source.actor(obs), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(ac.std, source.std, rtol=0, atol=0)
            self.assertFalse(runner.alg.optimizer.state)
            self.assertEqual((runner.collection_iteration, runner.alg.optimizer_updates, runner.alg.optimizer_steps), (0, 0, 0))
            self.assertEqual(runner.teacher[0].in_features, 738)
            self.assertEqual(runner.student_init["sha256"], runner.teacher_identity["sha256"])
            self.assertEqual(runner.student_init["source_type"], "teacher")
            self.assertEqual((runner.student_init["critic"], runner.student_init["amp"]), ("random", "random"))
            runner.learn(1)
            runner.assert_teacher_frozen()
            self.assertEqual(runner.alg.optimizer_updates, 1)
            runner.save(saved)
            # A full resume must not execute either fresh initialization branch.
            with patch(module + ".initialize_student", side_effect=AssertionError("fresh initialization on resume")):
                restored = VelTrackPoseAMPOnPolicyRunner(HeightTensorEnvironment(), cfg, teacher,
                                                        expert=PoseExpert(), initialize=False)
                restored.load(saved)
            self.assertEqual(restored.student_init, runner.student_init)
            self.assertEqual(restored.collection_iteration, 1)
            self.assertEqual(restored.alg.optimizer_updates, 1)
            self.assertTrue(restored.alg.optimizer.state)
            playback, _ = load_student_actor(saved)
            x = append_height(obs, torch.full((32,), .75))
            torch.testing.assert_close(playback(x), ac.actor(x), rtol=0, atol=0)
            restored.train_cfg = copy.deepcopy(cfg)
            restored.train_cfg["environment"]["height_command"]["rate_m_s"] = .1
            with self.assertRaisesRegex(ValueError, "height_command"):
                restored.load(saved)

    def test_teacher_height_std_compatibility_and_invalid_std(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "teacher.pt"
            state = actor_critic().state_dict()
            for std in (None, torch.ones(1), torch.full((29,), float("nan")), torch.zeros(29)):
                with self.subTest(std=std):
                    checkpoint_state = dict(state)
                    if std is None:
                        checkpoint_state.pop("std")
                    else:
                        checkpoint_state["std"] = std
                    torch.save(dict(model_state_dict=checkpoint_state), path)
                    ac = ActorCritic(739, 127, 6, 29, **pose_configuration()["policy"])
                    if std is not None and std.shape == (29,):
                        with self.assertRaisesRegex(ValueError, "finite and positive"):
                            initialize_student(ac, path, append_height=True)
                    else:
                        info = initialize_student(ac, path, append_height=True)
                        torch.testing.assert_close(ac.std, torch.full((29,), .4))
                        self.assertEqual(info["action_std"], "configured init_noise_std")

    def test_student_migration_optimizer_ppo_timeout_save_load_and_strict_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher, source, saved = [Path(directory) / n for n in ("teacher.pt", "source.pt", "height.pt")]
            torch.save(dict(model_state_dict=actor_critic().state_dict()), teacher)
            cfg = pose_configuration(steps=20)
            old = VelTrackPoseAMPOnPolicyRunner(TensorEnvironment(), cfg, teacher, expert=PoseExpert())
            old.save(source)
            cfg = copy.deepcopy(cfg)
            cfg["environment"] = dict(height_command=vars(settings()))
            new = VelTrackPoseAMPOnPolicyRunner(HeightTensorEnvironment(), cfg, teacher,
                                               source, expert=PoseExpert())
            self.assertEqual(new.training_contract, HEIGHT_TRAINING_CONTRACT)
            self.assertFalse(new.alg.optimizer.state)
            actor_obs, critic_obs = torch.randn(16, 738), torch.randn(16, 126)
            for height in (.685773, .735773, .785773):
                torch.testing.assert_close(new.alg.actor_critic.actor(append_height(actor_obs, torch.full((16,), height))),
                                           old.alg.actor_critic.actor(actor_obs), atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(new.alg.actor_critic.critic(append_height(critic_obs, torch.full((16,), height))),
                                           old.alg.actor_critic.critic(critic_obs), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(new.alg.actor_critic.std, old.alg.actor_critic.std, rtol=0, atol=0)
            for key, value in old.alg.amp.state_dict().items():
                torch.testing.assert_close(new.alg.amp.state_dict()[key], value, rtol=0, atol=0)
            new.reset()
            with patch.object(new.alg.actor_critic, "evaluate", side_effect=lambda obs: obs[:, -1:]):
                for _ in range(20):
                    new.collect_step()
            data = new.storage.data
            timeout = data["student_valid"] & data["timeouts"] & ~data["failures"]
            self.assertTrue(timeout.any())
            torch.testing.assert_close(data["next_values"][timeout], torch.full_like(data["next_values"][timeout], .779))
            self.assertTrue((data["next_observations"][:, :, -1][timeout] == 0).all())
            self.assertTrue(data["failures"].any())
            self.assertTrue((data["next_values"][data["failures"]] == 0).all())
            new.storage.compute_returns(new.alg.gamma, new.alg.lam)
            new.alg.update(new.storage)
            self.assertEqual(new.alg.optimizer_updates, 1)
            new.save(saved)
            restored = VelTrackPoseAMPOnPolicyRunner(HeightTensorEnvironment(), cfg, teacher,
                                                    expert=PoseExpert(), initialize=False)
            restored.load(saved)
            self.assertEqual(restored.student_init["optimizer"], "fresh")
            self.assertEqual(restored.alg.optimizer_updates, 1)
            playback, _ = load_student_actor(saved)
            torch.testing.assert_close(playback(append_height(actor_obs, torch.full((16,), .75))),
                                       new.alg.actor_critic.actor(append_height(actor_obs, torch.full((16,), .75))))
            with self.assertRaisesRegex(ValueError, "contracts differ"):
                restored.load(source)
            restored.train_cfg = copy.deepcopy(cfg)
            restored.train_cfg["environment"]["height_command"]["rate_m_s"] = .1
            with self.assertRaisesRegex(ValueError, "height_command"):
                restored.load(saved)
            with self.assertRaisesRegex(ValueError, "Student checkpoint"):
                VelTrackPoseAMPOnPolicyRunner(HeightTensorEnvironment(), cfg, teacher, teacher, expert=PoseExpert())


if __name__ == "__main__":
    unittest.main()
