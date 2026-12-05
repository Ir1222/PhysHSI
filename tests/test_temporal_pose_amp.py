"""Temporal AMP contracts: real references, boundaries, initialization and resume."""
import ast
import copy
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
import yaml

from test_vel_track_pose_amp import ROOT, pose_configuration, pose_motion_class
from test_mixed_handoff_training import actor_critic
from test_height_command import HeightTensorEnvironment
from test_mixed_handoff import MATH, classes_from_source, config_namespace
from legged_gym.mixed_handoff import (sample_commands, sample_temporal_pose_commands,
                                     HandoffState, HandoffSettings)
from rsl_rl.modules.masked_pose_amp import KEEP_INDICES, project_temporal_pose_amp, TemporalPoseValidity
from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import (
    VelTrackPoseAMPOnPolicyRunner, TEMPORAL_TRAINING_CONTRACT, load_student_actor)


def temporal_motion_class():
    pose = pose_motion_class()
    return pose.__init__.__globals__['TemporalPoseAMPMotionLib']


def temporal_configuration(steps=7):
    cfg = pose_configuration(steps=steps)
    cfg['amp'].update(temporal_pose_amp=True, num_obs=540, discriminator_num_obs=540,
                      window_length=10, ratio_random_range=[1., 1.], carrywith_ratio=.7, hold_ratio=.3)
    cfg['environment'] = dict(height_command=dict(enabled=True), temporal_pose_amp=True)
    return cfg


class TemporalEnvironment(HeightTensorEnvironment):
    def step(self, actions):
        result = super().step(actions)
        diag = result[4]['handoff']
        # Student's first post-step follows Teacher frame 2 / 4 respectively.
        diag['first_student_step'] = (diag['executed_phase'] == 1) & (result[-1][:, -1] == torch.tensor([3, 5]))
        return result


class UnconditionedExpert:
    identity = dict(source='test-unconditioned', pose_history=10)

    def get_expert_obs(self, batch_size):
        return torch.randn(batch_size, 540) * .1


class TemporalAMPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_projection_order_masks_each_frame(self):
        raw = torch.arange(2 * 600.).reshape(2, 600)
        expected = torch.stack([raw[:, i*60:(i+1)*60][:, list(KEEP_INDICES)] for i in range(10)], 1)
        torch.testing.assert_close(project_temporal_pose_amp(raw), expected.flatten(1))
        raw.reshape(2, 10, 60)[:, :, 48:54] = float('nan')
        self.assertTrue(torch.isfinite(project_temporal_pose_amp(raw)).all())
        with self.assertRaises(ValueError):
            project_temporal_pose_amp(raw[:, :60])

    def test_opt_in_preserves_height_rewards_physics_ppo_and_old_config(self):
        ns = dict(config_namespace)
        classes_from_source(ROOT / 'legged_gym/legged_gym/envs/g1/carrybox_config.py', ['G1CfgPPO'], ns)
        path = ROOT / 'legged_gym/legged_gym/envs/g1/carrybox_vel_track_pose_amp_config.py'
        classes_from_source(path, ['VelTrackPoseAMPCfg', 'VelTrackPoseAMPTrainingCfg', 'VelTrackPoseAMPCfgPPO'], ns)
        functions = [n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), ns)
        helpers = ROOT / 'legged_gym/legged_gym/utils/helpers.py'
        function = next(n for n in ast.parse(helpers.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'class_to_dict')
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(helpers), 'exec'), ns)
        as_dict = ns['class_to_dict']
        env, cfg = ns['VelTrackPoseAMPTrainingCfg'](), ns['VelTrackPoseAMPCfgPPO']()
        ns['enable_height_command'](env, cfg)
        expected_env, expected_cfg = copy.deepcopy(as_dict(env)), copy.deepcopy(as_dict(cfg))
        ns['enable_temporal_pose_amp'](env, cfg)
        new_env, new_cfg = as_dict(env), as_dict(cfg)
        new_env.pop('temporal_pose_amp')
        self.assertEqual(new_env, expected_env)
        for key in ('algorithm', 'policy'):
            self.assertEqual(new_cfg[key], expected_cfg[key])
        for key in ('pose_style_weight', 'pose_gate_floor', 'expert_config'):
            self.assertEqual(new_cfg['amp'][key], expected_cfg['amp'][key])
        self.assertEqual(new_cfg['runner']['student_init_checkpoint'], None)
        self.assertEqual(new_cfg['runner']['teacher_checkpoint'], expected_cfg['runner']['teacher_checkpoint'])
        self.assertEqual((env.amp.num_obs, env.amp.num_one_step_obs), (600, 60))
        untouched = ns['VelTrackPoseAMPCfgPPO']()
        self.assertEqual(untouched.amp.discriminator_num_obs, 55)
        self.assertFalse(hasattr(untouched.amp, 'temporal_pose_amp'))

    def test_validity_warmup_terminal_and_new_handoff(self):
        validity = TemporalPoseValidity(2, 'cpu')
        no = torch.zeros(2, dtype=torch.bool)
        yes = ~no
        for step in range(10):
            valid = validity.step(yes, yes if step == 9 else no, yes if step == 0 else no, no)
            self.assertEqual(valid.tolist(), [step == 9] * 2)
        self.assertEqual(validity.frames.tolist(), [0, 0])
        for _ in range(10):
            validity.step(yes, no, no, no)
        # New handoff invalidates existing history, even without an episode done.
        self.assertFalse(validity.step(no, no, no, yes).any())
        self.assertFalse(validity.step(yes, no, yes, no).any())

    def test_command_distribution_and_legacy_sampler(self):
        torch.manual_seed(23)
        c = sample_temporal_pose_commands(200000, 'cpu')
        masks = [c[:, 0] == 0, (c[:, 0] > 0) & (c[:, 2] == 0), c[:, 0] < 0, c[:, 2] != 0]
        self.assertTrue((c[:, 1] == 0).all())
        for mask, probability in zip(masks, (.30, .25, .20, .25)):
            self.assertAlmostEqual(mask.float().mean().item(), probability, delta=.004)
        for mask, low, high in ((masks[1], .1, 1.2), (masks[2], -.6, -.1), (masks[3], .4, 1.)):
            self.assertTrue(((c[mask, 0] >= low) & (c[mask, 0] <= high)).all())
        turn = c[masks[3]]
        self.assertTrue(((turn[:, 2].abs() >= .1) & (turn[:, 2].abs() <= .7)).all())
        self.assertAlmostEqual((turn[:, 2] > 0).float().mean().item(), .5, delta=.01)
        self.assertLess(torch.corrcoef(torch.stack((turn[:, 0], turn[:, 2].abs())))[0, 1].abs(), .02)
        old = sample_commands(10000, 'cpu')
        self.assertTrue((old[:, 1] != 0).any())
        self.assertTrue(((old[:, 0] == 0) & (old[:, 2] != 0)).any())
        state = HandoffState(10000, 'cpu', .02, HandoffSettings(student_initial_stand_duration_s=0),
                             command_sampler=sample_temporal_pose_commands)
        state.complete_step(torch.ones(10000), torch.ones(10000, dtype=torch.bool), torch.ones(10000),
                            torch.zeros(10000, dtype=torch.bool), torch.ones(10000))
        state.phase[:] = 1
        state.complete_step(torch.ones(10000), torch.ones(10000, dtype=torch.bool), torch.ones(10000),
                            torch.zeros(10000, dtype=torch.bool), torch.ones(10000))
        self.assertTrue(((state.resample_time >= 4) & (state.resample_time <= 6)).all())
        self.assertTrue((state.student_applied_command.abs() <= torch.tensor([.016, .012, .024]) + 1e-7).all())

    def test_rollout_continuity_initialization_update_resume_and_play(self):
        with tempfile.TemporaryDirectory() as directory:
            teacher_path, saved = Path(directory) / 'teacher.pt', Path(directory) / 'student.pt'
            teacher = actor_critic()
            torch.save(dict(model_state_dict=teacher.state_dict()), teacher_path)
            runner = VelTrackPoseAMPOnPolicyRunner(TemporalEnvironment(), temporal_configuration(),
                teacher_path, expert=UnconditionedExpert())
            self.assertEqual(runner.training_contract, TEMPORAL_TRAINING_CONTRACT)
            torch.testing.assert_close(runner.alg.actor_critic.actor[0].weight[:, :-1], teacher.actor[0].weight)
            self.assertEqual(torch.count_nonzero(runner.alg.actor_critic.actor[0].weight[:, -1]), 0)
            torch.testing.assert_close(runner.alg.actor_critic.std, teacher.std)
            self.assertFalse(torch.equal(runner.alg.actor_critic.critic[0].weight[:, :-1], teacher.critic[0].weight))
            self.assertFalse(runner.alg.optimizer.state)
            self.assertEqual(runner.collection_iteration, 0)
            runner.reset()
            collected = []
            for rollout in range(3):
                with patch('rsl_rl.runners.vel_track_pose_amp_on_policy_runner.classify_pose_mode', side_effect=AssertionError), \
                     patch('rsl_rl.runners.vel_track_pose_amp_on_policy_runner.condition_pose_observation', side_effect=AssertionError):
                    for _ in range(7):
                        runner.collect_step()
                d = runner.storage.data
                collected.append({k: v.clone() for k, v in d.items()})
                if rollout == 0:
                    self.assertFalse(d['amp_valid'].any())
                    self.assertTrue(d['student_valid'].any())
                    torch.testing.assert_close(d['rewards'], torch.tensor([.12, .15]).expand(7, 2))
                runner.storage.compute_returns(.99, .95)
                result = runner.alg.update(runner.storage)
                self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in result.values()))
                if rollout > 0:
                    self.assertIn('amp_gradient_penalty', result)
                runner.collection_iteration += 1
            amp_valid = torch.cat([d['amp_valid'] for d in collected])
            self.assertEqual(amp_valid[:, 0].nonzero().flatten().tolist(), list(range(11, 16)))
            self.assertEqual(amp_valid[:, 1].nonzero().flatten().tolist(), list(range(13, 18)))
            samples = torch.cat([d['amp_observations'] for d in collected])
            self.assertEqual(samples.shape[-1], 540)
            # Valid terminal windows end at pre-reset frame 16 / 18, not reset zeros.
            for row, env, end in ((15, 0, 16), (17, 1, 18)):
                torch.testing.assert_close(samples[row, env].reshape(10, 54)[:, 0], torch.arange(end-9., end+1.))
            runner.assert_teacher_frozen()
            runner.save(saved)
            resumed = VelTrackPoseAMPOnPolicyRunner(TemporalEnvironment(), temporal_configuration(),
                teacher_path, expert=UnconditionedExpert(), initialize=False)
            resumed.load(saved)
            self.assertEqual(resumed.collection_iteration, 3)
            self.assertEqual(resumed.alg.optimizer_steps, runner.alg.optimizer_steps)
            for k, v in runner.alg.amp.state_dict().items():
                torch.testing.assert_close(v, resumed.alg.amp.state_dict()[k])
            actor, spec = load_student_actor(saved)
            self.assertTrue(spec['height_command'])
            self.assertEqual(actor(torch.zeros(2, 739)).shape, (2, 29))
            resumed.reset()
            self.assertEqual(resumed.temporal_validity.frames.sum(), 0)
            with self.assertRaisesRegex(ValueError, 'Teacher only'):
                VelTrackPoseAMPOnPolicyRunner(TemporalEnvironment(), temporal_configuration(), teacher_path,
                                             student_init_checkpoint=saved, expert=UnconditionedExpert())

    def test_temporal_evaluation_classification(self):
        sys.path.insert(0, str(ROOT / 'legged_gym/legged_gym/scripts'))
        from sweep_velocity_tracking import temporal_command_distribution, DEFAULT_GRID, height_cases_from_grid
        for c in ([0, 0, 0], [.1, 0, 0], [1.2, 0, 0], [-.6, 0, 0], [.4, 0, -.7], [1., 0, .1]):
            self.assertEqual(temporal_command_distribution(c), 'in_distribution')
        for c in ([0, 0, .1], [-.6, 0, .2], [.3, 0, .2], [1.2, 0, .2], [0, .2, 0]):
            self.assertEqual(temporal_command_distribution(c), 'ood')
        grid = dict(vx=[0.] + DEFAULT_GRID['vx'], wz=[0.] + DEFAULT_GRID['wz'], height=[.7])
        self.assertEqual(len(height_cases_from_grid(grid, (.68, .79))), 99)


class TemporalExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.lib_class = temporal_motion_class()
        cls.mapping = ROOT / 'legged_gym/resources/config/joint_id.txt'
        cls.names = [line.split()[1] for line in cls.mapping.read_text().splitlines() if line.strip()]
        cls.config = ROOT / 'legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml'
        cls.lib = cls.lib_class(cls.config, cls.mapping, cls.names, 60, 'cpu', .02, .5)

    def test_real_17_reference_lengths_probabilities_and_unconditioned_api(self):
        lib = self.lib
        self.assertEqual(len(lib.length_audit), 17)
        self.assertTrue(all(row['frames'] - 1 >= 10.8 for row in lib.length_audit))
        self.assertFalse(any(row['static_extension'] for row in lib.length_audit))
        entries = yaml.safe_load(self.config.read_text())['motions']
        expected = []
        for group, probability in (('carryWith', .7), ('hold', .3)):
            weights = torch.tensor([entry['weight'] for entry in entries[group]])
            torch.testing.assert_close(lib.motion_weights[group], weights)
            expected.extend((probability * weights / weights.sum()).tolist())
        torch.testing.assert_close(lib.motion_probabilities, torch.tensor(expected))
        torch.manual_seed(9)
        ids, coords = lib.sample_window_coordinates(200000)
        frequency = torch.bincount(ids, minlength=17) / 200000
        torch.testing.assert_close(frequency, lib.motion_probabilities, atol=.003, rtol=0.)
        self.assertAlmostEqual((ids < 10).float().mean().item(), .7, delta=.004)
        self.assertTrue((coords >= 0).all())
        self.assertTrue((coords[:, -1] <= lib.motion_len_tot[ids] - 1).all())
        torch.testing.assert_close(coords[:, 1:] - coords[:, :-1], torch.full((len(ids), 9), 1.2), atol=.0001, rtol=0.)
        self.assertEqual(lib.get_expert_obs(256).shape, (256, 540))
        self.assertTrue(torch.isfinite(lib.get_expert_obs(256)).all())
        with self.assertRaises(TypeError):
            lib.get_expert_obs(2, stand_mode=torch.ones(2))

    def test_known_linear_interpolation_order_projection_and_nondefault_dt(self):
        lib = self.lib_class.__new__(self.lib_class)
        lib.device, lib.fps, lib.control_dt = 'cpu', 60, .025
        lib.motion_probabilities = torch.tensor([.7, .3])
        lib.motion_len_tot = torch.tensor([20, 20])
        lib.motion_start_ids_tot = torch.tensor([0, 20])
        # Unique feature and frame coordinates expose order, mask and clip leakage.
        raw = torch.arange(40.)[:, None] * 100 + torch.arange(60.)
        for name, lo, hi in [('motion_base_height', 0, 1), ('motion_dof_pos', 1, 30),
                             ('motion_end_effector_pos', 30, 45), ('motion_box_pos', 45, 48),
                             ('motion_base_lin_vel', 48, 51), ('motion_base_ang_vel', 51, 54),
                             ('motion_base_rot', 54, 60)]:
            setattr(lib, name, raw[:, lo:hi])
        torch.manual_seed(47)
        ids, coords = lib.sample_window_coordinates(256)
        torch.manual_seed(47)
        actual = lib.get_expert_obs(256).reshape(256, 10, 54)
        expected = (coords + lib.motion_start_ids_tot[ids, None])[:, :, None] * 100 + torch.tensor(KEEP_INDICES)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual[:, 1:, 0] - actual[:, :-1, 0], torch.full((256, 9), 150.), atol=.001, rtol=0.)

    def test_native_policy_feature_coordinates_match_reference_preprocessing(self):
        path = ROOT / 'legged_gym/legged_gym/envs/g1/carrybox.py'
        cls = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef) and n.name == 'LeggedRobot')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'compute_amp_observations')
        ns = dict(torch=torch, quat_rotate_inverse=MATH.quat_rotate_inverse,
                  calc_heading_quat_inv=MATH.calc_heading_quat_inv,
                  quat_mul=MATH.quat_mul, quat_to_tan_norm=MATH.quat_to_tan_norm)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), ns)
        lib = self.lib
        for skill in lib.skills:
            clip = lib.motion_data[skill][0]
            n = 10
            root = torch.zeros(n, 13)
            root[:, :3], root[:, 3:7] = clip['base_position'][:n], clip['base_quat'][:n]
            feet = torch.zeros(n, 2, 3)
            feet[:, :, 2] = (root[:, 2] - clip['base_height'][:n])[:, None]
            box = root.clone()
            box[:, :3] += clip['box_pos_local'][:n]
            links = torch.stack([MATH.quat_rotate_inverse(root[:, 3:7], clip['link_position'][:n, k]) for k in range(5)], 1)
            env = NS(root_states=root, feet_pos=feet, dof_pos=clip['joint_position'][:n],
                     dof_vel=clip['joint_velocity'][:n], amp_obs_joint_id=list(range(29)),
                     box_states=box, rigid_body_states=root[:, None], upper_body_index=0,
                     base_lin_vel=torch.randn(n, 3), base_ang_vel=torch.randn(n, 3),
                     base_quat=root[:, 3:7], end_effector_pos=links.flatten(1), amp_obs_buf=torch.zeros(n, 600),
                     cfg=NS(rewards=NS(thresh_robot2object=.5), amp=NS(num_one_step_obs=60)))
            policy = project_temporal_pose_amp(ns['compute_amp_observations'](env))[:, -54:]
            start = int(lib.motion_start_ids[skill][0])
            features = torch.cat([t[start:start+n] for t in (lib.motion_base_height, lib.motion_dof_pos,
                lib.motion_end_effector_pos, lib.motion_box_pos, lib.motion_base_rot)], -1)
            torch.testing.assert_close(policy, features, atol=1e-6, rtol=1e-6)

    def test_short_clips_static_extension_only_and_disk_unchanged(self):
        lib = self.lib
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            moving = {k: v.clone() if isinstance(v, torch.Tensor) else v
                      for k, v in lib.motion_data['carryWith'][0].items()}
            hold = {k: v[:1].clone() if isinstance(v, torch.Tensor) and v.ndim else v
                    for k, v in lib.motion_data['hold'][0].items()}
            hold['joint_velocity'].zero_()
            torch.save(moving, root / 'carrywith1.pt')
            for name in ('carrywith2.pt', 'carrywith3.pt'):
                torch.save(moving, root / name)
            for name in ('hold_carrywith1.pt', 'hold_carrywith2.pt', 'hold_pickup2.pt', 'hold_pickup3.pt'):
                torch.save(hold, root / name)
            legacy = ROOT / 'legged_gym/resources/config/carrybox_hold_carrywith_amp.yaml'
            before = (root / 'hold_carrywith1.pt').read_bytes()
            expert = self.lib_class(legacy, self.mapping, self.names, 60, 'cpu', .02, .5, motion_root=root)
            self.assertEqual(sum(row['static_extension'] for row in expert.length_audit), 4)
            self.assertTrue(torch.isfinite(expert.get_expert_obs(256)).all())
            self.assertEqual(before, (root / 'hold_carrywith1.pt').read_bytes())
            short_moving = {k: v[:2] if isinstance(v, torch.Tensor) and v.ndim else v for k, v in moving.items()}
            torch.save(short_moving, root / 'carrywith1.pt')
            with self.assertRaisesRegex(ValueError, 'not static HOLD'):
                self.lib_class(legacy, self.mapping, self.names, 60, 'cpu', .02, .5, motion_root=root)


if __name__ == '__main__':
    unittest.main()
