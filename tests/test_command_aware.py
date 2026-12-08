import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from test_vel_track_pose_amp import ROOT, pose_motion_class
from legged_gym.command_aware import ConditionalHistory, command_pool, tracking_gate, yaw_huber
from legged_gym.height_command import height_features
from legged_gym.pelvis_height import SoleHeightEstimator
from rsl_rl.modules import ActorCritic, AMP
from rsl_rl.modules.masked_pose_amp import add_gated_pose_reward, project_temporal_pose_amp
from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import (
    initialize_command_aware_student,
    STATIONARY_HEIGHT_CONTRACT,
)


CFG = ROOT / "legged_gym/resources/config/temporal_pose_amp_v4_command_aware.yaml"
CONFIG = yaml.safe_load(CFG.read_text())
SETTINGS = CONFIG["v4"]
BOUNDS = SETTINGS["height_edges"][::3]


class CommandAwareTests(unittest.TestCase):
    def test_actual_bank_and_mirror_support(self):
        cls = pose_motion_class().__init__.__globals__["CommandAwareMotionLib"]
        mapping = CFG.parent / "joint_id.txt"
        lib = cls(
            CFG, mapping, [l.split()[1] for l in mapping.read_text().splitlines()], 60, "cpu", 0.02, 0.7
        )
        want = lib.table[torch.arange(512) % 8]
        expert = lib.get_expert_obs(len(want), want[:, :6], want[:, 6:])
        torch.testing.assert_close(want, expert[:, 540:])
        self.assertEqual(expert.shape, (512, 549))
        self.assertTrue(torch.isfinite(expert).all())
        with self.assertRaisesRegex(ValueError, "Invalid policy"):
            lib.get_expert_obs(512, want[:, :6], torch.ones_like(want[:, 6:]))
        with np.load((CFG.parent / SETTINGS["manifest"]).parent / "windows.npz") as data:
            index, mass = data["index"], data["probability"]
            for i in range(8):
                mask = index[:, 3] == i
                self.assertAlmostEqual(mass[mask].sum(), 1.0)
                if i in (6, 7):
                    self.assertAlmostEqual(mass[mask & (index[:, 1] == 0)].sum(), 0.5)
                if i == 6:
                    np.testing.assert_allclose(np.sort(mass[mask]), np.sort(mass[index[:, 3] == 7]))
            # Reproduce each requested pool's first inverse-CDF draw from its
            # actual clip coordinate. This also checks chronological interpolation.
            from unittest.mock import patch

            with patch.object(torch, "rand", return_value=torch.zeros(8, dtype=torch.float64)):
                result = lib.get_expert_obs(8, lib.table[:, :6], lib.table[:, 6:])
            upper = torch.nextafter(torch.ones(8, dtype=torch.float64), torch.zeros(8, dtype=torch.float64))
            with patch.object(torch, "rand", return_value=upper):
                last = lib.get_expert_obs(8, lib.table[:, :6], lib.table[:, 6:])
            for pool in range(8):
                start = int(index[index[:, 3] == pool, 2][0])
                end = int(index[index[:, 3] == pool, 2][-1])
                torch.testing.assert_close(last[pool, :54], lib.frames[end])
                spacing = torch.arange(10) * 1.2
                lower = spacing.floor().long()
                expected = torch.lerp(
                    lib.frames[start + lower], lib.frames[start + lower + 1], (spacing - lower)[:, None]
                )
                torch.testing.assert_close(result[pool, :540], expected.flatten())
        self.assertEqual(project_temporal_pose_amp(torch.zeros(3, 600)).shape, (3, 540))

    def test_generated_bank_columns_agree_with_v3_projection(self):
        mapping = CFG.parent / "joint_id.txt"
        names = [line.split()[1] for line in mapping.read_text().splitlines()]
        inherited = pose_motion_class()(CFG, mapping, names, 60, "cpu", 0.02, 0.7)
        legacy_pose = torch.cat((
            inherited.motion_base_height, inherited.motion_dof_pos,
            inherited.motion_end_effector_pos, inherited.motion_box_pos, inherited.motion_base_rot,
        ), -1)
        entries = sum(CONFIG["motions"].values(), [])
        folder = (CFG.parent / SETTINGS["manifest"]).parent
        with np.load(folder / "windows.npz") as bank:
            for source, mirrored, offset, length in bank["clips"]:
                if mirrored or entries[source]["source_kind"] != "generated":
                    continue
                first = inherited.motion_start_ids_tot[source].item()
                actual = torch.from_numpy(bank["frames"][offset:offset + length])
                with self.subTest(clip=entries[source]["file"]):
                    torch.testing.assert_close(actual, legacy_pose[first:first + length], atol=2e-5, rtol=0)

    def test_applied_conditions_and_ood(self):
        commands = torch.tensor(
            [
                [0, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
                [0.6, 0, 0],
                [0.3, 0, 0],
                [-0.3, 0, 0],
                [0.6, 0, 0.3],
                [0.6, 0, -0.3],
                [-0.3, 0, 0.3],
                [0.6, 0.1, 0],
                [0, 0, 0.5],
            ]
        )
        h = torch.tensor([BOUNDS[0], sum(BOUNDS) / 2, BOUNDS[1]] + [0.0] * 8)
        pool = command_pool(commands, h, torch.tensor([0, 1, 1, 2, 3, 4, 5, 6, 10, 10, 10]), SETTINGS)
        self.assertEqual(pool.tolist(), [0, 1, 2, 3, 4, 5, 6, 7, -1, -1, -1])
        residual = torch.full((1, 3), SETTINGS["command_tolerance"] / 2)
        self.assertEqual(command_pool(residual, h[:1], torch.tensor([0]), SETTINGS).item(), 0)

    def test_history_terminal_reset_ownership_and_height_bin(self):
        history = ConditionalHistory(1, "cpu")
        done = torch.tensor([False])
        diag = dict(
            executed_command=torch.zeros(1, 3),
            executed_height=torch.tensor([0.70]),
            command_mode=torch.tensor([1]),
            first_student_step=done,
            handoff_trigger=done,
        )

        def step(owned=True, terminal=False):
            return history.observe(
                torch.zeros(1, 540), diag, torch.tensor([owned]), torch.tensor([terminal]), SETTINGS
            )[1].item()

        self.assertFalse(step(False))
        self.assertFalse(any(step() for _ in range(9)))
        self.assertTrue(step())
        diag["executed_height"] += 0.025
        self.assertFalse(any(step() for _ in range(9)))
        self.assertTrue(step(terminal=True))
        self.assertFalse(step())

    def test_rewards(self):
        x = torch.tensor([0.0, 0.0, 0.3, -0.3, -0.3, 0.3, 0.3])
        y = torch.tensor([0.0, 0.3, 0.3, -0.3, 0.3, -0.3, -0.9])
        huber = yaw_huber(x, y, 0.25, 0.05, 2.0)
        self.assertEqual(huber[[0, 2, 3]].tolist(), [0.0] * 3)
        self.assertEqual(huber[4], huber[5])
        self.assertGreater(huber[6], huber[5])
        self.assertEqual(huber[1], 2 * yaw_huber(x[2:3], y[:1], 0.25, 0.05, 2.0)[0])
        diag = dict(
            executed_height=torch.tensor([0.7, 0.0, 0.7]),
            pelvis_ground_height=torch.tensor([0.7, 0.8, 0.75]),
            height_command_active=torch.tensor([True, False, True]),
        )
        diag["student/linear_tracking_error"] = torch.tensor([0.0, 0.25, 0.1])
        diag["student/yaw_tracking_error"] = torch.tensor([0.0, 0.5, 0.3])
        rewards = SimpleNamespace(
            carry_height_sigma=0.0025, carry_lin_vel_sigma=0.25, carry_yaw_vel_sigma=0.25
        )
        gate = tracking_gate(diag, rewards, 0.5)
        self.assertEqual(gate[0], 1.0)
        self.assertEqual(diag["q_height"][1], 1.0)
        torch.testing.assert_close(diag["q_height"][2], torch.tensor(np.exp(-1), dtype=torch.float32))
        self.assertTrue(((gate >= 0.5) & (gate <= 1)).all())
        task = torch.tensor([2.0, 3.0, 4.0])
        total, bonus = add_gated_pose_reward(
            task, torch.ones(3), gate, torch.tensor([True, True, False]), 0.02, 2.5
        )
        torch.testing.assert_close(total, task + bonus)
        self.assertAlmostEqual(bonus[0].item(), 0.05)
        self.assertEqual(bonus[2], 0.0)

    def test_fixed_label_gradient_penalty(self):
        model = AMP(549, 0, hidden_dims=[8], device="cpu", condition_dim=9)
        with torch.no_grad():
            model.trunk[0].weight[:, :540].zero_()
            model.trunk[0].weight[:, 540:].fill_(1.0)
        obs = torch.ones(5, 549)
        self.assertEqual(model.compute_grad_pen(obs, obs).item(), 0.0)

    def test_fk_height_cycle_and_actor_migration(self):
        mapping = (CFG.parent / "joint_id.txt").read_text().splitlines()
        fk = SoleHeightEstimator(
            CFG.parents[1] / "robots/g1/urdf/g1_29dof.urdf", [l.split()[1] for l in mapping], "cpu"
        )
        clip = torch.load(
            CFG.parent / CONFIG["dataset_root"] / "carry_reference_round1/r1_height_cycle.pt",
            weights_only=True,
        )
        from scipy.spatial.transform import Rotation

        gravity = Rotation.from_quat(clip["base_quat"]).inv().apply([0, 0, -1])
        estimate = fk(clip["joint_position"], torch.tensor(gravity, dtype=torch.float32))
        self.assertLess((estimate - clip["base_position"][:, 2]).abs().max(), 0.002)
        torch.manual_seed(3)
        old, new = (
            ActorCritic(a, c, 6, 29, actor_hidden_dims=[48, 32], critic_hidden_dims=[16])
            for a, c in [(739, 127), (741, 129)]
        )
        critic = {k: v.clone() for k, v in new.critic.state_dict().items()}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(
                dict(
                    training_contract=STATIONARY_HEIGHT_CONTRACT,
                    format="vel_track_pose_amp_student_v1",
                    model_state_dict=old.state_dict(),
                    teacher=dict(sha256="teacher"),
                    collection_iteration=17,
                ),
                path,
            )
            initialize_command_aware_student(new, path, BOUNDS, "teacher")
        h = torch.tensor([0.0, BOUNDS[0], sum(BOUNDS) / 2, BOUNDS[1]])
        obs = torch.randn(4, 738)
        features = height_features(h, h + 0.02, BOUNDS)
        torch.testing.assert_close(features[0], torch.zeros(3))
        torch.testing.assert_close(features[:, 1], torch.tensor([0.0, -1.0, 0.0, 1.0]), atol=2e-6, rtol=0)
        torch.testing.assert_close(
            old.actor(torch.cat((obs, h[:, None]), 1)),
            new.actor(torch.cat((obs, features), 1)),
            atol=1e-6,
            rtol=0,
        )
        for k, v in new.critic.state_dict().items():
            torch.testing.assert_close(v, critic[k])
        torch.testing.assert_close(old.std, new.std)


if __name__ == "__main__":
    unittest.main()
