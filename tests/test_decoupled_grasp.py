import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import yaml

from legged_gym.decoupled_command import (
    StudentCommandScheduler, NOMINAL_HEIGHT, HOLD, HEIGHT, FORWARD, SLOW, BACKWARD,
    LEFT, RIGHT, BRAKE, RESTORE)
from legged_gym.height_command import HeightCommand
from legged_gym.mixed_handoff import HandoffSettings, HandoffState
from legged_gym.soft_grasp import SoftGraspRegion, rotate

ROOT = Path(__file__).resolve().parents[1]


def scheduler(n=1, device="cpu"):
    h = HeightCommand(n, device, .02, SimpleNamespace(range_m=(.68577286, .78577286),
                      fixed_height=None, resampling_time_s=(4, 6), rate_m_s=.05))
    state = HandoffState(n, device, .02, HandoffSettings(student_initial_stand_duration_s=0.))
    state.external_commands = True
    return StudentCommandScheduler(state, h)


class DecoupledCommandTests(unittest.TestCase):
    def test_mixed_targets(self):
        torch.manual_seed(19)
        s = scheduler(50000)
        s.height.target.fill_(.702)
        s._select(torch.arange(len(s.mode)))
        p = torch.bincount(s.mode) / len(s.mode)
        torch.testing.assert_close(p, s.probabilities, rtol=0, atol=.007)
        vx, vy, yaw = s.state.student_target_command.T
        self.assertFalse(vy.any())
        for mode, low, high in ((HOLD, 0, 0), (HEIGHT, 0, 0), (FORWARD, .4, 1.2),
                                (SLOW, .1, .4), (BACKWARD, -.6, -.1), (LEFT, .4, 1), (RIGHT, .4, 1)):
            ids = s.mode == mode
            self.assertTrue(((vx[ids] >= low) & (vx[ids] <= high)).all())
            if mode < LEFT:
                self.assertFalse(yaw[ids].any())
            else:
                signed = yaw[ids] * (1 if mode == LEFT else -1)
                self.assertTrue(((signed >= .1) & (signed <= .7)).all())
        self.assertTrue((s.height.target[s.mode == HOLD] == .702).all())
        self.assertTrue((s.height.target[s.mode >= FORWARD] == NOMINAL_HEIGHT).all())
        h = s.height.target[s.mode == HEIGHT]
        self.assertTrue(.685772 <= h.min() < .686 and .785 < h.max() <= .785773)
        self.assertTrue(((s.dwell >= 4) & (s.dwell <= 6)).all())

    def run_sequence(self, device):
        torch.manual_seed(42)
        s = scheduler(4, device)
        s.enable_evaluation_sequence()
        yes = torch.ones(4, device=device, dtype=torch.bool)
        no = ~yes
        pelvis = torch.full((4,), .772, device=device)
        s.advance(yes, no, no, pelvis)
        torch.testing.assert_close(s.height.applied, pelvis)
        observed = set()
        steady_duration = torch.zeros_like(pelvis)
        for _ in range(900):
            v, h = s.state.student_applied_command.clone(), s.height.applied.clone()
            stage = s.sequence_stage.clone()
            steady = (v == s.state.student_target_command).all(-1) & (h == s.height.target)
            steady_duration += .02 * steady
            s.advance(no, yes, no, pelvis)
            change = stage != s.sequence_stage
            if change.any():
                self.assertTrue(((steady_duration[change] >= 4 - 1e-5) &
                                 (steady_duration[change] <= 6.021)).all())
                steady_duration[change] = 0
            next_v, next_h = s.state.student_applied_command, s.height.applied
            self.assertTrue(((next_v - v).abs() <= s.velocity_step + 1e-6).all())
            self.assertTrue(((next_h - h).abs() <= .001001).all())
            adjusted = h != next_h
            self.assertFalse(v[adjusted].any() or next_v[adjusted].any())
            self.assertTrue((next_h[next_v.ne(0).any(-1)] == NOMINAL_HEIGHT).all())
            observed.update(s.executed_mode.tolist())
            if ((s.sequence_stage == 2) & (next_v[:, 0] == .6)).all():
                break
        else:
            self.fail("Sequence did not complete")
        self.assertTrue({BRAKE, HEIGHT, RESTORE, FORWARD}.issubset(observed))
        # Done rows freeze both applied commands before the terminal snapshot.
        done = torch.tensor([True, False, True, False], device=device)
        snapshot = torch.cat((next_v, next_h[:, None]), -1)
        s.advance(no, yes, done, pelvis)
        torch.testing.assert_close(snapshot[done], torch.cat((next_v, next_h[:, None]), -1)[done])
        s.state.reset(done)
        s.height.reset(done)
        s.reset(done)
        self.assertTrue((s.sequence_stage[done] == -1).all())
        self.assertFalse(s.height.applied[done].any() or s.dwell[done].any())
        self.assertTrue((s.sequence_stage[~done] == 2).all())

    def test_transition_sequence(self):
        self.run_sequence("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_transition_sequence_cuda(self):
        self.run_sequence("cuda")

    def test_height_reward_excludes_locomotion_even_at_zero_crossing(self):
        from legged_gym.decoupled_command import height_tracking_active, MODE_NAMES
        modes = torch.arange(len(MODE_NAMES))
        velocity = torch.zeros(len(modes), 3)
        self.assertEqual(height_tracking_active(modes, velocity).nonzero().flatten().tolist(), [HOLD, HEIGHT, RESTORE])
        velocity[:, 0] = .016
        self.assertFalse(height_tracking_active(modes, velocity).any())

    def test_stalled_transition_identifies_environment(self):
        s = scheduler()
        s.state.phase.fill_(1)
        s.height.applied.fill_(.7)
        s.height.target.fill_(.75)
        s.dwell.fill_(5)
        s.transition_time.fill_(8)
        with self.assertRaisesRegex(RuntimeError, r"exceeded 8s: env=\[0\]"):
            s.advance(torch.tensor([False]), torch.tensor([True]), torch.tensor([False]), s.height.applied)


class GraspTests(unittest.TestCase):
    def test_geometry_uses_scaled_rotated_box_and_both_palms(self):
        region = SoftGraspRegion("cpu")
        box = torch.tensor([[1., 2., 3., .5, .5, .5, .5]])
        size = torch.tensor([[.34, .24, .3]])
        palms = torch.zeros(1, 2, 7)
        palms[..., 6] = 1
        q = box[:, None, 3:7].expand(-1, 2, -1)
        local = region.center * size[:, None] / 2
        def score(local):
            palms[..., :3] = box[:, None, :3] + rotate(q, local) - region.proxy
            return region.measure(palms, box, size)
        self.assertEqual(score(local)[0], 1)
        local[0, 1, 2] += .015
        self.assertEqual(score(local)[0], 1)
        local[0, 0, 1] -= .037
        reward, error, wrong = score(local)
        self.assertTrue(0 < reward < 1 and not wrong.any())
        self.assertAlmostEqual(error[0, 0].item(), .025, places=6)
        local[0, 0, 1] *= -1
        self.assertEqual(score(local)[0], 0)

    def test_sampling_archive_matches_native_probability_formula(self):
        name = "temporal_pose_amp_v3_decoupled_grasp"
        directory = ROOT / "legged_gym/resources/config"
        new = yaml.safe_load((directory / (name + ".yaml")).read_text())["motions"]
        old = yaml.safe_load((directory / "carrybox_pose_amp_r1_expanded_height.yaml").read_text())["motions"]
        audit = json.loads((ROOT / "evaluation" / name / "expert_windows.json").read_text())
        rows = {r["file"]: r for r in audit["clips"]}
        self.assertEqual(len(rows), 17)
        for group, mass in (("carryWith", .7), ("hold", .3)):
            self.assertEqual([r["sha256"] for r in old[group]], [r["sha256"] for r in new[group]])
            for r in new[group]:
                expected = mass * r["weight"] / sum(x["weight"] for x in new[group])
                self.assertAlmostEqual(rows[r["file"]]["probability"], expected)
        for k, p in zip(("legacy_hold", "height", "forward", "slow", "backward", "left", "right"),
                        (.15, .15, .2, .08, .22, .1, .1)):
            self.assertAlmostEqual(audit["category_mass"][k], p)
