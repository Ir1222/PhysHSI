import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
import yaml

from legged_gym.decoupled_command import (
    StudentCommandScheduler, NOMINAL_HEIGHT, HOLD, HEIGHT, FORWARD, SLOW, BACKWARD,
    LEFT, RIGHT, BRAKE, RESTORE, RAMP, StationaryHeightCommandScheduler, height_tracking_active)
from legged_gym.height_command import HeightCommand
from legged_gym.mixed_handoff import HandoffSettings, HandoffState
from legged_gym.soft_grasp import SoftGraspRegion, rotate

ROOT = Path(__file__).resolve().parents[1]


def scheduler(n=1, device="cpu", cls=StudentCommandScheduler):
    h = HeightCommand(n, device, .02, SimpleNamespace(range_m=(.68577286, .78577286),
                      fixed_height=None, resampling_time_s=(4, 6), rate_m_s=.05))
    state = HandoffState(n, device, .02, HandoffSettings(student_initial_stand_duration_s=0.))
    state.external_commands = True
    return cls(state, h)


class DecoupledCommandTests(unittest.TestCase):
    def test_velocity_only_starts_without_restore_and_height_reanchors_at_stop(self):
        s = scheduler(3, cls=StationaryHeightCommandScheduler)
        yes = torch.ones(3, dtype=torch.bool)
        no = ~yes
        s.state.settings.mode = "fixed"
        s.state.set_fixed_commands([[.8, 0., -.65], [.8, 0., .65], [-.4, 0., 0.]])
        s.height.set_fixed_heights([.69, .70, .71])
        pelvis = torch.tensor([.3732, 1.1268, .74])
        s.advance(yes, no, no, pelvis)
        self.assertTrue((s.executed_mode == RAMP).all())
        for _ in range(54):
            self.assertFalse(s.height.target.any() or s.height.applied.any())
            self.assertFalse(height_tracking_active(s.executed_mode, s.state.student_applied_command).any())
            s.advance(no, yes, no, pelvis)
        self.assertEqual(s.executed_mode.tolist(), [RIGHT, LEFT, BACKWARD])
        s.dwell.zero_()
        s.state.set_fixed_commands([[0., 0., 0.]] * 3)
        for _ in range(55):
            previously_active = s.height.applied != 0
            previous_height = s.height.applied.clone()
            pelvis = torch.tensor([.752, .758, .77])
            s.advance(no, yes, no, pelvis)
            moving = s.state.student_applied_command.ne(0).any(-1)
            self.assertFalse(s.height.applied[moving].any())
            self.assertTrue((s.executed_mode[moving] == BRAKE).all())
            entered = ~moving & ~previously_active
            torch.testing.assert_close(s.height.applied[entered], pelvis[entered])
            self.assertTrue(((s.height.applied - previous_height).abs()[previously_active] <= .001001).all())
        self.assertTrue((s.executed_mode == HEIGHT).all())
        self.assertTrue((s.height.applied < pelvis).all())
        terminal_height = s.height.applied.clone()
        done = torch.tensor([True, False, False])
        s.dwell.zero_()
        s.state.set_fixed_commands([[.6, 0., 0.]] * 3)
        s.advance(no, yes, done, pelvis)
        self.assertEqual(s.height.applied[0], terminal_height[0])
        self.assertTrue((s.state.student_applied_command[~done, 0] > 0).all())
        self.assertFalse(s.height.applied[~done].any())
        s.reset(done)
        s.state.reset(done)
        s.height.reset(done)
        self.assertFalse(s.height.applied.any())

    def test_hold_after_walk_uses_height_at_stop(self):
        s = scheduler(cls=StationaryHeightCommandScheduler)
        yes = torch.tensor([True])
        s.state.settings.mode = "fixed"
        s.state.settings.fixed_command = (.5, 0., 0.)
        s.advance(yes, ~yes, ~yes, torch.tensor([.71]))
        s.state.settings.fixed_command = (0., 0., 0.)
        s.dwell.zero_()
        s.advance(~yes, yes, ~yes, torch.tensor([.762]))
        self.assertEqual(s.executed_mode.item(), HOLD)
        torch.testing.assert_close(s.height.applied, torch.tensor([.762]))
        torch.testing.assert_close(s.height.target, s.height.applied)

    def test_velocity_only_sequence_leaves_low_hold_immediately(self):
        s = scheduler(cls=StationaryHeightCommandScheduler)
        s.enable_evaluation_sequence()
        yes = torch.tensor([True])
        pelvis = torch.tensor([.76])
        s.advance(yes, ~yes, ~yes, pelvis)
        observed = set()
        for _ in range(850):
            stage = s.sequence_stage.item()
            h = s.height.applied.item()
            s.advance(~yes, yes, ~yes, pelvis)
            observed.add(s.executed_mode.item())
            if stage == 1 and s.sequence_stage.item() == 2:
                self.assertAlmostEqual(h, s.height.settings.range_m[0], places=6)
                self.assertEqual(s.height.applied.item(), 0.)
                self.assertAlmostEqual(s.state.student_applied_command[0, 0].item(), .016, places=6)
                break
        else:
            self.fail("The scripted sequence never left the low hold")
        self.assertTrue({FORWARD, BRAKE, HEIGHT, RAMP}.issubset(observed))
        self.assertNotIn(RESTORE, observed)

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
        with self.assertRaisesRegex(RuntimeError, r"timeout: env=\[0\].*limit_s=\[8.0\].*target_height"):
            s.advance(torch.tensor([False]), torch.tensor([True]), torch.tensor([False]), s.height.applied)

    def test_right_turn_after_long_handoff_height_recovery(self):
        s = scheduler(3)
        s.state.settings.mode = "fixed"
        s.state.settings.fixed_command = (.8, 0., -.65)
        pelvis = torch.tensor([.3732, 1.1268, .75])
        yes = torch.ones(3, dtype=torch.bool)
        no = ~yes
        s.advance(yes, no, no, pelvis)
        initial_dwell = s.dwell.clone()
        self.assertEqual(s.transition_limit_s[2], 8.)
        for tick in range(400):
            s.advance(no, yes, no, pelvis)
            moving = s.state.student_applied_command[:, 0] != 0
            self.assertTrue((s.height.applied[moving] == .75).all())
        expected = torch.tensor([.368, 0., -.552]).expand(2, -1)
        torch.testing.assert_close(s.state.student_applied_command[:2], expected)
        torch.testing.assert_close(s.dwell[:2], initial_dwell[:2])
        self.assertTrue((s.transition_time[:2] > 8.).all())
        self.assertFalse(s.timeout.any())
        for _ in range(30):
            s.advance(no, yes, no, pelvis)
        torch.testing.assert_close(s.state.student_applied_command, s.state.student_target_command)
        self.assertFalse(s.transition_time.any())
        self.assertTrue((s.dwell < initial_dwell).all())


class GraspTests(unittest.TestCase):
    def test_latched_frame_with_tilt_random_size_and_wrong_faces(self):
        from scipy.spatial.transform import Rotation
        region = SoftGraspRegion("cpu")
        rng = torch.Generator().manual_seed(11)
        count = 48
        size = torch.tensor([.21, .21, .15]) + torch.rand(count, 3, generator=rng) * torch.tensor([.18, .18, .20])
        box = torch.randn(count, 7, generator=rng)
        box[:, 3:7] = torch.nn.functional.normalize(box[:, 3:7])
        rot = Rotation.from_quat(box[:, 3:7])
        pelvis = torch.tensor((rot * Rotation.from_matrix(region.template_axes).inv()).as_quat()).float()
        palms = torch.randn(count, 2, 7, generator=rng)
        palms[..., 3:7] = torch.nn.functional.normalize(palms[..., 3:7], dim=-1)
        q = box[:, None, 3:7].expand(-1, 2, -1)
        centers = region.center * size[:, None] / 2

        for flip in (False, True):
            pose = box.clone()
            if flip:
                pose[:, 3:7] = torch.tensor((rot * Rotation.from_quat([0, 0, 1, 0])).as_quat()).float()
            latch = region.handoff_half_turn(pelvis, pose[:, 3:7])
            self.assertTrue((latch == flip).all())
            for left_wrong, right_wrong, gap in ((False, False, 0), (False, False, .047),
                                                 (True, False, 0), (True, True, 0)):
                points = centers.clone()
                points[:, 0, 1] -= gap
                if left_wrong:
                    points[:, 0, 1] *= -1
                if right_wrong:
                    points[:, 1, 1] *= -1
                palms[..., :3] = box[:, None, :3] + rotate(q, points) - rotate(palms[..., 3:7], region.proxy)
                reward, error, wrong = region.measure(palms, pose, size, latch)
                self.assertTrue((wrong == torch.tensor([left_wrong, right_wrong])).all())
                if left_wrong or right_wrong:
                    self.assertFalse(reward.any())
                else:
                    torch.testing.assert_close(error[:, 0], torch.full_like(reward, max(0., gap - .012)))
                    torch.testing.assert_close(reward, torch.full_like(reward, 0.36787944 if gap else 1.),
                                               rtol=0, atol=3e-5)

    def test_handoff_latches_until_individual_reset(self):
        from unittest.mock import patch
        from test_height_command import height_environment
        env = height_environment()
        env.handoff.external_commands = True
        env.handoff.settings.stable_duration_s = env.dt
        env.scheduler = StudentCommandScheduler(env.handoff, env.height_command)
        env.grasp_region = SoftGraspRegion("cpu")
        env.grasp_half_turn = torch.zeros(2, dtype=torch.bool)
        env.executed_mode = env.executed_target_mode = env.scheduler.mode.clone()
        env.check_termination()
        self.assertTrue(env.extras["handoff"]["handoff_trigger"].all())
        self.assertTrue(env.grasp_half_turn.all())
        env.executed_phase.copy_(env.handoff.phase)
        env.box_states[:, 3:7] = torch.tensor([0., 0., 1., 0.])
        env.check_termination()
        self.assertTrue(env.grasp_half_turn.all())
        snapshot = env.extras["handoff"]["grasp_half_turn"]
        env.extras["episode"] = {}
        with patch.object(type(env).__mro__[1], "reset_idx"):
            env.reset_idx(torch.tensor([0]))
        self.assertEqual(env.grasp_half_turn.tolist(), [False, True])
        self.assertTrue(snapshot.all())
        env.executed_phase.copy_(env.handoff.phase)
        env.check_termination()
        self.assertEqual(env.extras["handoff"]["handoff_trigger"].tolist(), [True, False])
        self.assertEqual(env.grasp_half_turn.tolist(), [False, True])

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
