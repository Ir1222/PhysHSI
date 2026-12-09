"""Full-range comparison programs reach both extrema through the stationary scheduler."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[1] / "legged_gym/legged_gym/scripts"))

from legged_gym.decoupled_command import StationaryHeightCommandScheduler
from test_decoupled_grasp import scheduler

sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))
from sweep_velocity_tracking import HEIGHT_CYCLES, set_height_cycle_programs
from compare_carry_checkpoints import compare_rows


class HeightCycleComparisonTests(unittest.TestCase):
    def test_commands_reach_all_stages_under_native_rate_limits(self):
        names = HEIGHT_CYCLES * 2
        s = scheduler(len(names), cls=StationaryHeightCommandScheduler)
        limits = s.height.settings.range_m
        s.enable_evaluation_sequence(command_aware=True)
        set_height_cycle_programs(s, [dict(program=name) for name in names], limits)
        # Predefined independent slots must keep their program after resets.
        ids = torch.arange(len(names))
        s.reset(ids)
        s.dwell.zero_()
        yes = torch.ones(len(names), dtype=torch.bool)
        no = ~yes
        pelvis = torch.full((len(names),), sum(limits) / 2)
        s.advance(yes, no, no, pelvis)
        reached = [set() for _ in names]
        for _ in range(2400):
            prev = s.height.applied.clone()
            s.advance(no, yes, no, pelvis)
            vel, h = s.state.student_applied_command, s.height.applied
            self.assertFalse(h[vel.ne(0).any(-1)].any())
            active = (h > 0) & (prev > 0)
            self.assertTrue(((h[active] - prev[active]).abs() <= 0.001001).all())
            complete = vel.eq(s.state.student_target_command).all(-1) & h.eq(s.height.target)
            for i in complete.nonzero().flatten().tolist():
                stage = int(s.sequence_stage[i])
                if stage < 0:
                    continue
                token = names[i].split("-")[stage]
                self.assertAlmostEqual(
                    h[i].item(), {"L": limits[0], "H": limits[1], "F": 0.0}[token], places=6
                )
                self.assertAlmostEqual(vel[i, 0].item(), 0.6 if token == "F" else 0.0, places=6)
                reached[i].add(stage)
            if all(len(r) == len(n.split("-")) for r, n in zip(reached, names)):
                break
        self.assertEqual([len(r) for r in reached], [3, 3, 5, 5] * 2)

    def test_missing_steady_window_keeps_failure_in_paired_outcomes(self):
        def trial(seed, horizon, error):
            return dict(
                seed=seed,
                case="stand",
                outcome="student_timeout" if horizon else "student_failure",
                initial_signature="a",
                teacher_signature="b",
                steady_vx_rmse=error,
                steady_vy_rmse=error,
                steady_wz_rmse=error,
                steady_height_rmse=error,
            )

        before = [trial(1, False, None), trial(2, True, 0.04)]
        after = [trial(1, True, 0.003), trial(2, False, 0.008)]
        stats = compare_rows(before, after)
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["horizon_pairs"], dict(both=0, v3_only=1, v4_only=1, neither=0))
        self.assertEqual(stats["steady_height_rmse"], dict(n=1, V3=0.04, V4=0.008))
        with self.assertRaisesRegex(ValueError, "out of order"):
            compare_rows(before, after[::-1])
