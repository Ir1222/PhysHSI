"""Sweep routing must retain fixed-command scheduling, ramps, and reset semantics."""
import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legged_gym"))
from legged_gym.mixed_handoff import HandoffSettings, HandoffState, STUDENT_CONTROL

SUMMARY_PATH = ROOT / "legged_gym/legged_gym/scripts/summarize_velocity_sweep.py"
SPEC = importlib.util.spec_from_file_location("sweep_summary", SUMMARY_PATH)
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


class VelocitySweepTests(unittest.TestCase):
    def test_per_environment_targets_respect_due_indices_and_ramp(self):
        state = HandoffState(3, "cpu", .02, HandoffSettings(mode="fixed", student_initial_stand_duration_s=0))
        state.set_fixed_commands([[.6, 0, 0], [0, -.3, 0], [0, 0, .7]])
        state.phase[:] = STUDENT_CONTROL
        state.resample_time[1] = 1.
        state.complete_step(torch.ones(3), torch.ones(3, dtype=torch.bool), torch.ones(3),
                            torch.zeros(3, dtype=torch.bool), torch.ones(3))
        torch.testing.assert_close(state.student_target_command, torch.tensor([[.6, 0, 0], [0, 0, 0], [0, 0, .7]]))
        torch.testing.assert_close(state.student_applied_command, torch.tensor([[.016, 0, 0], [0, 0, 0], [0, 0, .024]]))
        state.reset(torch.tensor([0, 2]))
        self.assertTrue(torch.equal(state.student_applied_command, torch.zeros(3, 3)))
        torch.testing.assert_close(state.fixed_commands, torch.tensor([[.6, 0, 0], [0, -.3, 0], [0, 0, .7]]))

    def test_single_command_and_table_follow_identical_state_transitions(self):
        settings = HandoffSettings(mode="fixed", fixed_command=(.3, -.2, .4))
        single = HandoffState(2, "cpu", .02, settings)
        batch = HandoffState(2, "cpu", .02, settings)
        batch.set_fixed_commands([[.3, -.2, .4]] * 2)
        for step in range(350):
            inputs = (torch.ones(2), torch.ones(2, dtype=torch.bool), torch.ones(2),
                      torch.zeros(2, dtype=torch.bool), torch.full((2,), step * .02))
            torch.manual_seed(step)
            single.complete_step(*inputs)
            torch.manual_seed(step)
            batch.complete_step(*inputs)
            for name in ("phase", "student_time", "student_target_command", "student_applied_command"):
                torch.testing.assert_close(getattr(single, name), getattr(batch, name))

    def test_invalid_table_rejected(self):
        state = HandoffState(2, "cpu", .02, HandoffSettings(mode="fixed"))
        for invalid in ([[0, 0, 0]], [[0, 0, 0], [float("nan"), 0, 0]]):
            with self.assertRaises(ValueError):
                state.set_fixed_commands(invalid)
        with self.assertRaises(ValueError):
            HandoffState(1, "cpu", .02, HandoffSettings()).set_fixed_commands([[0, 0, 0]])

    def test_aggregation_weights_seeds_equally_despite_different_survival_lengths(self):
        reports = []
        for count, mean, rmse in ((1000, .1, .2), (10, .5, .6)):
            values = dict(samples=count, duration_s=count * .02, axes={
                a: dict(measured_mean=mean, bias=mean - .3, mae=rmse, rmse=rmse)
                for a in SUMMARY.AXES})
            reports.append(dict(constant_command_window=values))
        result = SUMMARY.aggregate_metrics(reports, "constant_command_window")
        self.assertAlmostEqual(result["axes"]["vx"]["measured_mean"], .3)
        self.assertAlmostEqual(result["axes"]["vx"]["rmse"], (.2 ** 2 / 2 + .6 ** 2 / 2) ** .5)
        self.assertEqual(result["trials"], 2)

    def test_missing_window_has_no_zero_error_or_nan(self):
        report = dict(constant_command_window=dict(samples=0, duration_s=0, axes=None))
        result = SUMMARY.aggregate_metrics([report], "constant_command_window")
        self.assertEqual(result["trials"], 0)
        self.assertIsNone(result["axes"]["vx"])


if __name__ == "__main__":
    unittest.main()
