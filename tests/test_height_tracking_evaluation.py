"""Numerical contracts for the height factorial and mixed tracking evaluation."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legged_gym"))
sys.path.insert(0, str(ROOT / "legged_gym/legged_gym/scripts"))
from legged_gym.height_command import HeightCommand
from sweep_velocity_tracking import DEFAULT_GRID, height_cases_from_grid, temporal_command_distribution, stationary_height_cases
from summarize_velocity_sweep import aggregate_metrics
import test_velocity_tracking_analysis as analysis_tests
from test_velocity_tracking_analysis import ANALYSIS, row


def settings(**kw):
    return SimpleNamespace(**dict(dict(range_m=(.68, .78), rate_m_s=.05,
                                       resampling_time_s=(4., 6.), fixed_height=None), **kw))


class HeightSweepTests(unittest.TestCase):
    def test_full_factorial_covers_all_axes_couplings_heights(self):
        grid = dict(vx=[0.] + DEFAULT_GRID["vx"], wz=[0.] + DEFAULT_GRID["wz"],
                    height=[.68, .705, .73, .755, .78])
        cases = height_cases_from_grid(grid, (.68, .78))
        self.assertEqual(len(cases), 495)
        self.assertEqual(len({c["name"] for c in cases}), 495)
        self.assertEqual(sum(c["axis"] == "stand" for c in cases), 5)
        self.assertEqual(sum(c["axis"] == "coupled" for c in cases), 400)
        self.assertTrue(all(c["command"][1] == 0 for c in cases))

    def test_decoupled_id_grid_excludes_low_locomotion(self):
        low, high = .68577286, .78577286
        grid = dict(vx=[0.] + DEFAULT_GRID["vx"], wz=[0.] + DEFAULT_GRID["wz"],
                    height=[low + (high - low) * i / 4 for i in range(5)])
        def id_cases():
            return [c for c in height_cases_from_grid(grid, (low, high)) if
                    temporal_command_distribution(c["command"], c["height"], .75) == "in_distribution"]
        self.assertEqual(len(id_cases()), 5)
        grid["height"].append(.75)
        cases = id_cases()
        self.assertEqual(len(cases), 40)
        self.assertTrue(all(c["height"] == .75 or not any(c["command"]) for c in cases))
        self.assertEqual(sum(not any(c["command"]) for c in cases), 6)

    def test_invalid_height_lateral_deadzone_and_precision_rejected(self):
        grid = dict(vx=[0., .3], wz=[0., .7], height=[.68, .78])
        for override in (dict(height=[.79]), dict(vy=[.1]), dict(vx=[.05]),
                         dict(wz=[float("nan")]), dict(height=[]),
                         dict(height=[.73, .73000001])):
            with self.assertRaises(ValueError):
                height_cases_from_grid(dict(grid, **override), (.68, .78))

    def test_velocity_only_grid_scores_each_velocity_once(self):
        grid = dict(vx=[0., .6], wz=[-.4, 0., .4], height=[.69, .72])
        cases = stationary_height_cases(height_cases_from_grid(grid, (.68, .78)))
        valid = [c for c in cases if temporal_command_distribution(c["command"]) == "in_distribution"]
        self.assertEqual(len(valid), 5)
        self.assertEqual([c["height"] for c in valid if not any(c["command"])], [.69, .72])
        self.assertEqual([c["height"] for c in valid if any(c["command"])], [None] * 3)

    def test_fixed_heights_keep_gate_initialization_ramp_and_reset(self):
        h = HeightCommand(3, "cpu", .02, settings())
        h.set_fixed_heights([.68, .73, .78])
        yes, no = torch.ones(3, dtype=torch.bool), torch.zeros(3, dtype=torch.bool)
        actual = torch.tensor([.8, .75, .7])
        h.complete_step(yes, no, no, actual)
        torch.testing.assert_close(h.applied, actual)
        torch.testing.assert_close(h.target, torch.tensor([.68, .73, .78]))
        h.complete_step(no, yes, no, actual)
        torch.testing.assert_close(h.applied, torch.tensor([.799, .749, .701]))
        h.reset([0])
        self.assertEqual(h.applied[0], 0)
        torch.testing.assert_close(h.fixed_heights, torch.tensor([.68, .73, .78]))
        # A not-due row retains its target; a done row must never advance.
        h.resample_time[:] = torch.tensor([0., 5., 0.])
        h.target[1] = .74
        before = h.applied.clone()
        h.complete_step(no, yes, torch.tensor([False, False, True]), actual)
        self.assertAlmostEqual(h.target[1].item(), .74, places=6)
        self.assertEqual(h.applied[2], before[2])

    def test_scalar_and_table_paths_are_numerically_identical(self):
        a = HeightCommand(2, "cpu", .02, settings(fixed_height=.73))
        b = HeightCommand(2, "cpu", .02, settings())
        b.set_fixed_heights([.73, .73])
        yes, no = torch.ones(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool)
        for step in range(350):
            for state in (a, b):
                torch.manual_seed(step)
                state.complete_step(yes if step == 0 else no, no if step == 0 else yes,
                                    no, torch.tensor([.7, .8]))
            for attr in ("target", "applied", "resample_time"):
                torch.testing.assert_close(getattr(a, attr), getattr(b, attr))

    def test_bad_fixed_heights_rejected(self):
        h = HeightCommand(2, "cpu", .02, settings())
        for heights in ([.7], [.7, float("nan")], [.67, .73], [.73, .79]):
            with self.assertRaises(ValueError):
                h.set_fixed_heights(heights)


class HeightAnalysisTests(unittest.TestCase):
    read = analysis_tests.TrackingAnalysisTests.read

    def test_inactive_height_excluded_from_error_and_velocity_scored(self):
        samples, dt = self.read([
            row(0, target_height=.72, executed_height=.72, pelvis_ground_height=.71, height_command_active=True),
            row(1, target_height=0., executed_height=0., pelvis_ground_height=.8, height_command_active=False),
        ])
        m = ANALYSIS.metrics(samples, dt)
        self.assertEqual(m["samples"], 2)
        self.assertAlmostEqual(m["axes"]["height"]["rmse"], .01)
        self.assertIsNone(ANALYSIS.metrics(samples[1:], dt)["axes"]["height"])

    def test_joint_window_waits_for_height_ramp_and_restarts_on_height_change(self):
        rows = [row(i, target_height=.73, executed_height=.73 if i else .72,
                    pelvis_ground_height=.71) for i in range(4)]
        rows += [row(i, target_height=.75, executed_height=.75, pelvis_ground_height=.74) for i in range(4, 7)]
        samples, dt = self.read(rows)
        self.assertEqual([s["constant_window"] for s in samples], [False, False, False, True, False, False, True])
        report = ANALYSIS.summarize(samples, dt, .2)
        self.assertEqual(report["measurement_axes"], ["vx", "vy", "wz", "height"])
        self.assertEqual(report["constant_command_window"]["samples"], 2)
        self.assertAlmostEqual(report["constant_command_window"]["axes"]["height"]["mae"], .015)

    def test_height_error_uses_executed_command_and_retains_terminal_frame(self):
        samples, dt = self.read([
            row(0, phase=0, target_height=.78, executed_height=0., pelvis_ground_height=1.),
            row(1, target_height=.78, executed_height=.72, pelvis_ground_height=.70),
            row(2, target_height=.78, executed_height=.73, pelvis_ground_height=.69,
                robot_reset=True, failure=True, timeout=True),
        ])
        report = ANALYSIS.summarize(samples, dt, .2)
        h = report["all_student"]["axes"]["height"]
        self.assertAlmostEqual(h["bias"], -.03)
        self.assertAlmostEqual(h["rmse"], ((.02 ** 2 + .04 ** 2) / 2) ** .5)
        self.assertEqual(report["student_failure_episodes"], 1)
        self.assertEqual(report["constant_command_window"]["samples"], 0)
        aggregated = aggregate_metrics([report], "constant_command_window")
        self.assertIsNone(aggregated["axes"]["height"])

    def test_height_only_teacher_rows_preserve_unmeasurable_height(self):
        samples, dt = self.read([row(0, phase=0, control_dt=.02, target_height=0.,
                                    executed_height=0., pelvis_ground_height=.74)])
        report = ANALYSIS.summarize(samples, dt, 2.)
        self.assertIsNone(aggregate_metrics([report], "all_student")["axes"]["height"])

    def test_partial_and_nonfinite_height_diagnostics_rejected(self):
        with self.assertRaisesRegex(ValueError, "Height analysis requires"):
            self.read([row(0, executed_height=.7)])
        with self.assertRaisesRegex(ValueError, "Non-finite height"):
            self.read([row(0, control_dt=.02, target_height=.7, executed_height=.7, pelvis_ground_height=float("nan"))])


if __name__ == "__main__":
    unittest.main()
