"""Numerical evaluation contracts; no simulator or GPU required."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).resolve().parents[1] / "legged_gym/legged_gym/scripts/analyze_velocity_tracking.py"
SPEC = importlib.util.spec_from_file_location("tracking_analysis", SCRIPT)
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


def row(step, phase=1, command=(.3, 0, 0), actual=(.2, .1, -.2), target=None, **kwargs):
    result = dict(
        step=step, env_id=0, episode_time=(step + 1) * .1, student_time=(step + 1) * .1,
        executed_phase=phase, target_command=json.dumps(target if target is not None else command),
        executed_command=json.dumps(command), robot_reset=False, failure=False, timeout=False,
        student_initial_stand_duration=0.,
    )
    result.update({"student/measured_velocity_yaw": json.dumps(actual[:2]),
                   "student/measured_yaw_rate_world": actual[2], "student/termination_reason": 0})
    result.update(kwargs)
    return result


class TrackingAnalysisTests(unittest.TestCase):
    def read(self, rows, settle=.2):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            return ANALYSIS.read_samples(path, settle)

    def test_reward_aligned_error_excludes_teacher_and_includes_failure_frame(self):
        samples, dt = self.read([
            row(0, phase=0, actual=(100., 100., 100.)),
            row(1), row(2, robot_reset=True, failure=True, timeout=True,
                        **{"student/termination_reason": 33}),
        ])
        report = ANALYSIS.summarize(samples, dt, .2)
        self.assertEqual(report["all_student"]["samples"], 2)
        for axis, expected in (("vx", .1), ("vy", .1), ("wz", .2)):
            self.assertAlmostEqual(report["all_student"]["axes"][axis]["mae"], expected)
            self.assertAlmostEqual(report["all_student"]["axes"][axis]["rmse"], expected)
        self.assertEqual(report["student_failure_episodes"], 1)
        self.assertEqual(report["timeout_only_episodes"], 0)
        self.assertEqual(report["episodes"][0]["student_termination_reasons"], ["box_drop", "timeout"])

    def test_ramp_completion_delay_and_target_changes(self):
        rows = [row(0, command=(.1, 0, 0), target=(.3, 0, 0))]
        rows += [row(i) for i in range(1, 4)]
        rows += [row(i, command=(-.3, 0, 0)) for i in range(4, 7)]
        samples, _ = self.read(rows)
        self.assertEqual([s["constant_window"] for s in samples],
                         [False, False, False, True, False, False, True])

    def test_reset_and_multienvironment_clocks_are_independent(self):
        rows = []
        for i in range(5):
            rows.append(row(i, robot_reset=i == 2, episode_time=(i + 1 if i <= 2 else i - 2) * .1))
            rows.append(row(i, env_id=1))
        samples, dt = self.read(rows)
        env0, env1 = ([s for s in samples if s["env_id"] == i] for i in (0, 1))
        self.assertAlmostEqual(dt, .1)
        self.assertEqual([s["episode_id"] for s in env0], [0, 0, 0, 1, 1])
        self.assertEqual([s["constant_window"] for s in env0], [False, False, True, False, False])
        self.assertTrue(env1[-1]["constant_window"])

    def test_initial_stand_excluded_from_constant_window(self):
        samples, _ = self.read([row(i, command=(0, 0, 0), student_initial_stand_duration=.3)
                                for i in range(6)])
        self.assertEqual([s["constant_window"] for s in samples],
                         [False, False, False, False, False, True])

    def test_no_student_is_unmeasurable_not_zero_error(self):
        samples, dt = self.read([row(i, phase=0) for i in range(3)])
        report = ANALYSIS.summarize(samples, dt, .2)
        self.assertIsNone(report["all_student"]["axes"])
        self.assertEqual(report["incomplete_episodes"], 1)
        self.assertEqual(report["episodes_reaching_student"], 0)

    def test_opposite_direction_is_not_hidden_by_equal_speed_norm(self):
        samples, dt = self.read([row(i, actual=(-.3, 0, 0)) for i in range(4)])
        result = ANALYSIS.summarize(samples, dt, .2)["all_student"]
        self.assertAlmostEqual(result["axes"]["vx"]["rmse"], .6)
        self.assertAlmostEqual(result["measured_planar_speed_mean"], .3)

    def test_explicit_dt_supports_single_row(self):
        samples, dt = self.read([row(0, control_dt=.02)])
        self.assertAlmostEqual(dt, .02)
        self.assertAlmostEqual(samples[0]["time_s"], .02)

    def test_missing_samples_and_nonfinite_measurements_fail(self):
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.read([row(0), row(2)])
        with self.assertRaisesRegex(ValueError, "velocity"):
            self.read([row(0), row(1, actual=(np.nan, 0, 0))])


if __name__ == "__main__":
    unittest.main()
