import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frozen_carry_benchmark import COLUMNS, DT, SLOTS, commands
from report_frozen_carry import INDEX, aggregate, common_plateau, cycles, measure


class FrozenBenchmarkTests(unittest.TestCase):
    def test_common_settling_window_stops_at_first_failure(self):
        command = np.zeros((310, 3))
        command[12:, 0] = 0.6
        self.assertEqual(common_plateau(command, command[-1], 80, [0, 1]), slice(62, 80))
        self.assertEqual(common_plateau(command, command[-1], 58, [0, 1]), slice(58, 58))
        self.assertEqual(common_plateau(command, command[-1], 0, [0, 1]), slice(0, 0))

    def test_height_contract_and_turn_sequence(self):
        heights = np.full(len(SLOTS), 0.75)
        _, v1 = commands(heights, "V1")
        _, v1h = commands(heights, "V1H")
        _, v4 = commands(heights, "V4")
        np.testing.assert_array_equal(v1[:, :, :2], v4[:, :, :2])
        self.assertFalse(v1[:, :, 2].any())
        self.assertTrue((v1h[:, :, 2] > 0).all())
        i = SLOTS.index(("sequence", -0.3))
        self.assertTrue((v4[:, i, 2][v4[:, i, 0] != 0] == 0).all())
        np.testing.assert_allclose(
            v4[[140, 290, 440, 590, 740], i, :2],
            [[0.6, 0], [0, 0], [0.6, 0], [-0.3, 0], [0.6, -0.3]],
            atol=1e-6,
        )

    def test_terminal_metrics_and_unwrapped_drift(self):
        a = np.zeros((301, len(COLUMNS)))
        a[:, INDEX["heading"]] = (3.0 + np.arange(len(a)) * DT * 0.2 + np.pi) % (2 * np.pi) - np.pi
        a[-1, INDEX["reason"]] = 1
        a[-1, INDEX["vx"]] = 2.0
        r = measure(a, np.zeros((len(a), 3)), "speed")
        r.update(outcome="student_failure", box_omega_mse=0.0)
        g = aggregate([r, {"outcome": "teacher_timeout"}, {"outcome": "unsupported"}])
        self.assertEqual(g["student_n"], 1)
        self.assertEqual(g["survive_n"], 0)
        self.assertEqual(g["drop_rate"], 1.0)
        self.assertAlmostEqual(g["vx_rmse"], 2.0 / np.sqrt(301))
        self.assertAlmostEqual(g["drift5_abs_deg"], 180 / np.pi)
        self.assertEqual(g["diff_frames"], 300)
        self.assertEqual(g["steady_frames"], 251)

    def test_same_foot_period(self):
        stance = np.tile(np.r_[np.zeros(15), np.ones(25)], 5)
        np.testing.assert_allclose(cycles(stance), np.full(4, 0.8))


if __name__ == "__main__":
    unittest.main()
