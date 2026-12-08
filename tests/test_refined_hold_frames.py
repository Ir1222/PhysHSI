"""Independent FK check for the upstream HOLD torso-to-pelvis conversion."""

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/carry_reference"))
from common import NAMES, Robot
from read_hold import pelvis_from_torso


class RefinedHoldFrameTests(unittest.TestCase):
    def test_inverse_waist_recovers_mujoco_pelvis_under_tilt_and_turn(self):
        rng = np.random.default_rng(83)
        robot = Robot()
        positions = rng.uniform(-1.0, 1.0, (15, 3))
        pelvis = Rotation.random(len(positions), random_state=rng)
        joints = rng.uniform(-0.3, 0.3, (len(positions), len(NAMES)))
        torso = []
        for p, q, j in zip(positions, pelvis.as_quat(), joints):
            robot.set(p, q, j)
            torso.append(robot.pose("torso_link"))
        torso = np.array(torso)
        result, quat = pelvis_from_torso(
            torso[:, :3, 3], Rotation.from_matrix(torso[:, :3, :3]).as_quat(), joints, NAMES
        )
        np.testing.assert_allclose(result, positions, atol=2e-10)
        np.testing.assert_allclose(
            (Rotation.from_quat(quat).inv() * pelvis).magnitude(), 0.0, atol=2e-10
        )
