"""Offline invariants for refined admission and sampling, independent of Isaac Gym."""

import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/carry_reference"))
from refine_pools import (
    classify,
    default_refinement,
    height_phases,
    pair_quality,
    pool_mass,
    turn_band,
    validate_pose,
)


class RefinedPoolTests(unittest.TestCase):
    def setUp(self):
        self.cfg = default_refinement()
        self.settings = dict(
            refinement=self.cfg,
            forward_boundary=0.4,
            height_edges=[0.6857728600502014, 0.7107728600502014, 0.7607728600502014, 0.7857728600502014],
            expert=dict(
                context_s=1.5,
                static_speed=0.055,
                min_speed=0.1,
                lateral_max=0.18,
                straight_yaw_max=0.09,
                turn_yaw_min=0.1,
            ),
        )

    def field(self, rate, heading_rate=None):
        t = np.arange(480) / 60
        h = rate * t
        phi = 2 * np.pi * t
        speed = 0.63
        if rate:
            xy = np.c_[speed * np.sin(h) / rate, speed * (1 - np.cos(h)) / rate]
        else:
            xy = np.c_[speed * t, np.zeros_like(t)]
        # Periodic lateral/heading sway exists even on the straight donor.
        xy += 0.024 * np.sin(phi)[:, None] * np.c_[-np.sin(h), np.cos(h)]
        heading = (rate if heading_rate is None else heading_rate) * t + 0.14 * np.sin(phi + 0.3)
        leg = 0.23 * np.sin(phi)[:, None] * np.c_[np.cos(heading), np.sin(heading), 0 * t]
        pelvis = np.c_[xy, 0.74 + 0 * t]
        feet = np.stack([pelvis + leg, pelvis - leg], axis=1)
        g = dict(feet=feet, yaw=heading, score=np.ones(len(t)))
        label, row, course, hz = classify(
            dict(p=pelvis), g, self.settings, np.c_[0 * t + speed, 0 * t, 0 * t]
        )
        return label, row, course, hz

    def test_physical_arcs_and_periodic_straight_sway(self):
        label, *_ = self.field(0.0)
        self.assertFalse((label >= 6).any())
        self.assertTrue((label[90:-90] == 3).all())
        for yaw in (0.16, 0.38, 0.61):
            a, x, _, _ = self.field(yaw)
            b, y, _, _ = self.field(-yaw)
            self.assertTrue((a[90:-90] == 6).all())
            self.assertTrue((b[90:-90] == 7).all())
            np.testing.assert_allclose(x[90:-90, 2], -y[90:-90, 2], atol=0.01)
        # A straight world path with a rotating pelvis cannot qualify as a turn.
        a, *_ = self.field(0.0, heading_rate=0.35)
        self.assertFalse((a >= 6).any())

    def test_short_overlap_is_distinguished_from_wrong_side_and_penetration(self):
        n = 24
        a = dict(
            gap=np.full((n, 2), 0.001),
            score=np.ones(n),
            violation=np.zeros(n),
            speed_ratio=np.zeros(n),
            speed_excess=np.zeros(n),
            frame_slip=np.zeros(n),
            sole=np.zeros((n, 2)),
            wrong=np.zeros((n, 2), bool),
            body_box_depth=np.zeros(n),
            self_depth=np.zeros(n),
            body_ground_depth=np.zeros(n),
            box_bottom=np.full(n, 0.3),
        )
        b = {k: v.copy() for k, v in a.items()}
        b["gap"][9, 0] = -0.0045
        tier, strict, reasons = pair_quality([a, b], self.cfg)
        self.assertFalse(strict[0])
        self.assertEqual(tier[0], 2)
        self.assertFalse(any(v.any() for v in reasons.values()))
        b["wrong"][10, 1] = True
        self.assertEqual(pair_quality([a, b], self.cfg)[0][0], 0)
        b["gap"][:, 0] = -0.02
        self.assertFalse(pair_quality([a, b], self.cfg)[0].any())

    def test_equal_reflections_and_no_duplicate_family_advantage(self):
        yaw = np.tile([0.12, 0.3, 0.6, 0.9], 30)
        families = [
            dict(independent_source="A", weight=1, windows=120),
            dict(independent_source="B", weight=1, windows=120),
        ]
        idx = np.zeros((120, 4), int)
        idx[60:, 0] = 1
        quality = np.full(len(yaw), 3)
        v = np.zeros((len(yaw), 5))
        v[:, 2] = yaw
        w = pool_mass(6, idx, v, families, quality, quality, self.cfg)
        v[:, 2] *= -1
        np.testing.assert_array_equal(w, pool_mass(7, idx, v, families, quality, quality, self.cfg))
        np.testing.assert_allclose(
            np.bincount(turn_band(yaw, self.cfg["turn_band_edges"]), weights=w), self.cfg["turn_mass"]
        )
        self.assertAlmostEqual(w[:60].sum(), 0.5)
        np.testing.assert_array_equal(
            turn_band([0.1, 0.25, 0.5, 0.7, 0.71], self.cfg["turn_band_edges"]), [0, 1, 2, 2, 3]
        )

    def test_height_phases_and_invalid_rotation(self):
        x = np.linspace(0.692, 0.708, 90)
        p = np.zeros((len(x), 54))
        self.assertTrue((height_phases(x, p, self.cfg)[20:-20] == 3).all())
        self.assertTrue((height_phases(x[::-1], p, self.cfg)[20:-20] == 2).all())
        self.assertTrue((height_phases(x * 0 + 0.703, p, self.cfg) == 0).all())
        with self.assertRaisesRegex(ValueError, "Invalid unit"):
            validate_pose(dict(p=np.zeros((12, 3)), q=np.ones((12, 4)), bq=np.ones((12, 4))))


if __name__ == "__main__":
    unittest.main()
