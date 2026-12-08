"""Check measured-state preservation and the physical constraints of adapted height priors."""

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "legged_gym/resources/dataset/dataset_carrybox/carry_reference_v4_refined"


class RefinedHeightTests(unittest.TestCase):
    def test_free_box_recording_state_and_ownership(self):
        for name in ("historical", "v3_1", "v3_6", "teacher", "v3_low"):
            with self.subTest(source=name):
                clip = DATA / ("rf_static_" + name + ".pt")
                meta = json.loads(clip.with_suffix(".json").read_text())
                source = ROOT / meta["source"]
                self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), meta["source_sha256"])
                self.assertEqual(hashlib.sha256(clip.read_bytes()).hexdigest(), meta["sha256"])
                with np.load(source, allow_pickle=False) as raw:
                    ref = torch.load(clip, map_location="cpu")
                    self.assertTrue(raw["hand_contact"].all())
                    self.assertFalse(raw["reset"].any())
                    self.assertTrue(np.all(raw["phase"] == int(name != "teacher")))
                    self.assertTrue(np.all(raw["box_clearance"] > 0.05))
                    # Check all common timestamps of the original 50 Hz and exported 60 Hz clocks.
                    out = np.arange(0, len(ref["base_position"]), 6)
                    i = np.arange(len(out)) * 5
                    origin = np.r_[raw["root"][0, :2], 0]
                    np.testing.assert_allclose(
                        ref["base_position"][out], raw["root"][i, :3] - origin, atol=1e-6
                    )
                    dot = (ref["base_quat"][out].numpy() * raw["root"][i, 3:7]).sum(axis=1)
                    np.testing.assert_allclose(abs(dot), 1.0, atol=1e-6)
                    direct = name not in ("teacher", "v3_low")
                    count = 29 if direct else 12
                    np.testing.assert_allclose(
                        ref["joint_position"][out, :count], raw["joints"][i, :count], atol=1e-6
                    )
                    if direct:
                        bpos = ref["base_position"][out] + ref["box_pos_local"][out]
                        np.testing.assert_allclose(bpos, raw["box"][i, :3] - origin, atol=1e-6)
                        dot = (ref["box_quat"][out].numpy() * raw["box"][i, 3:7]).sum(axis=1)
                        np.testing.assert_allclose(abs(dot), 1.0, atol=1e-6)
                        self.assertEqual(meta["physics"], "observed_source_free_box")
                    else:
                        self.assertEqual(meta["physics"], "not_run")

    def test_shallow_ik_directions_rate_limits_and_support(self):
        for direction, sign in (("lower", -1), ("raise", 1)):
            with self.subTest(direction=direction):
                clip = DATA / ("rf_height_hold_" + direction + ".pt")
                meta = json.loads(clip.with_suffix(".json").read_text())
                ref = torch.load(clip, map_location="cpu")
                z = ref["base_position"][:, 2].numpy()
                np.testing.assert_array_equal(z, ref["pelvis_ground_height"])
                self.assertTrue((np.diff(z) * sign >= -1e-6).all())
                self.assertGreater(sign * (z[-1] - z[0]), 0.08)
                self.assertTrue((np.abs(np.diff(z)) * meta["fps"] < 0.05).all())
                self.assertLess(z.min(), 0.71077286)
                self.assertGreater(z.max(), 0.76077286)
                self.assertGreater(np.ptp(ref["joint_position"][:, 12:15].numpy(), axis=0).max(), 0.03)
                self.assertGreater(meta["minimum_combined_com_support_margin_m"], 0.012)
                self.assertLess(meta["foot_fk_max_residual_m"], 0.001)
                self.assertEqual(meta["physics"], "not_run")


if __name__ == "__main__":
    unittest.main()
