"""The refined expert bank must be interchangeable at the V4 sampler boundary."""
import hashlib
import json
import unittest

import numpy as np
import torch
import yaml

from test_vel_track_pose_amp import ROOT, pose_motion_class
from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import COMMAND_AWARE_CONTRACT


class RefinedExpertBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_dir = ROOT / "legged_gym/resources/config"
        cls.path = config_dir / "temporal_pose_amp_v4_reference_refined.yaml"
        cls.config = yaml.safe_load(cls.path.read_text())
        cls.original = yaml.safe_load((config_dir / "temporal_pose_amp_v4_command_aware.yaml").read_text())
        manifest = (config_dir / cls.config["v4"]["manifest"]).resolve()
        cls.folder = manifest.parent
        cls.manifest = json.loads(manifest.read_text())
        cls.mapping = config_dir / "joint_id.txt"

    def test_historical_identities_and_policy_contract(self):
        for key in ("behaviors", "heights", "height_edges", "command_tolerance", "forward_boundary"):
            self.assertEqual(self.config["v4"][key], self.original["v4"][key])
        current = {e["file"]: e for e in sum(self.config["motions"].values(), [])}
        for entry in sum(self.original["motions"].values(), []):
            source = current[entry["file"]]
            for key in ("sha256", "metadata_sha256"):
                self.assertEqual(source.get(key), entry.get(key))
        self.assertEqual(
            tuple(COMMAND_AWARE_CONTRACT[k] for k in ("actor_obs", "critic_obs", "amp_discriminator_obs")),
            (741, 129, 549),
        )

    def test_clip_local_index_and_rowwise_reflected_probability(self):
        path = self.folder / self.manifest["bank"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), self.manifest["bank_sha256"])
        with np.load(path) as bank:
            frames, clips, index, p = (bank[key] for key in ("frames", "clips", "index", "probability"))
        self.assertEqual(frames.shape[1], 54)
        self.assertTrue(np.isfinite(frames).all())
        opposite = np.array([-1, 0, 1, 2, 3, 4, 5, 7, 6])
        for src in np.unique(clips[:, 0]):
            pairs = []
            for _, side, start, length in clips[clips[:, 0] == src]:
                mask = (index[:, 0] == src) & (index[:, 1] == side)
                np.testing.assert_array_equal(index[mask, 2], np.arange(start, start + length - 11))
                pairs.append((index[mask, 3], p[mask]))
            (a, wa), (b, wb) = pairs
            np.testing.assert_array_equal(b, opposite[a + 1])
            np.testing.assert_allclose(wa, wb, rtol=1e-12, atol=1e-15)
        for pool in range(8):
            self.assertAlmostEqual(p[index[:, 3] == pool].sum(), 1.0)
        self.assertFalse(np.any(p[index[:, 3] < 0]))

    def test_matched_samples_and_reproducibility(self):
        cls = pose_motion_class().__init__.__globals__["CommandAwareMotionLib"]
        names = [line.split()[1] for line in self.mapping.read_text().splitlines()]
        lib = cls(self.path, self.mapping, names, 60, "cpu", 0.02, 0.7)
        # An unequal mix ensures equal global frequencies cannot pass this test.
        labels = lib.table[torch.arange(45).square().add(torch.arange(45) // 5) % 8]
        self.assertEqual(len(labels.unique(dim=0)), 8)
        def draw():
            return lib.get_expert_obs(len(labels), labels[:, :6], labels[:, 6:],
                                      generator=torch.Generator().manual_seed(192))
        x = draw()
        self.assertEqual(x.shape, (len(labels), 549))
        torch.testing.assert_close(x[:, 540:], labels, atol=0, rtol=0)
        torch.testing.assert_close(x, draw(), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
