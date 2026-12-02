"""Regression guards for opt-in reference extensions and original AMP contracts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import yaml
import torch

from test_vel_track_pose_amp import pose_motion_class, ROOT


class ReferenceExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library=pose_motion_class()
        cls.validate=staticmethod(cls.library.__init__.__globals__['validate_carrywith_config'])
        cls.config_dir=ROOT/'legged_gym/resources/config'
        cls.dataset=ROOT/'legged_gym/resources/dataset/dataset_carrybox'
        cls.ext=yaml.safe_load((cls.config_dir/'carrybox_pose_amp_r1_expanded_height.yaml').read_text())
        cls.ext['dataset_root']=str(cls.dataset)
        cls.names=[line.split()[1] for line in (cls.config_dir/'joint_id.txt').read_text().splitlines()]
        torch.set_num_threads(1)

    def temporary(self,config):
        handle=tempfile.NamedTemporaryFile(mode='w',suffix='.yaml',delete=False)
        yaml.safe_dump(config,handle);handle.close();path=Path(handle.name)
        self.addCleanup(path.unlink)
        return path

    def test_real_old_and_extended_loaders_and_root_override(self):
        for name in ['carrybox_hold_carrywith_amp.yaml','carrybox_pose_amp_r1_expanded.yaml',
                     'carrybox_pose_amp_r1_expanded_height.yaml']:
            for override in [None,str(self.dataset)]:
                lib=self.library(self.config_dir/name,str(self.config_dir/'joint_id.txt'),self.names,60,'cpu',.02,.7,override)
                stand=torch.arange(256)%2==0;obs=lib.get_expert_obs(256,stand)
                self.assertEqual(tuple(obs.shape),(256,55));self.assertTrue(torch.isfinite(obs).all())
                self.assertTrue(torch.equal(obs[:,-1],stand.float()))

    def test_original_weight_and_order_contract_stays_strict(self):
        config=yaml.safe_load((self.config_dir/'carrybox_hold_carrywith_amp.yaml').read_text())
        config['motions']['carryWith'][0]['weight']=4.
        with self.assertRaisesRegex(ValueError,'5:2:5'):
            self.validate(self.temporary(config))

    def test_legacy_checkpoint_identity_shape_is_unchanged(self):
        lib=self.library(self.config_dir/'carrybox_hold_carrywith_amp.yaml',str(self.config_dir/'joint_id.txt'),self.names,60,'cpu',.02,.7)
        self.assertEqual(set(lib.identity),{'source','config','files','weights','fps','control_dt',
                                             'pose_features','pose_history','condition'})

    def test_extension_rejects_legacy_ratio_drift(self):
        config=copy.deepcopy(self.ext);config['motions']['carryWith'][0]['weight']+=1
        with self.assertRaisesRegex(ValueError,'5:2:5'):
            self.validate(self.temporary(config))

    def test_extension_rejects_hash_tampering(self):
        config=copy.deepcopy(self.ext);config['motions']['carryWith'][-1]['sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'SHA-256 mismatch'):
            self.validate(self.temporary(config))

    def test_extension_rejects_duplicate_basename(self):
        config=copy.deepcopy(self.ext);config['motions']['carryWith'].append(copy.deepcopy(config['motions']['carryWith'][-1]))
        with self.assertRaisesRegex(ValueError,'duplicate expert basenames'):
            self.validate(self.temporary(config))

    def test_extension_rejects_nonpositive_weight_and_bad_version(self):
        config=copy.deepcopy(self.ext);config['motions']['hold'][-1]['weight']=0
        with self.assertRaisesRegex(ValueError,'positive'):
            self.validate(self.temporary(config))
        config=copy.deepcopy(self.ext);config['schema_version']=3
        with self.assertRaisesRegex(ValueError,'schema_version'):
            self.validate(self.temporary(config))

    def test_quarantined_clips_are_not_experts(self):
        entries=self.ext['motions']['carryWith']+self.ext['motions']['hold']
        files={Path(e['file']).name for e in entries}
        self.assertNotIn('r1_loco_B9_grasp.pt',files)
        self.assertNotIn('r1_omni_slow_walk_2.pt',files)
        self.assertNotIn('r1_omni_aug_lateral_left_1.pt',files)
        self.assertIn('r1_loco_B9_grasp_repaired.pt',files)
        self.assertNotIn('r1_omni_aug_turn_in_place_right_1.pt',files)
        self.assertNotIn('r1_omni_slow_walk_1.pt',files)
        self.assertNotIn('r1_omni_backward_1.pt',files)
        self.assertIn('r1_omni_slow_walk_1_reviewed.pt',files)
        self.assertIn('r1_omni_backward_1_reviewed.pt',files)
        for entry in entries:
            if entry['source_kind']=='generated':
                meta=json.loads((self.dataset/entry['metadata_file']).read_text())
                self.assertEqual(meta['kinematics'],'passed')
                self.assertEqual(meta['joint_names'],self.names)


if __name__=='__main__':unittest.main()
