"""Measure actual PoseAMPMotionLib sampling; no policy or optimization."""
import json
import sys
import tempfile
from unittest.mock import patch
import yaml
from common import *


def main():
    sys.path.insert(0,str(ROOT/'tests'))
    from test_vel_track_pose_amp import pose_motion_class
    cls=pose_motion_class()
    torch.set_num_threads(1)
    results={}
    paths=dict(before=REPORT/'before_omni_review/carrybox_pose_amp_r1_expanded.yaml',
               after=ROOT/'legged_gym/resources/config/carrybox_pose_amp_r1_expanded.yaml')
    original_multinomial=torch.multinomial
    for label,path in paths.items():
        config=yaml.safe_load(path.read_text())
        config['dataset_root']=str(DATA)
        with tempfile.TemporaryDirectory() as temporary:
            temporary_path=Path(temporary)/'experts.yaml'
            temporary_path.write_text(yaml.safe_dump(config))
            lib=cls(temporary_path,str(MAPPING),NAMES,60,'cpu',.02,.7)
        captured=[]
        def tracked(*args,**kwargs):
            ids=original_multinomial(*args,**kwargs)
            captured.append(ids.cpu().clone())
            return ids
        torch.manual_seed(20261202)
        finite=True
        with patch.object(torch,'multinomial',tracked):
            for _ in range(32):
                observations=lib.get_expert_obs(4096,torch.zeros(4096,dtype=torch.bool))
                finite=finite and bool(torch.isfinite(observations).all())
                assert observations.shape==(4096,55)
        ids=torch.cat(captured)
        counts=torch.bincount(ids,minlength=len(lib.entries['carryWith']))
        weights=lib.motion_weights['carryWith'];probability=weights/weights.sum()
        rows=[]
        for i,entry in enumerate(lib.entries['carryWith']):
            rows.append(dict(file=entry['file'],duration_s=float((lib.motion_len['carryWith'][i]-1)/60),
                             expected_probability=float(probability[i]),observed_probability=float(counts[i]/len(ids)),
                             samples=int(counts[i])))
        # Same RNG/weights with half as many valid frames: clip IDs must be
        # unchanged. In-memory only; no source tensor/file is edited.
        paired=[]
        for shorten in (False,True):
            if shorten:
                lib.motion_len['carryWith']=((lib.motion_len['carryWith']+1)//2).clamp_min(1)
            captured.clear();torch.manual_seed(42)
            with patch.object(torch,'multinomial',tracked):
                lib.get_expert_obs(4096,torch.zeros(4096,dtype=torch.bool))
            paired.append(captured[0])
        independent=bool(torch.equal(*paired))
        assert independent and finite
        results[label]=dict(config_sha256=sha(path),moving_samples=len(ids),shape=[4096,55],finite=finite,
                            half_duration_same_clip_ids=independent,entries=rows)
    write_json(REPORT/'omni_review_sampling.json',dict(
        method='Actual PoseAMPMotionLib; instrument torch.multinomial without changing outputs',
        optimizer_updates=0,results=results,
        interpretation='Clip probability depends on YAML weights, not duration. Within-clip pose coverage and dwell distribution still matter.'))
    print('Actual sampler: 131072 Moving samples per configuration; duration independence verified.')


if __name__=='__main__':main()
