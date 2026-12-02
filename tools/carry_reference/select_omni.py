"""Screen robot-object clips by sustained heading-frame trajectories.

No augmentation is created here; optional official variants are labelled.
Candidate windows require
at least two knee-flexion peaks per leg, and are audited after transplantation.
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from common import NAMES, REPORT, heading_stats, sha, write_json, quat_continuous
from fetch_omni import REVISION

DEFAULTS = dict(min_duration_s=3., max_duration_s=6., window_step_s=.25,
                fraction=.85, lateral_min=.08, lateral_vx_max=.08,
                lateral_dominance=1.8, yaw_leak_max=.15,
                turn_rate_min=.12, turn_speed_p90_max=.12,
                turn_path_max=.5, turn_displacement_max=.25, turn_angle_min_deg=30.,
                slow_vx_min=.08, slow_vx_max=.35, slow_vy_max=.08,
                backward_vx_min=.08, min_knee_peaks=2, knee_prominence=.08,
                smooth_sigma_s=.12, max_bad_run_s=.35, pelvis_tilt_max_deg=20.)


def joint_order(cache):
    # Drake position order follows the declared movable URDF joints for this
    # tree. Cross-check every name against PhysHSI, and archive the explicit map.
    names = [j.get('name') for j in ET.parse(cache/'models/g1/g1_29dof.urdf').getroot().findall('joint')
             if j.get('type') not in ('fixed','floating')]
    if len(names) != 29 or set(names) != set(NAMES):
        raise ValueError('Omni G1 joint names differ from the 29-joint contract')
    return names


def read_omni(path, order):
    with np.load(path, allow_pickle=False) as data:
        fps = float(np.asarray(data['fps']).reshape(-1)[0])
        qpos = np.array(data['qpos'], dtype=float)
    if qpos.ndim != 2 or qpos.shape[1] != 43 or not np.isfinite(qpos).all():
        raise ValueError('Expected finite official robot-object 43D qpos')
    if not np.allclose(np.linalg.norm(qpos[:, :4],axis=1), 1., atol=1e-3):
        raise ValueError('Omni root quaternion is not wxyz at qpos[:4]')
    return qpos[:, 4:7], quat_continuous(qpos[:, [1,2,3,0]]), qpos[:, 7:36][:, [order.index(n) for n in NAMES]], fps


def longest_bad(mask):
    edges = np.diff(np.r_[False, ~mask, False].astype(int))
    return max(np.where(edges == -1)[0]-np.where(edges == 1)[0], default=0)


def screen(cache, thresholds, include_source_augmentations=False, output=None):
    order = joint_order(cache)
    candidates = {k: [] for k in ['lateral_left','lateral_right','turn_in_place_left',
                                  'turn_in_place_right','slow_walk','backward']}
    inventory = []
    originals = sorted((cache/'robot-object').glob('*_original.npz'))
    sources = sorted((cache/'robot-object').glob('*.npz')) if include_source_augmentations else originals
    for path in sources:
        p,q,j,fps = read_omni(path, order)
        stats, velocity = heading_stats(p,q,fps)
        velocity = gaussian_filter1d(velocity, thresholds['smooth_sigma_s']*fps, axis=0)
        from scipy.spatial.transform import Rotation
        tilt=np.rad2deg(np.arccos(np.clip(Rotation.from_quat(q).as_matrix()[:,2,2],-1,1)))
        inventory.append(dict(file=path.name, sha256=sha(path), source_fps=fps, statistics=stats))
        file_best = {}
        for duration in np.arange(thresholds['min_duration_s'], thresholds['max_duration_s']+.1, 1.):
            span = round(duration*fps)+1
            for start in range(0,len(p)-span+1,max(1,round(thresholds['window_step_s']*fps))):
                end = start+span
                if tilt[start:end].max()>thresholds.get('pelvis_tilt_max_deg',20.):
                    continue
                vx,vy,w = velocity[start:end].T
                kpeaks = [len(find_peaks(j[start:end,k], prominence=thresholds['knee_prominence'],
                                        distance=max(1,int(.35*fps)))[0]) for k in [3,9]]
                if min(kpeaks) < thresholds['min_knee_peaks']:
                    continue
                actual,_ = heading_stats(p[start:end],q[start:end],fps)
                speed = np.hypot(vx,vy)
                masks = {}
                for direction,sign in [('left',1),('right',-1)]:
                    masks['lateral_'+direction] = ((sign*vy>=thresholds['lateral_min']) &
                        (abs(vx)<=thresholds['lateral_vx_max']) &
                        (sign*vy>=thresholds['lateral_dominance']*abs(vx)) & (abs(w)<=thresholds['yaw_leak_max']))
                    if (np.quantile(speed,.9)<=thresholds['turn_speed_p90_max'] and
                        actual['planar_path_m']<=thresholds['turn_path_max'] and
                        np.linalg.norm(p[end-1,:2]-p[start,:2])<=thresholds['turn_displacement_max'] and
                        sign*actual['heading_turn_deg']>=thresholds['turn_angle_min_deg']):
                        masks['turn_in_place_'+direction] = sign*w>=thresholds['turn_rate_min']
                masks['slow_walk'] = ((vx>=thresholds['slow_vx_min']) & (vx<=thresholds['slow_vx_max']) &
                                      (abs(vy)<=thresholds['slow_vy_max']) & (abs(w)<=thresholds['yaw_leak_max']))
                masks['backward'] = ((vx<=-thresholds['backward_vx_min']) &
                                    (abs(vy)<=thresholds['slow_vy_max']) & (abs(w)<=thresholds['yaw_leak_max']))
                for category,mask in masks.items():
                    fraction = float(mask.mean())
                    if fraction < thresholds['fraction'] or longest_bad(mask)/fps > thresholds['max_bad_run_s']:
                        continue
                    score = duration*fraction
                    if category not in file_best or score > file_best[category]['score']:
                        file_best[category] = dict(file=path.name, sha256=sha(path), source_fps=fps,
                            source_frames=[start,end], category=category, qualifying_fraction=fraction,
                            knee_peak_counts=kpeaks, score=score, statistics=actual,
                            mirrored=False, augmentation=not path.stem.endswith('_original'))
        for category,row in file_best.items():
            candidates[category].append(row)
    for rows in candidates.values():
        rows.sort(key=lambda row: (row['augmentation'],-row['score']))
    result = dict(dataset_revision=REVISION, thresholds=thresholds, original_files_scanned=len(originals),
                  total_files_scanned=len(sources),include_source_augmentations=include_source_augmentations,
                  excluded=('robot-terrain not screened' if include_source_augmentations else 'All _rot_, _trans_ and other augmented files; robot-terrain not screened'),
                  source_joint_names=order, target_joint_names=NAMES, candidates=candidates, inventory=inventory)
    write_json(output or REPORT/'omni_screening.json',result)
    print({category:len(rows) for category,rows in candidates.items()}, flush=True)
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--include-source-augmentations',action='store_true')
    parser.add_argument('--output',type=Path)
    for key,value in DEFAULTS.items():
        parser.add_argument('--'+key.replace('_','-'),type=type(value),default=value)
    args=parser.parse_args()
    screen(args.cache,{k:getattr(args,k) for k in DEFAULTS},args.include_source_augmentations,args.output)
