"""Reproduce the targeted Omni revision after visual review (no synthetic padding).

Keep previous .pt files and metadata intact. Re-export genuine contiguous source
intervals, audit them, then record explicit training-selection decisions.
"""
import argparse
import json
import shutil
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from common import *
from select_omni import read_omni, joint_order, longest_bad
from audit import audit_clip

SPECS = [
    ('r1_omni_slow_walk_1.pt', 'r1_omni_slow_walk_1_reviewed.pt', 18, 129),
    ('r1_omni_backward_1.pt', 'r1_omni_backward_1_reviewed.pt', 93, 153),
]


def orientation(quat):
    rotation = R.from_quat(quat)
    angles = rotation.as_euler('xyz', degrees=True)
    tilt = np.rad2deg(np.arccos(np.clip(rotation.as_matrix()[:, 2, 2], -1, 1)))
    return dict(pelvis_pitch_deg=[float(angles[:, 1].min()), float(angles[:, 1].max())],
                pelvis_roll_deg=[float(angles[:, 0].min()), float(angles[:, 0].max())],
                pelvis_tilt_max_deg=float(tilt.max()))


def main(cache):
    historical = REPORT / 'before_omni_review'
    historical.mkdir(exist_ok=True)
    # A one-time snapshot of prior manifests/configs, not a mutable backup.
    snapshots = list((ROOT/'legged_gym/resources/config').glob('carrybox_pose_amp_r1_*.yaml'))
    snapshots += [REPORT/name for name in ['README.md', 'manifest.json', 'sampling_distribution.json',
        'loader_audit.json', 'loader_audit_override.json', 'registry_load.json', 'native_reference_headless.json',
        'native_reference_viewer.json', 'provenance.json', 'artifact_checksums.sha256', 'kinematic_audit.json']]
    for path in snapshots:
        target = historical / path.name
        if path.exists() and not target.exists():
            shutil.copy2(path, target)
    template = json.loads((REPORT/'grasp_template.json').read_text())
    order = joint_order(cache)
    records = []
    exclusions = {}
    for old_name, new_name, start, end in SPECS:
        old_path = OUT/old_name
        old = json.loads(old_path.with_suffix('.json').read_text())
        source = cache/'robot-object'/Path(old['source']).name
        if sha(source) != old['source_sha256']:
            raise ValueError('Source changed: ' + str(source))
        p, q, j, fps = read_omni(source, order)
        _, velocity = heading_stats(p, q, fps)
        smooth = gaussian_filter1d(velocity, .2*fps, axis=0)[start:end]
        vx, vy, yaw = smooth.T
        thresholds = dict(fraction_min=.8, max_bad_run_s=.4, smooth_sigma_s=.2,
                          pelvis_tilt_max_deg=20., min_knee_peaks_per_leg=2,
                          knee_prominence_rad=.03, knee_peak_spacing_s=.35)
        if old['category'] == 'slow_walk':
            thresholds.update(vx_min=.08, vx_max=.35, vy_abs_max=.08, yaw_abs_max=.5)
            mask = (vx >= .08) & (vx <= .35) & (abs(vy) <= .08) & (abs(yaw) <= .5)
            change = 'Yaw-leak threshold 0.35 -> 0.50 rad/s; permits gentle heading change during slow walking.'
        else:
            thresholds.update(vx_max=-.08, vy_to_abs_vx_max=.5, yaw_abs_max=.35)
            mask = (vx <= -.08) & (abs(vy) <= .5*abs(vx)) & (abs(yaw) <= .35)
            change = 'Replace absolute |vy| <= 0.08 m/s with |vy| <= 0.5|vx|: backward-dominant, not pure straight reverse.'
        peaks = [find_peaks(j[start:end, k], prominence=.03, distance=int(.35*fps))[0].tolist() for k in (3, 9)]
        posture = orientation(q[start:end])
        checks = dict(qualifying_fraction=float(mask.mean()), longest_bad_run_s=longest_bad(mask)/fps,
                      knee_peak_frames_relative=peaks, **posture)
        if (mask.mean() < .8 or longest_bad(mask)/fps > .4 or min(map(len, peaks)) < 2
                or posture['pelvis_tilt_max_deg'] > 20.):
            raise ValueError('Reviewed interval fails declared selection: ' + new_name)
        old_start, old_end = old['source_frames']
        review = dict(reason='User visual review: genuine duration extension and removal of backward bending tail',
                      replaces=old_name, previous_source_frames=[old_start, old_end],
                      previous_duration_s=old['statistics']['duration_s'],
                      previous_orientation=orientation(load(old_path)['base_quat']),
                      thresholds=thresholds, threshold_change=change, checks=checks,
                      interpolation='No loop, time scaling, reversal, mirroring, or root-orientation editing',
                      removed_source_frames=[end, old_end] if end < old_end else None,
                      added_source_intervals=([[start, old_start]] if start < old_start else [])+
                                             ([[old_end, end]] if end > old_end else []))
        rp, rq, rj = resample(p[start:end], q[start:end], j[start:end], fps)
        rj[:, 12:] = np.asarray(template['joint_position'])[12:]
        metadata = dict(source=str(source), source_sha256=sha(source), source_frames=[start, end],
                        source_fps=fps, group='omni', category=old['category'], augmentation=False,
                        dataset_revision=old['dataset_revision'], review=review,
                        resampling='60 FPS, linear positions/joints, shortest-path SLERP',
                        conversion='Original Omni root/legs; unchanged PhysHSI template waist/arms/box')
        export(OUT/new_name, rp, rq, rj, template, metadata)
        audited = audit_clip(OUT/new_name, template)
        if audited['kinematics'] != 'passed':
            raise ValueError('Reviewed clip failed geometry audit; configs have not been changed: ' + new_name)
        records.append(dict(file=new_name, sha256=audited['sha256'], statistics=audited['statistics'],
                            kinematics=audited['kinematics'], physics=audited['physics'], review=review))
        exclusions[old_name] = dict(sha256=sha(old_path), reason='Superseded by reviewed contiguous source interval',
                                   replacement=new_name)
    turn = OUT/'r1_omni_aug_turn_in_place_right_1.pt'
    exclusions[turn.name] = dict(sha256=sha(turn), reason='Visual review rejects deeply bent pelvis posture for normal carry reference',
                                orientation=orientation(load(turn)['base_quat']),
                                note='Previous geometry pass remains historical evidence; it is not a posture suitability guarantee.')
    write_json(REPORT/'omni_review_decisions.json', dict(
        scope='Explicit training selection review; original files and kinematic statuses retained',
        excluded=exclusions, replacements=records,
        moving_budgets=dict(legacy=200/3, local=20., omni=40/3),
        weight_reason='Keep each retained Omni clip at 6.6667% of Moving. Return withdrawn turn mass to legacy CarryWith in 5:2:5 ratio.',
        duration_note='Single-frame Pose AMP chooses clip by weight, then time uniformly within that clip. Duration is not a clip-selection multiplier.'))
    write_json(REPORT/'kinematic_audit.json',[
        json.loads(path.with_suffix('.json').read_text()) for path in sorted(OUT.glob('*.pt'))])
    print('Reviewed source intervals exported and audited; run configure.py to activate them.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    main(parser.parse_args().cache)
