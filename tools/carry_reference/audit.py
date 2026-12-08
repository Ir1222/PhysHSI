"""Executed kinematic audit; report absolute and matched-donor errors separately.

User-authorized baseline policy: unchanged donor leg/ground artifacts may be
accepted within 2 mm additional penetration and 0.02 m/s additional slip. New
grasp or box/body collisions are never grandfathered by unrelated source data.
"""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull
from common import *

THRESHOLDS = dict(fk_m=2e-5, grasp_position_m=2e-5, grasp_rotation_rad=2e-5,
    hand_gap_m=.004, hand_penetration_m=.003, forbidden_box_penetration_m=.003,
    sole_penetration_m=.005, stance_slip_p95_m_s=.15, baseline_extra_penetration_m=.002,
    baseline_extra_slip_m_s=.02, joint_limit_rad=.005, joint_jump_rad=.25,
    robot_self_penetration_m=.01, box_min_clearance_m=.03, height_foot_pose_m=.001,
    static_com_outside_m=.003, slow_min_duration_s=2.5, derived_velocity_error=2e-4,
    height_foot_rotation_rad=.001, lateral_net_turn_max_deg=15.,
    root_speed_max_m_s=3.,root_rotation_step_max_rad=.12)


class IndependentFK:
    """URDF matrix-chain FK independent of the exporter's MuJoCo FK."""
    def __init__(self):
        pending=list(ET.parse(URDF).getroot().findall('joint'));self.order=[];known={'pelvis'}
        while pending:
            before=len(pending)
            for j in list(pending):
                parent=j.find('parent').get('link');child=j.find('child').get('link')
                if parent not in known:continue
                t=np.eye(4);o=j.find('origin');a={} if o is None else o.attrib
                t[:3,3]=numbers(a.get('xyz','0 0 0'))
                t[:3,:3]=R.from_euler('xyz',numbers(a.get('rpy','0 0 0'))).as_matrix()
                idx=NAMES.index(j.get('name')) if j.get('name') in NAMES else None
                axis=numbers(j.find('axis').get('xyz')) if idx is not None else None
                self.order.append((parent,child,t,idx,axis));known.add(child);pending.remove(j)
            if len(pending)==before:raise ValueError('URDF hierarchy unresolved')
    def __call__(self,pos,quat,joints):
        transforms={'pelvis':transform(pos,quat)}
        for parent,child,t,idx,axis in self.order:
            motion=np.eye(4)
            if idx is not None:motion[:3,:3]=R.from_rotvec(axis*joints[idx]).as_matrix()
            transforms[child]=transforms[parent]@t@motion
        return transforms


def geometry_metrics(data,robot,with_box=True):
    minima=[];foot_centers=[];sole_samples=[];forbidden=[];self_collision=[];com_outside=[];foot_pose_error=[]
    self_pairs={}
    for i,(p,q,j) in enumerate(zip(data['base_position'],data['base_quat'],data['joint_position'])):
        box=transform(p+data['box_pos_local'][i],data['box_quat'][i]) if with_box else transform([10,10,10],[0,0,0,1])
        robot.set(p,q,j,box)
        clouds=[robot.points(gs[0]) for gs in robot.foot_geoms]
        minima.append([pts[:,2].min() for pts in clouds])
        sole_samples.append(clouds)
        foot_centers.append([robot.pose(s+'_ankle_roll_link')[:3,3] for s in ['left','right']])
        depths=[];self_depths=[]
        for c in robot.data.contact:
            pair={int(c.geom1),int(c.geom2)}
            if robot.box_geom in pair and not pair.intersection(robot.hand_geoms):
                depths.append(float(c.dist))
            elif robot.box_geom not in pair and 0 not in pair:
                self_depths.append(float(c.dist))
                key='|'.join(sorted(robot.model.body(robot.model.geom_bodyid[g]).name for g in pair))
                self_pairs[key]=min(self_pairs.get(key,0.),float(c.dist))
        forbidden.append(min(depths,default=0.));self_collision.append(min(self_depths,default=0.))
        points=np.concatenate(clouds)
        support=points[points[:,2] < .004,:2]
        if len(support)>=3:
            try:
                hull=ConvexHull(support)
                rm=robot.model.body_subtreemass[robot.model.body('pelvis').id]
                com=(robot.data.subtree_com[robot.model.body('pelvis').id]*rm+
                     robot.data.xpos[robot.model.body('reference_box').id]*robot.model.body_mass[robot.model.body('reference_box').id])/(rm+robot.model.body_mass[robot.model.body('reference_box').id])
                com_outside.append(float(np.max(hull.equations[:,:2]@com[:2]+hull.equations[:,2])))
            except Exception:
                com_outside.append(None)
        else:com_outside.append(None)
    minima=np.array(minima);foot_centers=np.array(foot_centers)
    slip=[]
    # Compare the same material sole vertices on adjacent frames, only when
    # close to the floor in both frames. Do not count swing-foot motion as slip.
    for i in range(1,len(minima)):
        for side in range(2):
            a,b=sole_samples[i-1][side],sole_samples[i][side]
            mask=(a[:,2]<.015)&(b[:,2]<.015)
            if mask.any():
                slip.append(float(np.median(np.linalg.norm(b[mask,:2]-a[mask,:2],axis=1)*FPS)))
    return dict(sole_min_z_m=float(minima.min()),
        sole_min_per_foot_m=minima.min(axis=0).tolist(),
        stance_slip_p95_m_s=float(np.quantile(slip,.95)) if slip else 0.,
        stance_slip_max_m_s=max(slip,default=0.),stance_samples=len(slip),
        foot_center_range_m=np.ptp(foot_centers,axis=0).tolist(),
        forbidden_box_min_signed_contact_m=min(forbidden),
        robot_self_min_signed_contact_m=min(self_collision),
        robot_self_contact_pairs_m=self_pairs,
        total_com_max_outside_support_m=max((x for x in com_outside if x is not None),default=None),
        com_support_valid_frames=sum(x is not None for x in com_outside))


def donor_data(meta):
    if meta['group']=='local':
        d=load(ROOT/meta['source']);a,b=meta['source_frames']
        return {k: v[a:b] for k,v in d.items() if isinstance(v,np.ndarray) and v.ndim>0}
    if meta['group']=='omni':
        from select_omni import read_omni,joint_order
        source=Path(meta['source']);cache=source.parent.parent
        p,q,j,f=read_omni(source,joint_order(cache));a,b=meta['source_frames']
        p,q,j=resample(p[a:b],q[a:b],j[a:b],f)
        return dict(base_position=p,base_quat=q,joint_position=j)
    return None


def audit_clip(path,template,donor_baseline=None):
    meta=json.loads(path.with_suffix('.json').read_text());d=load(path)
    robot=Robot(template['box_size_m'],template['box_mass_kg']);fk=IndependentFK();n=len(d['base_height'])
    failures=[];accepted=[]
    expected={'base_position':(n,3),'base_quat':(n,4),'joint_position':(n,29),
              'joint_velocity':(n,29),'link_position':(n,5,3),'base_height':(n,),
              'box_pos_local':(n,3),'box_quat':(n,4),'pelvis_ground_height':(n,)}
    for key,shape in expected.items():
        if key not in d or d[key].shape!=shape or not np.isfinite(d[key]).all():failures.append('field_'+key)
    if any(isinstance(value,np.ndarray) and not np.isfinite(value).all() for value in d.values()):
        failures.append('nonfinite_derived_field')
    if failures:raise ValueError(str(failures))
    if meta['fps']!=60 or meta['joint_names']!=NAMES or sha(path)!=meta['sha256']:failures.append('identity_fps_mapping')
    qerr=max(float(abs(np.linalg.norm(d[k],axis=1)-1).max()) for k in ['base_quat','box_quat'])
    if qerr>1e-5 or any(np.any(np.sum(d[k][1:]*d[k][:-1],axis=1)<0) for k in ['base_quat','box_quat']):failures.append('quaternion')
    fkerr=[];herror=[];grasp_position=[];grasp_rotation=[];bottom=[];feet_error=[];feet_rotation_error=[]
    for i,(p,q,j) in enumerate(zip(d['base_position'],d['base_quat'],d['joint_position'])):
        transforms=fk(p,q,j);box=transform(p+d['box_pos_local'][i],d['box_quat'][i])
        ends=np.array([transforms[name][:3,3]-p for name in ENDPOINTS])
        fkerr.append(np.linalg.norm(ends-d['link_position'][i],axis=1).max())
        herror.append(abs(-ends[2:4,2].min()-d['base_height'][i]))
        for side,expected_grasp in zip(['left','right'],template['T_box_hands']):
            actual=np.linalg.inv(box)@transforms[side+'_rubber_hand']
            target=np.asarray(expected_grasp)
            grasp_position.append(np.linalg.norm(actual[:3,3]-target[:3,3]))
            grasp_rotation.append(np.linalg.norm(R.from_matrix(target[:3,:3].T@actual[:3,:3]).as_rotvec()))
        bottom.append(box[2,3]-np.abs(box[2,:3])@ (np.array(template['box_size_m'])/2))
        if meta['group']=='height':
            feet_error.append(max(np.linalg.norm(transforms[s+'_ankle_roll_link'][:3,3]-np.asarray(t)[:3,3])
                                  for s,t in zip(['left','right'],template['foot_world_poses'])))
            feet_rotation_error.append(max(np.linalg.norm(R.from_matrix(np.asarray(t)[:3,:3].T@transforms[s+'_ankle_roll_link'][:3,:3]).as_rotvec())
                                           for s,t in zip(['left','right'],template['foot_world_poses'])))
    metrics=dict(fk_max_error_m=float(max(fkerr)),base_height_error_m=float(max(herror)),
        hand_box_position_error_m=float(max(grasp_position)),hand_box_rotation_error_rad=float(max(grasp_rotation)),
        quaternion_norm_error=qerr,box_bottom_min_m=float(min(bottom)),
        joint_limit_excess_rad=float(max(0,np.max(robot.limits[:,0]-d['joint_position']),np.max(d['joint_position']-robot.limits[:,1]))),
        joint_speed_max_rad_s=float(abs(d['joint_velocity']).max()),
        joint_speed_limit_ratio_max=float(np.max(abs(d['joint_velocity'])/robot.limits[:,2])),
        joint_step_max_rad=float(abs(np.diff(d['joint_position'],axis=0)).max()),
        recomputed_joint_velocity_error_rad_s=float(abs(derivative(d['joint_position'])-d['joint_velocity']).max()))
    rotation=R.from_quat(d['base_quat'])
    metrics['pelvis_tilt_max_deg']=float(np.rad2deg(np.arccos(np.clip(rotation.as_matrix()[:,2,2],-1,1))).max())
    reviewed_tilt_limit=meta.get('review',{}).get('thresholds',{}).get('pelvis_tilt_max_deg')
    if reviewed_tilt_limit is not None and metrics['pelvis_tilt_max_deg']>reviewed_tilt_limit:
        failures.append('reviewed_pelvis_tilt')
    metrics['root_speed_max_m_s']=float(np.linalg.norm(d['base_linear_velocity'],axis=1).max())
    metrics['root_angular_speed_max_rad_s']=float(np.linalg.norm(d['base_angular_velocity'],axis=1).max())
    metrics['root_rotation_step_max_rad']=float(np.linalg.norm((rotation[1:]*rotation[:-1].inv()).as_rotvec(),axis=1).max())
    if metrics['root_speed_max_m_s']>THRESHOLDS['root_speed_max_m_s'] or metrics['root_rotation_step_max_rad']>THRESHOLDS['root_rotation_step_max_rad']:
        failures.append('root_velocity_or_rotation_spike')
    contact_evidence=REPORT/'grasp_contact_geometry_audit.json'
    evidence=json.loads(contact_evidence.read_text())
    if evidence['status']!='passed' or evidence['template_sha256']!=sha(REPORT/'grasp_template.json'):
        failures.append('template_contact_surface_audit')
    metrics['contact_surface_evidence_sha256']=sha(contact_evidence)
    bp=d['base_position']+d['box_pos_local']
    velocity_errors=[metrics['recomputed_joint_velocity_error_rad_s']]
    for key,value in [('base_linear_velocity',derivative(d['base_position'].astype(float))),
                      ('box_linear_velocity',derivative(bp.astype(float))),
                      ('base_angular_velocity',angular_velocity(d['base_quat'])),
                      ('box_angular_velocity',angular_velocity(d['box_quat']))]:
        error=float(abs(d[key]-value).max());metrics[key+'_recomputed_error']=error;velocity_errors.append(error)
    if max(velocity_errors)>THRESHOLDS['derived_velocity_error']:failures.append('derived_velocity_consistency')
    if abs(d['box_height_global']-bp[:,2]).max()>2e-6 or abs(d['pelvis_ground_height']-d['base_position'][:,2]).max()>2e-6:
        failures.append('height_field_consistency')
    metrics.update(geometry_metrics(d,robot))
    baseline=donor_data(meta) if donor_baseline is None else donor_baseline
    donor=None
    if baseline is not None:
        donor=geometry_metrics(baseline,robot,with_box=False)
        donor['root_position_max_difference_m']=float(abs(baseline['base_position']-d['base_position']).max())
        donor['legs_max_difference_rad']=float(abs(baseline['joint_position'][:,:12]-d['joint_position'][:,:12]).max())
    for name,failed in [
        ('independent_fk',metrics['fk_max_error_m']>THRESHOLDS['fk_m'] or metrics['base_height_error_m']>THRESHOLDS['fk_m']),
        ('grasp_transform',metrics['hand_box_position_error_m']>THRESHOLDS['grasp_position_m'] or metrics['hand_box_rotation_error_rad']>THRESHOLDS['grasp_rotation_rad']),
        ('box_body_collision',metrics['forbidden_box_min_signed_contact_m'] < -THRESHOLDS['forbidden_box_penetration_m']),
        ('box_ground',metrics['box_bottom_min_m']<THRESHOLDS['box_min_clearance_m']),
        ('joint_limits',metrics['joint_limit_excess_rad']>THRESHOLDS['joint_limit_rad']),
        ('joint_velocity',metrics['joint_speed_limit_ratio_max']>1 or metrics['joint_step_max_rad']>THRESHOLDS['joint_jump_rad'])]:
        if failed:failures.append(name)
    # Grasp geometry is invariant under the transplant's common SE(3).
    for row in template['contact_geometry']:
        if not -THRESHOLDS['hand_penetration_m']<=row['signed_separation_m']<=THRESHOLDS['hand_gap_m'] or not row['contact_patch_points_box_m']:
            failures.append('hand_contact_geometry')
    for name,key,limit,extra in [('foot_penetration','sole_min_z_m',-THRESHOLDS['sole_penetration_m'],THRESHOLDS['baseline_extra_penetration_m']),
                               ('robot_self_collision','robot_self_min_signed_contact_m',-THRESHOLDS['robot_self_penetration_m'],THRESHOLDS['baseline_extra_penetration_m'])]:
        if metrics[key]<limit:
            same_pairs=(name!='robot_self_collision' or all(
                depth>=donor['robot_self_contact_pairs_m'].get(pair,0.)-extra
                for pair,depth in metrics['robot_self_contact_pairs_m'].items())) if donor is not None else False
            if donor is not None and metrics[key]>=donor[key]-extra and same_pairs:
                accepted.append(dict(check=name,reason='User-authorized matched-donor tolerance',new=metrics[key],original=donor[key],max_additional_m=extra))
            else:failures.append(name)
    key='stance_slip_p95_m_s'
    if metrics[key]>THRESHOLDS[key]:
        if donor is not None and metrics[key]<=donor[key]+THRESHOLDS['baseline_extra_slip_m_s']:
            accepted.append(dict(check='foot_slip',reason='User-authorized matched-donor tolerance',new=metrics[key],original=donor[key]))
        else:failures.append('foot_slip')
    if meta['group']=='height':
        metrics['foot_target_error_m']=float(max(feet_error))
        metrics['foot_target_rotation_error_rad']=float(max(feet_rotation_error))
        if max(feet_error)>THRESHOLDS['height_foot_pose_m']:failures.append('height_feet_constraint')
        if max(feet_rotation_error)>THRESHOLDS['height_foot_rotation_rad']:failures.append('height_feet_orientation')
        if metrics['com_support_valid_frames']!=n or metrics['total_com_max_outside_support_m']>THRESHOLDS['static_com_outside_m']:
            failures.append('static_total_com_support')
    if meta['category']=='slow_walk' and meta['statistics']['duration_s']<THRESHOLDS['slow_min_duration_s']:
        failures.append('slow_walk_too_short_min_2p5s')
    if meta['category'].startswith('lateral_') and abs(meta['statistics']['heading_turn_deg'])>THRESHOLDS['lateral_net_turn_max_deg']:
        failures.append('lateral_yaw_drift_above_15deg')
    meta.update(kinematics='failed' if failures else 'passed',audit=dict(thresholds=THRESHOLDS,metrics=metrics,
        donor_baseline=donor,accepted_inherited_artifacts=accepted,failures=failures,
        evidence='Every frame: independent URDF FK and actual URDF mesh convex collision geometry; no dynamics claim'))
    if meta.get('physics')=='not_run':
        meta['physics_reason']='Native simulator available; native joint-PD failed original HOLD baseline. '
        meta['physics_reason']+='No qualified reference pose/height tracking controller; source frozen-policy rollout validates only its observed grasp. '
        meta['physics_evidence']='evaluation/carry_reference_round1/physics_baseline_pd.json'
    write_json(path.with_suffix('.json'),meta)
    print(path.name,meta['kinematics'],failures,'inherited',[x['check'] for x in accepted],flush=True)
    return meta


def load_configs(paths,samples=4096,motion_root=None):
    # Reuse the repository's established CPU adapter. It imports the real
    # MotionLib and quaternion math, bypassing only simulator package init.
    sys.path.insert(0,str(ROOT/'tests'))
    from test_vel_track_pose_amp import pose_motion_class
    cls=pose_motion_class();torch.set_num_threads(1);torch.manual_seed(17)
    result=[]
    for path in paths:
        lib=cls(path,str(MAPPING),NAMES,60,'cpu',.02,.7,motion_root)
        modes=torch.arange(samples)%2==0
        obs=lib.get_expert_obs(samples,modes)
        if obs.shape!=(samples,55) or not torch.isfinite(obs).all():raise ValueError('PoseAMP output contract')
        if not torch.equal(obs[:,-1],modes.float()):raise ValueError('PoseAMP condition changed')
        result.append(dict(config=str(path),shape=list(obs.shape),finite=True,identity=lib.identity,
                           observed_mode_counts=[int((~modes).sum()),int(modes.sum())]))
        print('loaded',path,obs.shape,flush=True)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only');parser.add_argument('--load',nargs='+',type=Path);parser.add_argument('--motion-root')
    args=parser.parse_args()
    if args.load:
        write_json(REPORT/('loader_audit_override.json' if args.motion_root else 'loader_audit.json'),load_configs(args.load,motion_root=args.motion_root))
    else:
        template=json.loads((REPORT/'grasp_template.json').read_text())
        clips=[audit_clip(p,template) for p in sorted(OUT.glob('*.pt')) if not args.only or args.only in p.name]
        write_json(REPORT/('audit_'+args.only+'.json' if args.only else 'kinematic_audit.json'),clips)
