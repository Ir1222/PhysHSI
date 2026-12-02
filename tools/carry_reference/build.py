"""Build one grasp template, local transplants, Omni transplants and foot-IK heights."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from common import *
from select_omni import joint_order, read_omni

LOCO = ['B3_-_walk1_stageii.pt', 'B1_-_stand_to_walk_stageii.pt',
        'B2_-_walk_to_stand_t2_stageii.pt', 'B9_-_walk_turn_left_(90)_stageii.pt',
        'B12_-_walk_turn_right_(90)_stageii.pt']


def make_template(rollout):
    d = np.load(rollout, allow_pickle=False)
    robot = Robot(d['box_size'][0,0], float(d['box_mass'][0,0]))
    score = (np.linalg.norm(d['root'][:,0,7:10],axis=1) +
             .4*np.linalg.norm(d['box'][:,0,7:10],axis=1) +
             .01*np.linalg.norm(d['joint_velocity'][:,0],axis=1))
    selected = None
    checked = []
    for i in np.argsort(score):
        if i < 500 or d['phase'][i,0] != 1 or d['reset'][max(0,i-50):i+1].any():
            continue
        root, box, joints = d['root'][i,0], d['box'][i,0], d['joints'][i,0]
        tb = transform(box[:3], box[3:7])
        robot.set(root[:3],root[3:7],joints,tb)
        hand_dist = [robot.distance(g)[0] for g in robot.hand_geoms]
        feet = [min(robot.points(g)[:,2].min() for g in gs) for gs in robot.foot_geoms]
        bad = [float(c.dist) for c in robot.data.contact if robot.box_geom in (c.geom1,c.geom2)
               and not set((c.geom1,c.geom2)).intersection(robot.hand_geoms) and c.dist < -.003]
        checked.append(dict(frame=int(i), score=float(score[i]), hand_distance_m=hand_dist,
                            sole_min_z_m=feet, forbidden_box_contact_depths_m=bad))
        if min(hand_dist)>-.003 and max(hand_dist)<.004 and min(feet)>-.003 and max(feet)<.003 and not bad:
            selected=int(i)
            break
        if len(checked)>=100:
            break
    write_json(REPORT/'template_candidates.json',checked)
    if selected is None:
        raise ValueError('No geometrically acceptable rollout grasp template')
    relative = np.linalg.inv(transform(root[:3],root[3:7])) @ tb
    hands = [np.linalg.inv(tb) @ robot.pose(side+'_rubber_hand') for side in ['left','right']]
    palm = [np.linalg.inv(tb) @ robot.pose(side+'_palm_link') for side in ['left','right']]
    geometry=[]
    for side,g in zip(['left','right'],robot.hand_geoms):
        points=(robot.points(g)-tb[:3,3])@tb[:3,:3]
        # Contact-facing side selected from actual local hand position, not a palm origin.
        center=points.mean(0)
        face=int(np.argmax(np.abs(center)/(robot.box_size/2)))
        sign=float(np.sign(center[face]))
        distance=sign*points[:,face]-robot.box_size[face]/2
        tangents=[axis for axis in range(3) if axis!=face]
        valid=np.all(np.abs(points[:,tangents])<=robot.box_size[tangents]/2+.003,axis=1)
        patch=points[valid & (distance < distance[valid].min()+.003)]
        geometry.append(dict(side=side, link=side+'_rubber_hand',
            collision_mesh=side+'_rubber_hand.STL', mesh_sha256=sha(URDF.parent.parent/'meshes'/(side+'_rubber_hand.STL')),
            box_face_axis=face, box_face_sign=sign,
            contact_patch_points_box_m=patch.tolist(),
            hand_rotation_in_box=hands[len(geometry)][:3,:3].tolist(),
            palm_rotation_in_box=palm[len(geometry)][:3,:3].tolist(),
            signed_separation_m=hand_dist[len(geometry)],
            convention='Actual convex collision mesh; SAT separation or mj_collision penetration'))
    template=dict(source=str(rollout.relative_to(ROOT)),source_sha256=sha(rollout),source_frame=selected,
        source_time_s=selected*.02, source_fps=50, source_evidence='Frozen-policy Isaac Gym free-box standing rollout',
        qualification='Observed in free-box rollout; transplant/IK references still require independent physics checks',
        box_size_m=d['box_size'][selected,0].tolist(),box_mass_kg=float(d['box_mass'][selected,0]),
        robot_asset=str(URDF.relative_to(ROOT)),robot_sha256=sha(URDF),joint_names=NAMES,
        waist=joints[12:15].tolist(),arms_wrists=joints[15:].tolist(),joint_position=joints.tolist(),
        base_position=root[:3].tolist(),base_quat=root[3:7].tolist(),
        T_pelvis_box=relative.tolist(),T_box_hands=[t.tolist() for t in hands],
        T_box_palms=[t.tolist() for t in palm],contact_geometry=geometry,
        foot_world_poses=[robot.pose(s+'_ankle_roll_link').tolist() for s in ['left','right']],
        source_score=float(score[selected]),grasp='Bilateral opposed rubber-hand mesh contact; preserve observed full box rotation')
    write_json(REPORT/'grasp_template.json',template)
    print('template frame',selected,'box',template['box_size_m'],'height',root[2],flush=True)
    return template


def local(template, only=None):
    result=[]
    for filename in LOCO:
        if only and filename.split('_')[0]!=only:
            continue
        source=DATA/'loco_direction'/filename
        d=load(source)
        _,v=heading_stats(d['base_position'],d['base_quat'])
        start,end=0,len(v)
        if filename.startswith(('B1_','B2_')):
            from scipy.ndimage import uniform_filter1d
            active=uniform_filter1d(np.linalg.norm(v[:,:2],axis=1),size=21)>.08
            ids=np.where(active)[0]
            if len(ids):
                start=max(0,int(ids[0])-24)
                end=min(len(v),int(ids[-1])+25)
        p=d['base_position'][start:end].copy();q=d['base_quat'][start:end].copy()
        j=d['joint_position'][start:end].copy();j[:,12:]=np.asarray(template['joint_position'])[12:]
        name='r1_loco_'+filename.split('_')[0]+'_grasp.pt'
        stats,_=heading_stats(p,q)
        category=('walk_turn_left' if stats['heading_turn_deg']>20 else 'walk_turn_right') if filename.startswith(('B9_','B12_')) else 'forward_start_stop' if filename.startswith(('B1_','B2_')) else 'forward_walk'
        meta=dict(source=str(source.relative_to(ROOT)),source_sha256=sha(source),source_frames=[start,end],
                  source_fps=60,category=category,group='local',
                  conversion='Root and all 12 leg joints unchanged; fixed template waist/arms; pelvis-relative box SE(3)',
                  trim=dict(speed_threshold_m_s=.08,smoothing_frames=21,transition_padding_frames=24),
                  resampling='none',ground_z_m=0.,ground_note='Original world Z retained; penetration is audited, never corrected silently')
        result.append(export(OUT/name,p,q,j,template,meta))
        print('exported',name,flush=True)
    write_json(REPORT/'carrywith2_heading_statistics.json',heading_stats(**{
        'pos':load(DATA/'carryWith/carrywith2.pt')['base_position'],
        'quat':load(DATA/'carryWith/carrywith2.pt')['base_quat']})[0])
    return result


def omni(template,cache):
    screening=json.loads((REPORT/'omni_screening.json').read_text())
    result=[]
    for category,rows in screening['candidates'].items():
        for rank,row in enumerate(rows[:5]):
            source=cache/'robot-object'/row['file']
            p,q,j,fps=read_omni(source,joint_order(cache))
            start,end=row['source_frames']
            p,q,j=resample(p[start:end],q[start:end],j[start:end],fps)
            j[:,12:]=np.asarray(template['joint_position'])[12:]
            meta=dict(row,source=str(source),source_sha256=sha(source),group='omni',
                dataset_revision=screening['dataset_revision'],resampling='60 FPS, linear positions/joints, shortest-path SLERP',
                conversion='Omni root/legs only; PhysHSI template waist/arms/box; no augmentation',
                screening_thresholds=screening['thresholds'])
            result.append(export(OUT/('r1_omni_'+category+'_'+str(rank+1)+'.pt'),p,q,j,template,meta))
    return result


def omni_augmented(template,cache):
    """Only missing categories, explicitly flagged official retarget augmentations."""
    screening=json.loads((REPORT/'omni_screening_augmented.json').read_text())
    order=joint_order(cache);result=[]
    for category in ['lateral_left','turn_in_place_right']:
        rows=screening['candidates'][category]
        if not rows:continue
        row=rows[0];source=cache/'robot-object'/row['file']
        parent=source.with_name(re.sub(r'_(rot|trans)_\d+\.npz$','_original.npz',source.name))
        p,q,j,fps=read_omni(source,order);op,oq,oj,of=read_omni(parent,order)
        a,b=row['source_frames']
        if j.shape!=oj.shape or fps!=of:raise ValueError('Cannot align source augmentation to original')
        difference=float(np.max(abs(j[a:b,:12]-oj[a:b,:12])))
        if difference<1e-4:raise ValueError('Pure global rigid transform cannot count as new footsteps')
        p,q,j=resample(p[a:b],q[a:b],j[a:b],fps);j[:,12:]=np.asarray(template['joint_position'])[12:]
        meta=dict(row,source=str(source),source_sha256=sha(source),group='omni',
            dataset_revision=screening['dataset_revision'],resampling='60 FPS, linear positions/joints, shortest-path SLERP',
            augmentation=True,source_augmentation='Official retargeted '+('rot' if '_rot_' in source.name else 'trans')+' variant',
            independent_demonstration=False,parent_original_source=str(parent),parent_original_sha256=sha(parent),
            legs_difference_from_parent_max_rad=difference,
            conversion='Actual augmented root/legs transplanted; not a global rotation of forward motion; PhysHSI grasp retained',
            screening_thresholds=screening['thresholds'])
        result.append(export(OUT/('r1_omni_aug_'+category+'_1.pt'),p,q,j,template,meta))
    return result


def heights(template):
    robot=Robot(template['box_size_m'],template['box_mass_kg'])
    p0=np.asarray(template['base_position']);q0=np.asarray(template['base_quat'])
    j0=np.asarray(template['joint_position']);boxrel=np.asarray(template['T_pelvis_box'])
    feet=[np.asarray(t) for t in template['foot_world_poses']]
    robot.set(p0,q0,j0,transform(p0,q0)@boxrel)
    sole_points=np.concatenate([robot.points(g) for gs in robot.foot_geoms for g in gs])
    support=ConvexHull(sole_points[sole_points[:,2]<.004,:2]).equations
    initial=np.r_[j0[:12],p0[:2]]
    lower=np.r_[robot.limits[:12,0],p0[:2]-.04]
    upper=np.r_[robot.limits[:12,1],p0[:2]+.04]
    # Height IK never permits hyperextended knees even if the asset has a small negative range.
    lower[[3,9]]=0.02
    previous=np.clip(initial,lower+1e-8,upper-1e-8)
    logs=[]

    def solve(height):
        nonlocal previous
        prior=previous.copy()
        def residual(x):
            p=np.r_[x[12:],height];j=np.r_[x[:12],j0[12:]]
            robot.set(p,q0,j,transform(p,q0)@boxrel)
            error=[]
            for side,target in zip(['left','right'],feet):
                pose=robot.pose(side+'_ankle_roll_link')
                error.extend((pose[:3,3]-target[:3,3])*100)
                error.extend(R.from_matrix(target[:3,:3].T@pose[:3,:3]).as_rotvec()*10)
            com=robot.data.subtree_com[robot.model.body('pelvis').id]
            rm=robot.model.body_subtreemass[robot.model.body('pelvis').id]
            total=(com*rm+robot.data.xpos[robot.model.body('reference_box').id]*template['box_mass_kg'])/(rm+template['box_mass_kg'])
            outside=support[:,:2]@total[:2]+support[:,2]+.005
            error.extend(np.maximum(outside,0)*30)
            error.extend((x-prior)*.001)
            error.extend((x[12:]-p0[:2])*.1)
            return error
        fit=least_squares(residual,previous,bounds=(lower,upper),xtol=1e-10,ftol=1e-10,gtol=1e-10,max_nfev=150)
        previous=fit.x
        p=np.r_[fit.x[12:],height];j=np.r_[fit.x[:12],j0[12:]]
        residual(fit.x)
        errors=[np.linalg.norm(robot.pose(s+'_ankle_roll_link')[:3,3]-t[:3,3]) for s,t in zip(['left','right'],feet)]
        logs.append(dict(height=float(height),foot_error_m=[float(v) for v in errors],nfev=int(fit.nfev),success=bool(fit.success)))
        if max(errors)>.001:
            raise ValueError('Foot IK residual exceeds 1 mm at '+str(height))
        return p,j

    # Every trajectory sample is solved at 60 FPS with a warm start. Quintic time
    # law has zero endpoint velocity/acceleration; pauses are explicit states.
    h0=float(p0[2]);levels=[h0,h0-.05,h0-.10,h0-.05,h0]
    target=[]
    for a,b in zip(levels[:-1],levels[1:]):
        target.extend([a]*30)
        u=np.arange(1,121)/120.
        target.extend(a+(b-a)*(10*u**3-15*u**4+6*u**5))
    target.extend([h0]*31)
    poses=[];joints=[]
    for h in target:
        p,j=solve(h);poses.append(p);joints.append(j)
    poses=np.asarray(poses);joints=np.asarray(joints)
    meta=dict(source=template['source'],source_sha256=template['source_sha256'],source_frames=[template['source_frame'],template['source_frame']+1],
              group='height',category='height_cycle',ik=dict(method='bounded least_squares per frame, warm start',
                foot_position_tolerance_m=.001,pelvis_xy_bound_m=.04,knee_min_rad=.02,
                requested_levels_m=levels,transition_s=2.,pause_s=.5,support_margin_m=.005),
              resampling='Direct 60 FPS per-frame constrained IK',ground_z_m=0.)
    result=[export(OUT/'r1_height_cycle.pt',poses,np.tile(q0,(len(poses),1)),joints,template,dict(meta))]
    for label,height in [('mid',h0-.05),('low',h0-.10)]:
        idx=int(np.argmin(abs(poses[:,2]-height)))
        result.append(export(OUT/('r1_hold_'+label+'.pt'),np.tile(poses[idx],(121,1)),np.tile(q0,(121,1)),
                      np.tile(joints[idx],(121,1)),template,dict(meta,category='hold_'+label)))
    write_json(REPORT/'height_ik.json',dict(requested_levels_m=levels,frames=logs))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['template','local','omni','omni_augmented','heights'])
    parser.add_argument('--rollout',type=Path,default=REPORT/'template_rollout_with_mass.states.npz')
    parser.add_argument('--cache',type=Path,default=ROOT.parent/'PhysHSI-data-cache/omni')
    parser.add_argument('--only')
    args=parser.parse_args()
    if args.stage=='template':
        make_template(args.rollout)
    else:
        template=json.loads((REPORT/'grasp_template.json').read_text())
        {'local':lambda:local(template,args.only),'omni':lambda:omni(template,args.cache),
         'omni_augmented':lambda:omni_augmented(template,args.cache),'heights':lambda:heights(template)}[args.stage]()
