"""Bounded, explicitly recorded leg-limit repair; retain the failed raw candidate."""
import argparse
import json
from scipy.optimize import least_squares
from common import *


def repair(path):
    template=json.loads((REPORT/'grasp_template.json').read_text())
    meta=json.loads(path.with_suffix('.json').read_text());d=load(path)
    robot=Robot(template['box_size_m'],template['box_mass_kg'])
    original=d['joint_position'].astype(np.float64);corrected=original.copy();errors=[]
    for i,(p,q,j) in enumerate(zip(d['base_position'],d['base_quat'],original)):
        robot.set(p,q,j)
        targets=[robot.pose(s+'_ankle_roll_link') for s in ['left','right']]
        for side in range(2):
            sl=slice(side*6,side*6+6);lo,hi=robot.limits[sl,:2].T
            if np.all((j[sl]>=lo)&(j[sl]<=hi)):continue
            def residual(x):
                current=j.copy();current[sl]=x;robot.set(p,q,current)
                pose=robot.pose(['left','right'][side]+'_ankle_roll_link');target=targets[side]
                return np.r_[(pose[:3,3]-target[:3,3])*100,
                             R.from_matrix(target[:3,:3].T@pose[:3,:3]).as_rotvec()*10,
                             (x-j[sl])*.02]
            solution=least_squares(residual,np.clip(j[sl],lo+1e-7,hi-1e-7),bounds=(lo,hi),
                                   max_nfev=100,xtol=1e-11,ftol=1e-11,gtol=1e-11)
            corrected[i,sl]=solution.x
            errors.append(dict(frame=i,side=side,position_error_m=float(np.linalg.norm(residual(solution.x)[:3])/100),
                               rotation_error_rad=float(np.linalg.norm(residual(solution.x)[3:6])/10)))
    change=float(abs(corrected-original).max())
    if change>.025 or max((row['position_error_m'] for row in errors),default=0)>.002:
        raise ValueError('Repair exceeds limited-correction budget')
    output=path.with_name(path.stem+'_repaired.pt')
    meta={k:v for k,v in meta.items() if k not in ('audit','sha256','file','kinematics','physics','physics_reason')}
    meta['repair']=dict(raw_candidate=path.name,raw_sha256=sha(path),method='Bounded foot-pose IK only for out-of-range donor leg joints',
                        max_joint_change_rad=change,per_frame_errors=errors,
                        root_unchanged=True,upper_body_unchanged=True,max_allowed_change_rad=.025,max_allowed_foot_error_m=.002)
    export(output,d['base_position'],d['base_quat'],corrected,template,meta)
    print('repaired',output.name,'max change',change,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('file',type=Path);args=p.parse_args();repair(args.file)
