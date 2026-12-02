"""Short native-PhysX free-base/free-box joint-PD probe, with no RL updates.

This controller must qualify on a baseline before candidate results can be
interpreted as reference validation. A failure is a controller+reference result,
not proof that no tracking controller can execute that reference.
Only initialization writes actor/dof states; the action loop writes torques.
"""
import argparse
import json
import sys
from pathlib import Path
import isaacgym  # Must precede torch.
from isaacgym import gymapi, gymtorch, gymutil
import torch
import numpy as np
from scipy.spatial.transform import Rotation as R

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'legged_gym'))
from legged_gym.envs import *
from legged_gym.utils import task_registry
from legged_gym.envs.g1.carrybox_vel_track_pose_amp_config import VelTrackPoseAMPCfg
from legged_gym.utils.helpers import class_to_dict


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clip',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=3.)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--box-size',type=float,nargs=3,default=[.3,.3,.25])
    parser.add_argument('--box-mass',type=float,default=1.125)
    args=parser.parse_args()
    if args.seconds<=0 or args.seconds>15:parser.error('Bounded probe requires 0 < seconds <= 15')
    original=sys.argv;sys.argv=[sys.argv[0]]
    simargs=gymutil.parse_arguments();sys.argv=original
    simargs.sim_device='cuda:0';simargs.rl_device='cuda:0';simargs.num_envs=1
    simargs.headless=True
    simargs.seed=1;simargs.play_dataset=False
    cfg=VelTrackPoseAMPCfg();cfg.env.num_envs=1;cfg.env.test=True
    for name in dir(cfg.domain_rand):
        if name.startswith('randomize_') or name in ('disturbance','delay','push_robots','use_random'):
            setattr(cfg.domain_rand,name,False)
    cfg.asset.box.random_size=False;cfg.asset.box.random_density=False
    cfg.asset.box.random_props=False;cfg.asset.box.base_size=args.box_size
    cfg.asset.box.density_default=args.box_mass/np.prod(args.box_size)
    cfg.noise.add_noise=False
    env,_=task_registry.make_env('carrybox_vel_track_pose_amp',args=simargs,env_cfg=cfg)
    clip=torch.load(args.clip,map_location='cpu',weights_only=True)
    frames=len(clip['base_position']);dt=float(env.sim_params.dt)
    rows=[]
    try:
        # Initialize platform actors far away; the box receives no support.
        env.platform_states[:,:3]=torch.tensor([20.,20.,-2.],device=env.device)
        env.tar_platform_states[:,:3]=torch.tensor([25.,25.,-2.],device=env.device)
        env.root_states[:]=0;env.box_states[:]=0
        env.root_states[0,:3]=clip['base_position'][0].to(env.device)
        env.root_states[0,3:7]=clip['base_quat'][0].to(env.device)
        env.box_states[0,:3]=(clip['base_position'][0]+clip['box_pos_local'][0]).to(env.device)
        env.box_states[0,3:7]=clip['box_quat'][0].to(env.device)
        env.dof_pos[0]=clip['joint_position'][0].to(env.device);env.dof_vel[:]=0
        env.gym.set_actor_root_state_tensor(env.sim,gymtorch.unwrap_tensor(env.all_states))
        env.gym.set_dof_state_tensor(env.sim,gymtorch.unwrap_tensor(env.dof_state))
        hand_ids=[env.gym.find_actor_rigid_body_index(env.envs[0],env.actor_handles[0],s+'_rubber_hand',gymapi.DOMAIN_ENV) for s in ['left','right']]
        initial_relative=None
        for step in range(round(args.seconds/dt)):
            t=step*dt;f=min(t*60,frames-1);a=int(f);b=min(a+1,frames-1)
            target=((1-(f-a))*clip['joint_position'][a]+(f-a)*clip['joint_position'][b]).to(env.device)
            # Native P-control mapping, gains, torque clipping and motor model.
            actions=(target-env.default_dof_pos)/cfg.control.action_scale
            torques=env._compute_torques(actions)
            env.gym.set_dof_actuation_force_tensor(env.sim,gymtorch.unwrap_tensor(torques))
            env.gym.simulate(env.sim);env.gym.fetch_results(env.sim,True);env._refresh_sim_tensors()
            base=env.root_states[0].cpu().numpy().copy();box=env.box_states[0].cpu().numpy().copy()
            hands=env.rigid_body_states[0,hand_ids,:7].cpu().numpy().copy()
            rotation=R.from_quat(box[3:7]);relative=rotation.inv().apply(hands[:,:3]-box[:3])
            if initial_relative is None:initial_relative=relative.copy()
            forces=env.contact_forces[0,hand_ids].norm(dim=-1).cpu().numpy()
            distances=np.linalg.norm(np.maximum(abs(relative)-np.asarray(args.box_size)/2,0),axis=1)
            contact=(forces>1)&(distances<.08)
            bottom=box[2]-np.abs(rotation.as_matrix()[2])@(np.asarray(args.box_size)/2)
            ref_box=(clip['base_position'][a]+clip['box_pos_local'][a]).numpy()
            ratio=(abs(torques)/env.torque_limits).cpu().numpy()
            rows.append(dict(time_s=float((step+1)*dt),base_z=float(base[2]),
                base_tilt_rad=float(np.arccos(np.clip(R.from_quat(base[3:7]).as_matrix()[2,2],-1,1))),
                hand_contact_approximate=contact.tolist(),hand_force_n=forces.tolist(),
                hand_box_relative_displacement_m=np.linalg.norm(relative-initial_relative,axis=1).tolist(),
                box_reference_error_m=float(np.linalg.norm(box[:3]-ref_box)),
                box_bottom_m=float(bottom),torque_limit_ratio_max=float(ratio.max())))
        success=(all(row['base_z']>.5 and row['base_tilt_rad']<.6 and row['box_bottom_m']>.1 for row in rows)
                 and np.mean([all(row['hand_contact_approximate']) for row in rows[int(.2/dt):]])>.9
                 and max(max(row['hand_box_relative_displacement_m']) for row in rows)<.05)
        result=dict(status='passed' if success else 'failed',controller='Native PhysHSI joint-target PD; no learned policy or feedforward',
            purpose='Baseline controller qualification / diagnostic probe',
            interpretation='Failure does not establish reference infeasibility. No reference metadata is promoted by this probe.',
            clip=str(args.clip.resolve()),box_size_m=args.box_size,box_mass_kg=args.box_mass,
            dt=dt,control=class_to_dict(cfg.control),sim=class_to_dict(cfg.sim),
            free_base=True,free_box=True,root_state_writes_after_initialization=0,external_support=False,
            contact_note='Net rubber-hand force plus box proximity, not contact-pair force isolation',
            metrics=dict(min_box_bottom_m=min(r['box_bottom_m'] for r in rows),
                         min_base_z_m=min(r['base_z'] for r in rows),
                         max_box_error_m=max(r['box_reference_error_m'] for r in rows),
                         bilateral_contact_fraction=float(np.mean([all(r['hand_contact_approximate']) for r in rows])),
                         max_hand_slip_m=max(max(r['hand_box_relative_displacement_m']) for r in rows),
                         max_torque_limit_ratio=max(r['torque_limit_ratio_max'] for r in rows)),rows=rows)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k in ('status','metrics','interpretation')}))
    finally:env.gym.destroy_sim(env.sim)


if __name__=='__main__':main()
