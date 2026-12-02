"""Exercise native task_registry -> Pose AMP runner -> expert sampling, zero updates."""
import argparse
import json
import sys
from pathlib import Path
import isaacgym  # before torch
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'legged_gym'))
from legged_gym.envs import *
from legged_gym.utils import task_registry, get_args


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    custom=parser.parse_args()
    sys.argv=[sys.argv[0],'--task','carrybox_vel_track_pose_amp','--headless','--num_envs','1',
              '--rl_device','cuda:0']
    args=get_args()
    args.amp_expert_config=str(custom.config.resolve())
    env,_=task_registry.make_env(args.task,args=args)
    try:
        runner,_=task_registry.make_alg_runner(env,args.task,args=args,log_root=None)
        expert=runner.alg.motion_buffer
        stand=torch.arange(4096,device=expert.device)%2==0
        obs=expert.get_expert_obs(4096,stand)
        assert tuple(obs.shape)==(4096,55) and torch.isfinite(obs).all()
        assert runner.collection_iteration==0 and runner.student_steps==0 and runner.teacher_steps==0
        runner.assert_teacher_frozen()
        result=dict(config=str(custom.config.resolve()),loader=type(expert).__name__,
                    runner=type(runner).__name__,sample_shape=list(obs.shape),finite=True,
                    optimizer_updates=0,collection_steps=0,teacher_unchanged=True,identity=expert.identity)
        custom.output.parent.mkdir(parents=True,exist_ok=True)
        custom.output.write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='identity'}))
    finally:env.gym.destroy_sim(env.sim)
