"""Opt-in real GPU assertions; accepts the train_vel_track_pose_amp.py CLI.

Example: python tests/smoke_temporal_pose_amp.py --temporal_pose_amp --headless
  --teacher_checkpoint ... --num_envs 4096 --steps_per_env 100 --max_iterations 2
  --log_dir experiments/temporal_pose_amp_v2/audit4096
Use --stress_full_student to additionally test a full 4096x100 Student PPO batch.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import patch

import isaacgym  # noqa: F401 -- must precede torch
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'legged_gym/legged_gym/scripts'))
from train_vel_track_pose_amp import get_args, train
from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import VelTrackPoseAMPOnPolicyRunner
from rsl_rl.algorithms.mixed_handoff_ppo import MixedHandoffPPO


def main():
    stress = '--stress_full_student' in sys.argv
    if stress:
        sys.argv.remove('--stress_full_student')
    args = get_args()
    v4 = args.temporal_pose_amp_v4_command_aware
    if not (v4 or args.temporal_pose_amp or args.temporal_pose_amp_v3_decoupled_grasp) or not args.log_dir:
        raise ValueError('Smoke assertions require --temporal_pose_amp and --log_dir')
    report = dict(control_steps=0, valid_windows=0, valid_terminal_windows=0,
                  warmup_student_steps=0, rollout_continuations=0, gpu_peak_mib=0,
                  amp_loss_batches=0, full_student_stress=stress)
    stop = threading.Event()

    def memory_monitor():
        while not stop.is_set():
            output = subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used',
                '--format=csv,noheader,nounits', '-i', args.rl_device.split(':')[-1]], text=True)
            report['gpu_peak_mib'] = max(report['gpu_peak_mib'], int(output.strip()))
            stop.wait(.1)

    original_collect = VelTrackPoseAMPOnPolicyRunner.collect_step
    original_update = MixedHandoffPPO.update

    def collect(runner):
        if not hasattr(runner, '_audit_history'):
            runner._audit_history = torch.zeros(runner.env.num_envs, 10, 54, device=runner.device)
            runner._audit_frames = torch.zeros(runner.env.num_envs, dtype=torch.long, device=runner.device)
            report['expert_identity'] = runner.alg.motion_buffer.identity
            report['training_contract'] = runner.training_contract
            report['student_init'] = runner.student_init
            assert runner.alg.actor_critic.actor[0].in_features == (741 if v4 else 739)
            assert runner.alg.actor_critic.critic[0].in_features == (129 if v4 else 127)
            assert runner.env.amp_obs_buf.shape == (runner.env.num_envs, 600)
            if v4 and args.amp_expert_config:
                import yaml
                config_path = Path(args.amp_expert_config).resolve()
                config = yaml.safe_load(config_path.read_text())
                selected = [e for entries in config["motions"].values() for e in entries]
                identity = report["expert_identity"]
                assert identity["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
                assert [e["sha256"] for e in identity["sources"]] == [e["sha256"] for e in selected]
                assert len(runner.alg.motion_buffer.files) == len(selected)
            else:
                assert len(runner.alg.motion_buffer.files) == (18 if v4 else 17)
            assert runner.alg.amp_normalizer is None
            assert runner.alg.amp.trunk[0].in_features == (549 if v4 else 540)
            if v4 and not args.resume:
                from rsl_rl.runners.vel_track_pose_amp_on_policy_runner import load_student_actor
                runner._audit_v3_actor, _ = load_student_actor(args.student_init_checkpoint, runner.device)
                report["actor_migration"] = {k:dict(count=0,max_abs_error=0.,sum_abs_error=0.)
                                            for k in ("active","inactive")}
            if v4:
                runner._audit_last = runner._audit_frames.clone().fill_(-1)
            if not args.resume and not v4:
                assert not runner.alg.optimizer.state
                assert runner.collection_iteration == 0
                assert torch.count_nonzero(runner.alg.actor_critic.actor[0].weight[:, -1]) == 0
                for key, source in runner.teacher.state_dict().items():
                    target = runner.alg.actor_critic.actor.state_dict()[key]
                    torch.testing.assert_close(target[:, :-1] if key == '0.weight' else target, source, rtol=0, atol=0)
            loss = runner.alg.amp.compute_loss

            def checked_loss(policy, expert):
                assert policy.shape == expert.shape
                if v4:
                    assert 0 < len(policy) <= 256 and policy.shape[1] == 549
                    torch.testing.assert_close(policy[:,540:],expert[:,540:],rtol=0,atol=0)
                else:
                    assert policy.shape == (256,540)
                assert torch.isfinite(policy).all() and torch.isfinite(expert).all()
                report['amp_loss_batches'] += 1
                return loss(policy, expert)
            runner.alg.amp.compute_loss = checked_loss
        i = runner.storage.step
        samples = original_collect(runner)
        data = runner.storage.data
        owned, done, valid = (data[k][i] for k in ('student_valid', 'dones', 'amp_valid'))
        if args.temporal_pose_amp_v3_decoupled_grasp:
            env = runner.env
            diag = env.extras["handoff"]
            executed = torch.cat((diag["executed_command"], diag["executed_height"][:, None]), -1)
            for key in ("observations", "critic_observations"):
                torch.testing.assert_close(data[key][i, owned, -4:], executed[owned])
            ended = owned & done
            torch.testing.assert_close(data["next_critic_observations"][i, ended, -4:], executed[ended])
            assert not env.height_command.applied[done].any()
            assert not env.handoff.student_applied_command[done].any()
            from legged_gym.decoupled_command import HOLD, HEIGHT, RESTORE
            height_mode = torch.zeros_like(owned)
            for mode in (HOLD, HEIGHT, RESTORE):
                height_mode |= diag["command_mode"] == mode
            if env.cfg.stationary_height_only:
                active = owned & height_mode & executed[:, :3].eq(0).all(-1)
                torch.testing.assert_close(diag["height_command_active"], active)
                assert not executed[owned & ~active, 3].any()
                assert (executed[active, 3] > 0).all()
                report["velocity_only_steps"] = report.get("velocity_only_steps", 0) + int((owned & ~active).sum())
            expected_height = torch.where(owned & height_mode & executed[:, :3].eq(0).all(-1),
                torch.exp(-(diag["pelvis_ground_height"] - executed[:, 3]).square()
                          / env.cfg.student_rewards.carry_height_sigma), 0.)
            if "student_reward_raw/carry_height_tracking" in diag:
                torch.testing.assert_close(diag["student_reward_raw/carry_height_tracking"], expected_height)
        history, frames = runner._audit_history, runner._audit_frames
        motion = data['amp_observations'][i, :, :540]
        if v4:
            diag = runner.env.extras["handoff"]
            pool = diag["amp_pool"]
            supported = owned & (pool >= 0)
            frames[(pool != runner._audit_last) | ~supported | diag["first_student_step"]] = 0
            runner._audit_last.copy_(pool)
            height = diag["executed_height"]
            if not args.resume and runner.collection_iteration == 0:
                with torch.no_grad():
                    obs=data["observations"][i,owned]
                    old=runner._audit_v3_actor(torch.cat((obs[:,:738],height[owned,None]),dim=1))
                    new=runner.alg.actor_critic.actor(obs)
                    torch.testing.assert_close(new,old,rtol=0.,atol=2e-5)
                    for name,status in (("active",True),("inactive",False)):
                        error=(new-old)[(height[owned]!=0)==status].abs()
                        if error.numel():
                            record=report["actor_migration"][name]
                            record["count"]+=len(error)
                            record["sum_abs_error"]+=error.sum().item()
                            record["max_abs_error"]=max(record["max_abs_error"],error.max().item())
            center = sum(runner.env.cfg.height_command.range_m)/2
            for key in ("observations","critic_observations"):
                x=data[key][i,owned]
                torch.testing.assert_close(x[:,-6:-3],diag["executed_command"][owned])
                torch.testing.assert_close(x[:,-3]*center + .05*x[:,-2],height[owned])
            ended=owned & done
            terminal=data["next_critic_observations"][i,ended]
            torch.testing.assert_close(terminal[:,-6:-3],diag["executed_command"][ended])
            torch.testing.assert_close(terminal[:,-1],torch.where(height[ended]!=0,
                (height[ended]-diag["pelvis_ground_height"][ended])/.05,0.))
            assert torch.isfinite(diag["estimated_pelvis_height"]).all()
            assert not runner.env.height_command.applied[done].any()
        else:
            supported = owned
        frames[~owned] = 0
        history[~owned] = 0
        frames += supported
        history.copy_(torch.cat((history[:, 1:], motion[:, -54:].unsqueeze(1)), 1))
        torch.testing.assert_close(valid, owned & (frames >= 10))
        torch.testing.assert_close(motion[valid], history.flatten(1)[valid], rtol=0, atol=0)
        bonus = samples['combined_reward'] - samples['task_reward']
        assert (bonus[~valid[owned]] == 0).all()
        assert torch.isfinite(data['rewards'][i]).all()
        report['control_steps'] += runner.env.num_envs
        report['valid_windows'] += int(valid.sum())
        report['valid_terminal_windows'] += int((valid & done).sum())
        report['warmup_student_steps'] += int((owned & ~valid).sum())
        if i == 0:
            report['rollout_continuations'] += int((owned & (frames > 1)).sum())
        frames[done] = 0
        history[done] = 0
        return samples

    def update(algorithm, storage):
        if stress:
            # Capacity stress only: a separate smoke run, never a training default.
            # Repeat real valid Student transitions to fill every slot. Teacher
            # placeholders are not valid PPO data and must never be relabelled.
            # Keep PPO hyperparameters, network, optimizer and AMP batch size.
            with torch.no_grad():
                selected = storage.data['amp_valid'][:storage.step]
                pool = {k: v[:storage.step][selected].clone() for k, v in storage.data.items()}
                count = len(pool['observations'])
                assert count > 0
                for i in range(storage.step):
                    ids = torch.arange(len(selected[i]), device=selected.device) % count
                    for key, value in storage.data.items():
                        value[i].copy_(pool[key][ids])
                del pool
                storage.compute_returns(algorithm.gamma, algorithm.lam)
        return original_update(algorithm, storage)

    monitor = threading.Thread(target=memory_monitor, daemon=True)
    monitor.start()
    try:
        with patch.object(VelTrackPoseAMPOnPolicyRunner, 'collect_step', collect), \
             patch.object(MixedHandoffPPO, 'update', update):
            train(args)
        assert report['valid_windows'] > 0 and report['amp_loss_batches'] > 0
        assert report['valid_terminal_windows'] > 0
        assert report['rollout_continuations'] > 0
        if "velocity_only_steps" in report:
            assert report["velocity_only_steps"] > 0
        report['passed'] = True
    finally:
        stop.set()
        monitor.join(timeout=2)
        Path(args.log_dir).mkdir(parents=True, exist_ok=True)
        Path(args.log_dir, 'temporal_audit.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
