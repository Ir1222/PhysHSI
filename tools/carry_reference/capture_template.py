"""Record full states from the existing frozen-policy standing evaluator.

No policy updates, root writes, object writes or simulator parameter changes.
Uses the evaluator's CLI; --csv also determines the .states.npz destination.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'legged_gym/legged_gym/scripts'))
import play_vel_track_pose_amp as play
import numpy as np

original = play.task_registry.make_env
records = []


def make_env(*args, **kwargs):
    env, cfg = original(*args, **kwargs)
    step = env.step

    def record(actions):
        result = step(actions)
        diagnostics = result[4]['handoff']
        values = dict(root=env.root_states, joints=env.dof_pos,
                      joint_velocity=env.dof_vel, box=env.box_states,
                      box_size=env._box_size, body=env.rigid_body_states,
                      contact=env.contact_forces, torque=env.torques,
                      box_mass=env.box_masses,
                      phase=diagnostics['executed_phase'],
                      reset=diagnostics['robot_reset'])
        records.append({k: v.detach().cpu().numpy().copy() for k, v in values.items()})
        return result
    env.step = record
    return env, cfg


if __name__ == '__main__':
    args = play.get_args()
    if not args.csv:
        raise ValueError('--csv is required for provenance')
    play.task_registry.make_env = make_env
    play.play(args)
    np.savez_compressed(Path(args.csv).with_suffix('.states.npz'),
                        **{k: np.stack([r[k] for r in records]) for k in records[0]})
