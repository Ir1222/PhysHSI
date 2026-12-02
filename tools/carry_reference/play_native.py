"""Isaac Gym reference viewer, invoked by play.py --play_dataset --reference_motion.

FK pose assignment only after scene initialization: no policy or contact validation.
Uses the training URDF's visual meshes and the recorded grasp-template box size.
The legacy play.py path and all training entrypoints are unchanged.
"""
import json
import math
import time
from pathlib import Path

from isaacgym import gymapi, gymtorch  # Must precede torch (also enforced by play.py).
import torch
import numpy as np
import yaml

from common import ROOT, OUT, REPORT, URDF, NAMES, ENDPOINTS, load, sha, R, write_json
from audit import IndependentFK


def select_clips(names):
    if names == ['round1']:
        config = ROOT / 'legged_gym/resources/config/carrybox_pose_amp_r1_expanded_height.yaml'
        cfg = yaml.safe_load(config.read_text())
        paths = [OUT / Path(entry['file']).name
                 for entries in cfg['motions'].values() for entry in entries
                 if entry.get('source_kind') == 'generated']
    else:
        paths = [Path(name).expanduser() if Path(name).is_file() else OUT / name for name in names]
    template_path = REPORT / 'grasp_template.json'
    template = json.loads(template_path.read_text())
    clips = []
    for path in paths:
        path = path.resolve()
        meta = json.loads(path.with_suffix('.json').read_text())
        if meta.get('sha256') != sha(path):
            raise ValueError('Clip hash mismatch: ' + str(path))
        if meta.get('template_sha256') != sha(template_path):
            raise ValueError('Clip uses a different grasp template: ' + str(path))
        if meta.get('robot_sha256') != sha(URDF) or meta.get('joint_names') != NAMES:
            raise ValueError('Robot asset / joint mapping mismatch: ' + str(path))
        if meta.get('fps') != 60:
            raise ValueError('Expected exported 60 FPS reference: ' + str(path))
        data = load(path)
        n = len(data['base_position'])
        shapes = {'base_position': (n, 3), 'base_quat': (n, 4),
                  'joint_position': (n, 29), 'box_pos_local': (n, 3),
                  'box_quat': (n, 4), 'link_position': (n, 5, 3)}
        for key, shape in shapes.items():
            if data[key].shape != shape or not np.isfinite(data[key]).all():
                raise ValueError('Invalid field ' + key + ': ' + str(path))
        for key in ('base_quat', 'box_quat'):
            if not np.allclose(np.linalg.norm(data[key], axis=1), 1, atol=1e-5):
                raise ValueError('Nonunit quaternion: ' + str(path))
        clips.append((path, meta, data))
    if not clips:
        raise ValueError('No generated references selected')
    return clips, template


def body_states(transforms):
    states = np.zeros(len(transforms), dtype=gymapi.RigidBodyState.dtype)
    for i, matrix in enumerate(transforms):
        for j, axis in enumerate('xyz'):
            states['pose']['p'][axis][i] = matrix[j, 3]
        for axis, value in zip('xyzw', R.from_matrix(matrix[:3, :3]).as_quat()):
            states['pose']['r'][axis][i] = value
    return states


def state_errors(actual, expected):
    pos = max(float(np.max(np.abs(actual['pose']['p'][axis] - expected['pose']['p'][axis])))
              for axis in 'xyz')
    aq = np.column_stack([actual['pose']['r'][axis] for axis in 'xyzw'])
    eq = np.column_stack([expected['pose']['r'][axis] for axis in 'xyzw'])
    quat = float(np.minimum(np.linalg.norm(aq-eq, axis=1), np.linalg.norm(aq+eq, axis=1)).max())
    return pos, quat


def play_reference(args):
    if not math.isfinite(args.reference_speed) or args.reference_speed <= 0 or args.reference_cycles < 0:
        raise ValueError('reference_speed must be positive; reference_cycles must be >= 0')
    if args.headless and args.reference_cycles == 0:
        raise ValueError('Headless verification requires --reference_cycles 1 (or another positive limit)')
    if args.headless and args.reference_screenshot:
        raise ValueError('--reference_screenshot requires the viewer; omit --headless')
    clips, template = select_clips([name.strip() for name in args.reference_motion.split(',')])
    gym = gymapi.acquire_gym()
    params = gymapi.SimParams()
    params.up_axis = gymapi.UP_AXIS_Z
    params.gravity = gymapi.Vec3(0, 0, 0)
    params.use_gpu_pipeline = False  # CPU pose setters, no simulation steps.
    sim = gym.create_sim(args.compute_device_id, -1 if args.headless else args.graphics_device_id,
                         gymapi.SIM_PHYSX, params)
    if sim is None:
        raise RuntimeError('Isaac Gym could not create the reference scene')
    viewer = None
    records = []
    interrupted = False
    screenshot_written = False
    try:
        ground = gymapi.PlaneParams()
        ground.normal = gymapi.Vec3(0, 0, 1)
        gym.add_ground(sim, ground)
        env = gym.create_env(sim, gymapi.Vec3(-10, -10, 0), gymapi.Vec3(10, 10, 10), 1)
        options = gymapi.AssetOptions()
        options.disable_gravity = True
        options.collapse_fixed_joints = False
        options.flip_visual_attachments = False
        options.replace_cylinder_with_capsule = True
        options.default_dof_drive_mode = gymapi.DOF_MODE_NONE
        asset = gym.load_asset(sim, str(URDF.parent), URDF.name, options)
        robot = gym.create_actor(env, asset, gymapi.Transform(), 'reference_robot', 0, 0)
        box_asset = gym.create_box(sim, *template['box_size_m'], options)
        box = gym.create_actor(env, box_asset, gymapi.Transform(), 'reference_box', 0, 0)
        gym.set_rigid_body_color(env, box, 0, gymapi.MESH_VISUAL_AND_COLLISION,
                                 gymapi.Vec3(.8, .46, .16))
        gym.prepare_sim(sim)
        # PhysX articulation indices are initialized by its first step. The
        # initial scene is overwritten before any reference frame is displayed.
        gym.simulate(sim)
        gym.fetch_results(sim, True)
        roots = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        gym.refresh_actor_root_state_tensor(sim)
        names = gym.get_actor_rigid_body_names(env, robot)
        dof_names = gym.get_actor_dof_names(env, robot)
        if set(dof_names) != set(NAMES):
            raise ValueError('Native asset DOF names do not match the reference')
        order = [NAMES.index(name) for name in dof_names]
        fk = IndependentFK()
        if not args.headless:
            viewer = gym.create_viewer(sim, gymapi.CameraProperties())
            if viewer is None:
                raise RuntimeError('Viewer creation failed; use an active display or the exported MP4s')
            for key, action in [(gymapi.KEY_ESCAPE, 'quit'), (gymapi.KEY_SPACE, 'pause'),
                                (gymapi.KEY_N, 'next'), (gymapi.KEY_F, 'follow')]:
                gym.subscribe_viewer_keyboard_event(viewer, key, action)
        print('KINEMATIC REFERENCE REPLAY | physics NOT verified | no policy loaded', flush=True)
        print('SPACE pause/resume | N next clip | F camera follow | ESC exit', flush=True)
        cycle = 0
        paused = False
        follow = True
        while args.reference_cycles == 0 or cycle < args.reference_cycles:
            for path, meta, data in clips:
                print('Playing %s | %.3f s | kinematics=%s | physics=%s' % (
                    path.name, (len(data['base_position'])-1)/60, meta['kinematics'], meta['physics']), flush=True)
                record = dict(file=str(path), sha256=meta['sha256'], frames=0,
                              native_body_position_error_m=0., native_body_quaternion_error=0.,
                              native_box_position_error_m=0., native_box_quaternion_error=0.,
                              stored_endpoint_error_m=0.)
                records.append(record)
                frame = 0
                while frame < len(data['base_position']):
                    start = time.monotonic()
                    if viewer:
                        if gym.query_viewer_has_closed(viewer):
                            interrupted = True
                            break
                        skip = False
                        for event in gym.query_viewer_action_events(viewer):
                            if event.value <= 0:
                                continue
                            if event.action == 'quit': interrupted = True
                            if event.action == 'pause': paused = not paused
                            if event.action == 'next': skip = True; paused = False
                            if event.action == 'follow': follow = not follow
                        if interrupted or skip:
                            break
                    p, q, joints = (data[key][frame] for key in ('base_position', 'base_quat', 'joint_position'))
                    transforms = fk(p, q, joints)
                    robot_states = body_states([transforms[name] for name in names])
                    box_matrix = np.eye(4)
                    box_matrix[:3, 3] = p + data['box_pos_local'][frame]  # World-axis offset, NOT base frame.
                    box_matrix[:3, :3] = R.from_quat(data['box_quat'][frame]).as_matrix()
                    box_states = body_states([box_matrix])
                    dofs = np.zeros(len(dof_names), dtype=gymapi.DofState.dtype)
                    dofs['pos'] = joints[order]
                    roots.zero_()
                    roots[0, :3] = torch.as_tensor(p)
                    roots[0, 3:7] = torch.as_tensor(q)
                    roots[1, :3] = torch.as_tensor(box_matrix[:3, 3])
                    roots[1, 3:7] = torch.as_tensor(data['box_quat'][frame])
                    if not gym.set_actor_root_state_tensor(sim, gymtorch.unwrap_tensor(roots)):
                        raise RuntimeError('Root pose assignment failed')
                    if not gym.set_actor_dof_states(env, robot, dofs, gymapi.STATE_ALL):
                        raise RuntimeError('DOF pose assignment failed')
                    # Read back native scene poses; catches coordinate/mapping/render-state regressions.
                    for actor, expected, prefix in [(robot, robot_states, 'native_body'), (box, box_states, 'native_box')]:
                        actual = gym.get_actor_rigid_body_states(env, actor, gymapi.STATE_POS)
                        pe, qe = state_errors(actual, expected)
                        record[prefix+'_position_error_m'] = max(record[prefix+'_position_error_m'], pe)
                        record[prefix+'_quaternion_error'] = max(
                            record[prefix+'_quaternion_error'], qe)
                        if pe > 2e-5 or qe > 2e-5:
                            raise RuntimeError('Native scene differs from assigned FK pose: %s pos=%g quat=%g' % (prefix, pe, qe))
                    endpoint_error = max(float(np.linalg.norm(transforms[name][:3, 3] - p - data['link_position'][frame, k]))
                                         for k, name in enumerate(ENDPOINTS))
                    record['stored_endpoint_error_m'] = max(record['stored_endpoint_error_m'], endpoint_error)
                    if endpoint_error > 2e-5:
                        raise RuntimeError('Stored FK fields disagree with native replay pose')
                    if viewer:
                        if follow or (frame == 0 and record['frames'] == 0):
                            gym.viewer_camera_look_at(viewer, env, gymapi.Vec3(*(p + [-2., -2., 1.])),
                                                      gymapi.Vec3(*(p + [0, 0, .1])))
                        gym.step_graphics(sim)
                        gym.draw_viewer(viewer, sim, True)
                        if args.reference_screenshot and not screenshot_written and frame == len(data['base_position'])//2:
                            target = Path(args.reference_screenshot).resolve()
                            target.parent.mkdir(parents=True, exist_ok=True)
                            gym.write_viewer_image_to_file(viewer, str(target))
                            screenshot_written = True
                        time.sleep(max(0, 1/(60*args.reference_speed)-(time.monotonic()-start)))
                    if not paused:
                        record['frames'] += 1
                        frame += 1
                if interrupted:
                    break
            if interrupted:
                break
            cycle += 1
        result = dict(mode='kinematic_state_replay', physics='not_run', replay_simulation_steps=0,
                      scene_initialization_steps=1,
                      policies_loaded=0, box_size_m=template['box_size_m'],
                      interrupted=interrupted, completed_cycles=cycle, clips=records,
                      viewer_created=viewer is not None, screenshot_written=screenshot_written)
        if args.reference_report:
            write_json(Path(args.reference_report), result)
        print('Reference replay finished: %d displayed/verified frames; physics not run' % sum(r['frames'] for r in records), flush=True)
    finally:
        if viewer is not None:
            gym.destroy_viewer(viewer)
        gym.destroy_sim(sim)
