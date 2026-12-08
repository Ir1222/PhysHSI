"""Geometry and storage contracts shared by reference generation and audit.

SI units, xyzw quaternions, world-axis root-relative stored endpoints/box.
MuJoCo is used for FK and convex collision queries, never as implicit proof
of PhysX dynamics. Every collision mesh comes from the training URDF.
"""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
from scipy.spatial import ConvexHull
import torch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'legged_gym/resources/dataset/dataset_carrybox'
OUT = DATA / 'carry_reference_round1'
REPORT = ROOT / 'evaluation/carry_reference_round1'
URDF = ROOT / 'legged_gym/resources/robots/g1/urdf/g1_29dof.urdf'
MAPPING = ROOT / 'legged_gym/resources/config/joint_id.txt'
NAMES = [line.split()[1] for line in MAPPING.read_text().splitlines()]
ENDPOINTS = ['left_palm_link', 'right_palm_link', 'left_ankle_pitch_link',
             'right_ankle_pitch_link', 'mid360_link']
FPS = 60


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def load(path):
    return {k: v.cpu().numpy() if isinstance(v, torch.Tensor) else v
            for k, v in torch.load(path, map_location='cpu', weights_only=True).items()}


def quat_continuous(quat):
    q = np.asarray(quat, dtype=float).copy()
    if not np.isfinite(q).all() or np.any(np.linalg.norm(q, axis=-1) < 1e-8):
        raise ValueError('Invalid quaternion')
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    for i in range(1, len(q)):
        if np.dot(q[i-1], q[i]) < 0:
            q[i] *= -1
    return q


def transform(pos, quat):
    t = np.eye(4)
    t[:3, :3] = R.from_quat(quat).as_matrix()
    t[:3, 3] = pos
    return t


def derivative(x, fps=FPS):
    return np.gradient(x, 1. / fps, axis=0, edge_order=2 if len(x) > 2 else 1)


def angular_velocity(q, fps=FPS):
    r = R.from_quat(quat_continuous(q))
    v = (r[1:] * r[:-1].inv()).as_rotvec() * fps
    return np.concatenate((v[:1], (v[:-1] + v[1:]) / 2, v[-1:]))


def heading_stats(pos, quat, fps=FPS):
    matrix = R.from_quat(quat).as_matrix()
    heading = np.unwrap(np.arctan2(matrix[:, 1, 0], matrix[:, 0, 0]))
    v = derivative(pos, fps)
    c, s = np.cos(heading), np.sin(heading)
    velocity = np.column_stack((c*v[:, 0]+s*v[:, 1], -s*v[:, 0]+c*v[:, 1], derivative(heading, fps)))
    stats = dict(duration_s=(len(pos)-1)/fps, frames=len(pos),
                 heading_turn_deg=float(np.rad2deg(heading[-1]-heading[0])),
                 planar_path_m=float(np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1).sum()),
                 pelvis_ground_height_m=[float(pos[:, 2].min()), float(pos[:, 2].max())])
    for j, key in enumerate(['vx_m_s', 'vy_m_s', 'yaw_rad_s']):
        stats[key] = dict(min=float(velocity[:, j].min()), max=float(velocity[:, j].max()),
                          mean=float(velocity[:, j].mean()), p05=float(np.quantile(velocity[:, j], .05)),
                          p95=float(np.quantile(velocity[:, j], .95)))
    stats['backward_fraction_vx_lt_minus_0p05'] = float(np.mean(velocity[:, 0] < -.05))
    return stats, velocity


def resample(pos, quat, joints, source_fps):
    if source_fps <= 0 or len(pos) < 2:
        raise ValueError('Invalid source fps/length')
    old = np.arange(len(pos)) / source_fps
    new = np.arange(int(np.floor(old[-1]*FPS))+1) / FPS
    interp = lambda x: np.column_stack([np.interp(new, old, col) for col in x.T])
    return interp(pos), quat_continuous(Slerp(old, R.from_quat(quat_continuous(quat)))(new).as_quat()), interp(joints)


def numbers(text):
    return np.fromstring(text, sep=' ')


def fmt(x):
    return ' '.join(str(float(v)) for v in np.asarray(x).flat)


def origin(element):
    a = {} if element is None else element.attrib
    return dict(pos=a.get('xyz', '0 0 0'),
                quat=fmt(R.from_euler('xyz', numbers(a.get('rpy', '0 0 0'))).as_quat()[[3, 0, 1, 2]]))


class Robot:
    def __init__(self, box_size=(.3, .3, .25), box_mass=1.125):
        self.box_size = np.asarray(box_size)
        source = ET.parse(URDF).getroot()
        joints = source.findall('joint')
        links = {x.get('name'): x for x in source.findall('link')}
        self.limits = np.array([[float(next(j for j in joints if j.get('name') == name).find('limit').get(k))
                                 for k in ['lower', 'upper', 'velocity', 'effort']] for name in NAMES])
        mj = ET.Element('mujoco', model='PhysHSI_reference_geometry')
        ET.SubElement(mj, 'compiler', angle='radian', autolimits='true', balanceinertia='true')
        ET.SubElement(mj, 'option', timestep='.005', gravity='0 0 -9.81')
        assets = ET.SubElement(mj, 'asset')
        visual = ET.SubElement(mj, 'visual')
        ET.SubElement(visual, 'global', offwidth='800', offheight='600')
        world = ET.SubElement(mj, 'worldbody')
        ET.SubElement(world, 'geom', name='ground', type='plane', size='20 20 .1', rgba='.8 .85 .9 1')
        ET.SubElement(world, 'light', pos='0 -3 4', dir='0 0 -1')
        self.geom_links = {}

        def add_body(name, parent, joint=None):
            body = ET.SubElement(parent, 'body', name=name, **(origin(joint.find('origin')) if joint is not None else {}))
            if name == 'pelvis':
                ET.SubElement(body, 'freejoint', name='root')
            elif joint.get('type') != 'fixed':
                lim = joint.find('limit')
                ET.SubElement(body, 'joint', name=joint.get('name'), type='hinge',
                              axis=joint.find('axis').get('xyz'), range=lim.get('lower')+' '+lim.get('upper'))
            inertial = links[name].find('inertial')
            if inertial is not None:
                inertia = inertial.find('inertia')
                # URDF inertial rotations in this asset are zero; enforce, don't silently lose them.
                io = origin(inertial.find('origin'))
                if not np.allclose(numbers(io['quat']), [1, 0, 0, 0]):
                    raise ValueError('Nonidentity inertial frame needs rotation')
                ET.SubElement(body, 'inertial', pos=io['pos'], mass=inertial.find('mass').get('value'),
                              fullinertia=' '.join(inertia.get(k) for k in ['ixx','iyy','izz','ixy','ixz','iyz']))
            for i, collision in enumerate(links[name].findall('collision')):
                geometry = collision.find('geometry')[0]
                geom_name = name + '_collision_' + str(i)
                attrs = dict(name=geom_name, **origin(collision.find('origin')),
                             friction='1 .005 .0001', rgba='.3 .42 .5 1')
                if geometry.tag == 'mesh':
                    mesh = geom_name + '_mesh'
                    ET.SubElement(assets, 'mesh', name=mesh,
                                  file=str((URDF.parent / geometry.get('filename')).resolve()),
                                  scale=geometry.get('scale', '1 1 1'))
                    attrs.update(type='mesh', mesh=mesh)
                elif geometry.tag == 'box':
                    attrs.update(type='box', size=fmt(numbers(geometry.get('size')) / 2))
                elif geometry.tag == 'sphere':
                    attrs.update(type='sphere', size=geometry.get('radius'))
                elif geometry.tag == 'cylinder':
                    attrs.update(type='cylinder', size=fmt([float(geometry.get('radius')), float(geometry.get('length'))/2]))
                else:
                    raise ValueError(geometry.tag)
                ET.SubElement(body, 'geom', **attrs)
                self.geom_links[geom_name] = name
            for child in joints:
                if child.find('parent').get('link') == name:
                    add_body(child.find('child').get('link'), body, child)
        add_body('pelvis', world)
        box = ET.SubElement(world, 'body', name='reference_box', pos='1 0 1')
        ET.SubElement(box, 'freejoint', name='box_free')
        ET.SubElement(box, 'geom', name='box', type='box', size=fmt(self.box_size/2), mass=str(box_mass),
                      friction='1 .005 .0001', rgba='.85 .5 .15 1')
        self.xml = ET.tostring(mj, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_string(self.xml)
        self.data = mujoco.MjData(self.model)
        self.qids = np.array([self.model.jnt_qposadr[self.model.joint(n).id] for n in NAMES])
        self.box_qid = self.model.jnt_qposadr[self.model.joint('box_free').id]
        self.geoms = {name: self.model.geom(name).id for name in self.geom_links}
        self.foot_geoms = [[g for name, g in self.geoms.items() if name.startswith(side+'_ankle_roll_link')]
                           for side in ['left', 'right']]
        self.hand_geoms = [self.model.geom(side+'_rubber_hand_collision_0').id for side in ['left','right']]
        self.box_geom = self.model.geom('box').id
        self.mesh_vertices = {}
        self.hull_axes = {}
        for g in self.geoms.values():
            mid = self.model.geom_dataid[g]
            if self.model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                start, count = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
                self.mesh_vertices[g] = self.model.mesh_vert[start:start+count].copy()
                hull = ConvexHull(self.mesh_vertices[g])
                vertices = self.mesh_vertices[g]
                self.mesh_vertices[g] = vertices[hull.vertices]
                edges = np.concatenate([vertices[hull.simplices[:, a]]-vertices[hull.simplices[:, b]]
                                        for a,b in [(0,1),(1,2),(2,0)]])
                edges /= np.linalg.norm(edges, axis=1, keepdims=True)
                self.hull_axes[g] = (np.unique(np.round(hull.equations[:, :3], 6), axis=0),
                                     np.unique(np.round(edges, 6), axis=0))

    def set(self, pos, quat, joints, box=None):
        self.data.qpos[:3] = pos
        self.data.qpos[3:7] = np.asarray(quat)[[3, 0, 1, 2]]
        self.data.qpos[self.qids] = joints
        if box is not None:
            self.data.qpos[self.box_qid:self.box_qid+3] = box[:3, 3]
            self.data.qpos[self.box_qid+3:self.box_qid+7] = R.from_matrix(box[:3, :3]).as_quat()[[3, 0, 1, 2]]
        mujoco.mj_forward(self.model, self.data)

    def pose(self, name):
        body = self.model.body(name).id
        return transform(self.data.xpos[body], self.data.xquat[body][[1,2,3,0]])

    def points(self, g):
        if g not in self.mesh_vertices:
            raise ValueError('Expected actual mesh geometry')
        return self.mesh_vertices[g] @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]

    def distance(self, g):
        # MuJoCo 3.1.6 mj_geomDistance(mesh,box) produced a false -42 mm
        # here when mj_collision and the actual vertices showed -0.24 mm.
        # Use collision contacts; otherwise exact convex SAT separation.
        contacts = [c for c in self.data.contact if {c.geom1,c.geom2} == {g,self.box_geom}]
        if contacts:
            contact = min(contacts, key=lambda c: c.dist)
            return float(contact.dist), np.tile(contact.pos, (2,1))
        matrix = self.data.geom_xmat[g].reshape(3,3)
        box_rot = self.data.geom_xmat[self.box_geom].reshape(3,3)
        box_pos = self.data.geom_xpos[self.box_geom]
        normals, edges = self.hull_axes[g]
        axes = np.concatenate((box_rot.T, normals @ matrix.T,
                               np.cross((edges @ matrix.T)[:,None,:], box_rot.T[None,:,:]).reshape(-1,3)))
        norms = np.linalg.norm(axes,axis=1)
        axes = axes[norms>1e-6] / norms[norms>1e-6,None]
        # Express both intervals relative to the box center for numerical stability.
        projected = (self.points(g)-box_pos) @ axes.T
        radius = np.abs(axes @ box_rot) @ (self.box_size/2)
        gaps = np.maximum(projected.min(axis=0)-radius, -radius-projected.max(axis=0))
        return float(gaps.max()), np.zeros((2,3))


def export(path, pos, quat, joints, template, metadata, box_poses=None):
    """All derived fields are regenerated from final consistent robot/object states."""
    quat = quat_continuous(quat)
    robot = Robot(template['box_size_m'], template['box_mass_kg'])
    relative = np.asarray(template['T_pelvis_box'])
    endpoints, boxes, heights = [], [], []
    if box_poses is not None:
        box_poses = np.asarray(box_poses)
        if box_poses.shape != (len(pos), 4, 4) or not np.isfinite(box_poses).all():
            raise ValueError('Invalid per-frame box poses')
    for frame, (p, q, j) in enumerate(zip(pos, quat, joints)):
        box = transform(p, q) @ relative if box_poses is None else box_poses[frame]
        robot.set(p, q, j, box)
        ends = np.array([robot.pose(name)[:3, 3] - p for name in ENDPOINTS])
        endpoints.append(ends)
        boxes.append(box)
        heights.append(-ends[2:4, 2].min())
    boxes = np.asarray(boxes)
    bq = quat_continuous(R.from_matrix(boxes[:, :3, :3]).as_quat())
    bp = boxes[:, :3, 3]
    fields = dict(base_height=heights, base_position=pos, base_quat=quat,
                  joint_position=joints, joint_velocity=derivative(joints),
                  link_position=endpoints, box_pos_local=bp-pos, box_quat=bq,
                  base_linear_velocity=derivative(pos), base_angular_velocity=angular_velocity(quat),
                  box_height_global=bp[:, 2], box_linear_velocity=derivative(bp),
                  box_angular_velocity=angular_velocity(bq), pelvis_ground_height=np.asarray(pos)[:, 2])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in fields.items()}, path)
    metadata.update(file=path.name, sha256=sha(path), fps=FPS, joint_names=NAMES,
                    robot_asset=str(URDF.relative_to(ROOT)), robot_sha256=sha(URDF),
                    template_sha256=sha(REPORT/'grasp_template.json'), mirrored=False,
                    coordinates='xyzw; world-axis root-relative link_position and box_pos_local',
                    statistics=heading_stats(pos, quat)[0],
                    kinematics='pending', physics='not_run',
                    physics_reason='Native simulator available, but no qualified pose/height reference tracker. '
                    'Native joint-PD baseline failed original HOLD (evaluation/carry_reference_round1/physics_baseline_pd.json). '
                    'Frozen Student is a velocity controller; template rollout success does not validate transplanted references.')
    write_json(path.with_suffix('.json'), metadata)
    return metadata
