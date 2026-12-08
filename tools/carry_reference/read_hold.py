"""Decode a pinned HOLD G1 HDF5 into SI pelvis/joint arrays using datasets' labels and clock.

Run in an environment with numpy, scipy and h5py. The NPZ stage can then be consumed in
the existing PhysHSI Python environment without installing HDF5 there.
"""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

REVISION = "f80b04d384d4ec8922c88deada878c88597a3cf9"
CREDIT = "HOLD, RAI Institute and Boston Dynamics (2026), CC BY 4.0"
MAPPING = Path(__file__).resolve().parents[2] / "legged_gym/resources/config/joint_id.txt"


def pelvis_from_torso(p, q, joint_values, names):
    """Invert the G1 yaw/roll/pitch waist chain on each measured torso pose."""
    urdf = MAPPING.parents[1] / "robots/g1/urdf/g1_29dof.urdf"
    xml = ET.parse(urdf)
    offset = np.zeros_like(p)
    rotation = R.identity(len(q))
    for joint in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"):
        element = xml.find(f"joint[@name='{joint}']")
        origin = element.find("origin")
        offset += rotation.apply(np.fromstring(origin.get("xyz"), sep=" "))
        axis = np.fromstring(element.find("axis").get("xyz"), sep=" ")
        rotation = (
            rotation
            * R.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
            * R.from_rotvec(joint_values[:, names.index(joint), None] * axis)
        )
    pelvis = R.from_quat(q) * rotation.inv()
    return p - pelvis.apply(offset), pelvis.as_quat()


def read_hold(path):
    import h5py

    path = Path(path)
    names = [line.split()[1] for line in MAPPING.read_text().splitlines()]
    if not h5py.is_hdf5(path):
        raise ValueError(f"{path} is not HDF5. Resolve its Git LFS pointer first.")
    with h5py.File(path) as f:
        tr = f["robot_data/trajectory_data"]
        bodies = tr["bodies/labels"].asstr()[()].tolist()
        joints = tr["joints/labels"].asstr()[()].tolist()
        order = f["robot_data/meta_data/quat_order"].asstr()[()].tolist()
        if order not in (["w", "x", "y", "z"], ["quat_w: [w, x, y, z]"]):
            raise ValueError(f"Unrecognized quaternion convention {order}")
        if len(joints) != len(names) or set(joints) != set(names):
            raise ValueError("HOLD joint mapping differs from G1 29DoF")
        if "pelvis" in bodies:
            root = bodies.index("pelvis")
        elif bodies == ["base"] and joints == names:
            # Walk files expose the floating torso alone. This base frame
            # equals torso_link in the multi-body teleop schema; the inverse
            # waist transform independently recovers stance geometry in walks.
            root = 0
        else:
            raise ValueError(f"Unsupported HOLD root/body list {bodies}")
        p = tr["bodies/pos_w"][:, root, :].astype(float)
        q = tr["bodies/quat_w"][:, root, :][:, [1, 2, 3, 0]].astype(float)
        j = tr["joints/pos"][()][:, [joints.index(n) for n in names]].astype(float)
        if not np.isfinite(q).all() or np.max(abs(np.linalg.norm(q, axis=1) - 1)) > 1e-3:
            raise ValueError("Non-unit or nonfinite source orientation")
        frame_check = {}
        if bodies[root] == "base":
            p, q = pelvis_from_torso(p, q, j, names)
            frame_check["method"] = (
                "single base interpreted as torso_link, invert named URDF waist chain"
            )
        elif "base" in bodies and "torso_link" in bodies:
            b = bodies.index("base")
            bp = tr["bodies/pos_w"][:, b, :]
            bq = tr["bodies/quat_w"][:, b, :][:, [1, 2, 3, 0]]
            torso = bodies.index("torso_link")
            check_p, check_q = pelvis_from_torso(bp, bq, j, names)
            frame_check = dict(
                method="direct named pelvis, cross-checked with pose of upstream base and the URDF waist chain",
                base_torso_position_max_m=float(abs(bp - tr["bodies/pos_w"][:, torso, :]).max()),
                recovered_pelvis_position_max_m=float(abs(p - check_p).max()),
                recovered_pelvis_angle_max_rad=float(
                    (R.from_quat(check_q).inv() * R.from_quat(q)).magnitude().max()
                ),
            )
            if (
                frame_check["base_torso_position_max_m"] > 1e-4
                or frame_check["recovered_pelvis_position_max_m"] > 1e-4
                or frame_check["recovered_pelvis_angle_max_rad"] > 1e-3
            ):
                raise ValueError(f"Ambiguous HOLD root convention {frame_check}")
        t = tr["time"][()].astype(float)
        shapes = {}
        f.visititems(
            lambda key, obj: (
                shapes.update({key: list(obj.shape)}) if isinstance(obj, h5py.Dataset) else None
            )
        )
        if (
            not shapes
            or len(t) < 2
            or p.shape != (len(t), 3)
            or q.shape != (len(t), 4)
            or j.shape != (len(t), 29)
        ):
            raise ValueError("Invalid HOLD trajectory shape")
        if (
            not all(np.isfinite(a).all() for a in (p, q, j, t))
            or np.max(abs(np.linalg.norm(q, axis=1) - 1)) > 1e-3
        ):
            raise ValueError("Invalid HOLD values or quaternion")
        dt = np.diff(t)
        if np.min(dt) <= 0:
            raise ValueError("Non-monotonic HOLD clock")
        fps = (len(t) - 1) / (t[-1] - t[0])
        # The inherited linear/SLERP exporter uses a uniform sampling clock.
        # Test cumulative drift as well as per-step jitter (float32 teleop).
        if np.max(abs(t - t[0] - np.arange(len(t)) / fps)) > 0.0001:
            raise ValueError("Nonuniform HOLD timestamps require time-based resampling")
        metadata = dict(
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            dataset_revision=REVISION,
            credit=CREDIT,
            source_fps=float(fps),
            min_dt_s=float(dt.min()),
            max_dt_s=float(dt.max()),
            root_label=bodies[root],
            body_labels=bodies,
            joint_labels=joints,
            quat_order=order,
            dataset_shapes=shapes,
            root_attrs=list(f.attrs),
            frame_check=frame_check,
            source_time_unit="seconds",
            position_unit="metres",
            joint_unit="radians",
            source_quat="wxyz",
        )
        return p, q, j, t, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    p, q, j, t, meta = read_hold(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, pos=p, quat=q, joints=j, time=t, metadata=json.dumps(meta))
