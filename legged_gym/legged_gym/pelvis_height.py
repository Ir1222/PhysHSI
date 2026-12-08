"""Flat-ground G1 estimator from leg encoders and pelvis-frame IMU gravity."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


class SoleHeightEstimator:
    """Propagate world-down through both leg chains and project each sole hull."""

    def __init__(self, urdf, joint_names, device):
        urdf = Path(urdf)
        asset = ET.parse(urdf)
        offsets, rotations, axes, ids, hulls = [], [], [], [], []
        for side in ("left", "right"):
            leg = [
                f"{side}_{joint}_joint"
                for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
            ]
            joints = [asset.find(f"joint[@name='{name}']") for name in leg]
            parent = "pelvis"
            for joint in joints:
                if joint.find("parent").get("link") != parent:
                    raise ValueError("Noncontiguous G1 leg chain")
                parent = joint.find("child").get("link")

            def vectors(field, attr):
                return np.array([np.fromstring(j.find(field).get(attr), sep=" ") for j in joints])

            offsets.append(vectors("origin", "xyz"))
            rotations.append(Rotation.from_euler("xyz", vectors("origin", "rpy")).as_matrix())
            axes.append(vectors("axis", "xyz"))
            ids.append([joint_names.index(n) for n in leg])
            collision = asset.find(f"link[@name='{parent}']/collision")
            mesh = collision.find("geometry/mesh")
            # G1 binary STL. Project the actual collision vertices, including
            # the toe and heel when the ankle pitches away from flat.
            raw = (urdf.parent / mesh.get("filename")).read_bytes()
            count = int.from_bytes(raw[80:84], "little")
            if len(raw) != 84 + count * 50:
                raise ValueError("Expected a binary G1 sole STL")
            triangles = np.frombuffer(
                raw, offset=84, dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
            )
            pts = np.unique(triangles["vertices"].reshape(-1, 3), axis=0)
            pts *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = collision.find("origin")
            pts = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")).apply(pts)
            pts += np.fromstring(origin.get("xyz"), sep=" ")
            hulls.append(pts[ConvexHull(pts).vertices])

        def tensor(values):
            return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=device)

        self.ids = torch.tensor(ids, device=device)
        self.offset, self.rotation, self.axis = map(tensor, (offsets, rotations, axes))
        self.soles = [tensor(points).T.contiguous() for points in hulls]

    def __call__(self, joint_position, projected_gravity):
        down = projected_gravity[:, None, :].expand(-1, 2, -1)
        angles = joint_position[:, self.ids]
        distance = torch.zeros_like(angles[:, :, 0])
        for k in range(6):
            distance = distance + (down * self.offset[:, k]).sum(-1)
            down = torch.einsum("nsi,sij->nsj", down, self.rotation[:, k])
            axis = self.axis[:, k].expand_as(down)
            angle = angles[:, :, k, None]
            c, s = angle.cos(), angle.sin()
            down = (
                c * down
                - s * torch.cross(axis, down, dim=-1)
                + (1 - c) * axis * (axis * down).sum(-1, keepdim=True)
            )
        sole_offset = torch.stack([(down[:, i] @ sole).amax(-1) for i, sole in enumerate(self.soles)], dim=1)
        return (distance + sole_offset).amax(1)
