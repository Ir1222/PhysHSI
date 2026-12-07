"""Template-calibrated contact proxies for the opposed faces of the free box."""
import hashlib
import json
from pathlib import Path

import torch


TEMPLATE_SHA256 = "b313bb24812b184eee8a83b91d338e9c22e5792f560e217e19965f6b0908e97f"


def rotate(q, point):
    """Rotate a vector by a unit xyzw quaternion, with batch broadcasting."""
    axis = q[..., :3]
    cross = 2 * torch.cross(axis, point.expand_as(axis), dim=-1)
    return point + q[..., 3:] * cross + torch.cross(axis, cross, dim=-1)


class SoftGraspRegion:
    def __init__(self, device):
        path = Path(__file__).resolve().parents[2] / "evaluation/carry_reference_round1/grasp_template.json"
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != TEMPLATE_SHA256:
            raise ValueError("Grasp template differs from calibrated rollout geometry")
        data = json.loads(source)
        palms = torch.tensor(data["T_box_palms"], device=device)
        half = torch.tensor(data["box_size_m"], device=device) / 2
        patches = data["contact_geometry"]
        if [(p["side"], p["box_face_axis"], p["box_face_sign"]) for p in patches] != [
                ("left", 1, -1.), ("right", 1, 1.)]:
            raise ValueError("Expected template contact patches on opposed Y faces")
        center = torch.stack([torch.tensor(p["contact_patch_points_box_m"], device=device).mean(0)
                              for p in patches])
        self.proxy = (palms[:, :3, :3].transpose(1, 2) @ (center - palms[:, :3, 3]).unsqueeze(-1)).squeeze(-1)
        self.center = center / half
        self.center[:, 1] = half.new_tensor([-1., 1.])
        self.template_axes = half.new_tensor(data["T_pelvis_box"])[:3, :3]
        self.unit_y = half.new_tensor([0., 1., 0.])

    def handoff_half_turn(self, pelvis_quat, box_quat):
        """Match the box's Y face to the template using the pelvis at handoff."""
        box_y = rotate(box_quat, self.unit_y)
        inverse = torch.cat((-pelvis_quat[:, :3], pelvis_quat[:, 3:]), dim=-1)
        x, y, z = (rotate(inverse, box_y) @ self.template_axes).unbind(-1)
        # At an edge-on handoff, use the dominant remaining template axis.
        # Both choices reverse under the box-local half turn.
        fallback = torch.where(x.abs() >= z.abs(), x, z)
        return torch.where(y.abs() > 1e-5, y, fallback) < 0

    def measure(self, palms, box, size, half_turn=None):
        world = palms[..., :3] + rotate(palms[..., 3:7], self.proxy)
        q = box[:, None, 3:7].expand(-1, 2, -1)
        inverse = torch.cat((-q[..., :3], q[..., 3:]), dim=-1)
        local = rotate(inverse, world - box[:, None, :3])
        if half_turn is not None:
            # Express the proxy in the latched template frame. A local Z half
            # turn reverses both tangential X and face-normal Y, preserving Z.
            local[..., :2] = torch.where(half_turn[:, None, None], -local[..., :2], local[..., :2])
        half = size[:, None] * .5
        center = self.center * half
        # A 30%-half-extent tangential band accommodates sliding. Clip at edges
        # so a proxy beyond the physical face incurs an error immediately.
        width = .30 * half
        width[..., 1] = .012
        outside = torch.maximum((local - center).abs() - width, local.abs() - half)
        outside[..., 1] = (local[..., 1] - center[..., 1]).abs() - .012
        error = outside.clamp_min(0).norm(dim=-1)
        signed = local[..., 1] * self.center[:, 1]
        # Continuous fade to zero at the center plane. Both hands must qualify.
        side = (signed / (.25 * half[..., 1])).clamp(0, 1)
        reward = torch.exp(-(error / .035).square().sum(-1)) * side.prod(-1)
        return reward, error, signed <= 0
