"""Legacy conditional poses and opt-in task-agnostic temporal expert sampling."""
import hashlib
import json
import math
from pathlib import Path

import torch
import yaml

from .motionlib_carrybox import MotionLib
from .motionlib_carrywith import validate_carrywith_config
from rsl_rl.modules.masked_pose_amp import (condition_pose_observation, project_pose_amp,
                                          project_temporal_pose_amp)


class CommandAwareMotionLib:
    """Content-addressed FK frames and clip-local windows indexed at source FPS."""
    def __init__(self, motion_file, mapping_file, dof_names, fps, device, control_dt,
                 thresh_robot2object, motion_root=None):
        import numpy as np
        from legged_gym.command_aware import BEHAVIORS, HEIGHTS, POOLS, condition_table
        path, entries, self.files = validate_carrywith_config(motion_file, motion_root)
        settings = yaml.safe_load(path.read_text())["v4"]
        manifest_path = path.parent / settings["manifest"]
        manifest = json.loads(manifest_path.read_text())
        bank = manifest_path.parent / manifest["bank"]
        def digest(p):
            return hashlib.sha256(Path(p).read_bytes()).hexdigest()
        from legged_gym.soft_grasp import TEMPLATE_SHA256
        urdf = Path(mapping_file).resolve().parents[1]/"robots/g1/urdf/g1_29dof.urdf"
        if digest(urdf) != manifest["urdf_sha256"] or TEMPLATE_SHA256 != manifest["template_sha256"]:
            raise ValueError("Reference FK asset or grasp calibration no longer matches the expert bank")
        sources = [entry for group in entries.values() for entry in group]
        if (digest(path) != manifest["config_sha256"] or digest(bank) != manifest["bank_sha256"]
                or digest(mapping_file) != manifest["mapping_sha256"]
                or [e["sha256"] for e in sources] != [e["sha256"] for e in manifest["sources"]]
                or [line.split()[1] for line in Path(mapping_file).read_text().splitlines()] != list(dof_names)
                or list(POOLS) != manifest["pools"] or list(BEHAVIORS) != settings["behaviors"]
                or list(HEIGHTS) != settings["heights"] or settings != manifest["conditions"]
                or fps != 60 or np.float32(control_dt) != np.float32(.02) or thresh_robot2object != .7):
            raise ValueError(f"V4 reference manifest or sampling contract differs (fps={fps}, dt={control_dt}, box threshold={thresh_robot2object})")
        self.settings = settings
        self.table = condition_table(device)
        self.spacing = torch.arange(10, device=device) * (fps * control_dt)
        with np.load(bank, allow_pickle=False) as data:
            frames, index, weights, clips = (data[k] for k in ("frames","index","probability","clips"))
        if frames.shape[1:] != (54,) or not np.isfinite(frames).all():
            raise ValueError("Invalid V4 FK frames")
        for source, mirror, offset, length in clips:
            starts = index[(index[:, 0] == source) & (index[:, 1] == mirror), 2]
            if not np.array_equal(starts, np.arange(offset, offset + length - 11)):
                raise ValueError("V4 window index crosses clip boundaries")
        self.frames = torch.as_tensor(frames, device=device)
        # Draw one uniform GPU variate per policy sample. Disjoint unit CDF
        # intervals preserve the requested pool without a host loop over labels.
        starts, cdfs = [], []
        for pool, name in enumerate(POOLS):
            mask = index[:,3] == pool
            mass = weights[mask]
            if not len(mass) or not np.all(mass > 0) or not np.isclose(mass.sum(), 1):
                raise ValueError("Missing or invalid expert coverage for " + name)
            cdf = np.cumsum(mass) / mass.sum()
            cdf[-1] = 1.
            cdfs.extend(pool + cdf)
            starts.extend(index[mask,2])
        self.starts = torch.tensor(starts, device=device, dtype=torch.long)
        self.cdf = torch.tensor(cdfs, device=device, dtype=torch.float64)
        self.identity = dict(source="Command-conditioned temporal carry poses", config=str(path),
                             manifest_sha256=digest(manifest_path), **manifest)

    def get_expert_obs(self, batch_size, behavior_condition, height_condition, generator=None):
        condition = torch.cat((behavior_condition, height_condition), dim=1)
        if condition.shape != (batch_size, 9):
            raise ValueError("V4 requires a condition for every policy window")
        behavior = behavior_condition.argmax(-1)
        pool = torch.where(behavior == 0, height_condition.argmax(-1), behavior + 2)
        if not torch.equal(condition, self.table[pool]):
            raise ValueError("Invalid policy behavior/height condition")
        uniform = torch.rand(batch_size, device=pool.device, dtype=self.cdf.dtype, generator=generator)
        # Float64 addition can round the largest uniform in a pool to the
        # next integer boundary. Keep every draw inside its requested pool.
        lower_edge = pool.to(dtype=self.cdf.dtype)
        upper_draw = torch.nextafter(lower_edge + 1, lower_edge)
        row = torch.searchsorted(self.cdf, torch.minimum(lower_edge + uniform, upper_draw), right=True)
        start = self.starts[row, None]
        lower = self.spacing.long()
        pose = torch.lerp(self.frames[start + lower], self.frames[start + lower + 1],
                          (self.spacing - lower)[:, None])
        return torch.cat((pose.flatten(1), condition), dim=1)


class PoseAMPMotionLib(MotionLib):
    """Sample independent valid reference poses with the original preprocessing."""
    def __init__(self, motion_file, mapping_file, dof_names, fps, device,
                 control_dt, thresh_robot2object, motion_root=None):
        self.config_path, self.entries, self.files = validate_carrywith_config(
            motion_file, motion_root)
        if fps != 60:
            raise ValueError("HOLD/CarryWith experts are audited at exactly 60 FPS")
        if not math.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("Expert control_dt must be positive")
        self.control_dt = control_dt
        self.motion_root = Path(motion_root).resolve() if motion_root else None
        self._resolved_by_name = {file.name: file for file in self.files}
        super().__init__(str(self.config_path), mapping_file, dof_names, fps, device,
                         window_length=1, ratio_random_range=(1., 1.),
                         thresh_robot2object=thresh_robot2object)
        source = "Pose-HOLD+CarryWith-mode-conditioned" if "hold" in self.skills else "Pose-CarryWith-only"
        self.identity = dict(
            source=source,
            config=str(self.config_path),
            files=[dict(name=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                   for p in self.files],
            weights={skill: self.motion_weights[skill].tolist() for skill in self.skills},
            fps=fps,
            control_dt=control_dt,
            pose_features=54,
            pose_history=1,
            condition="stand=1,moving=0",
        )
        # Existing checkpoints compare all identity fields except config path.
        # Keep the v1 identity byte-for-byte compatible; add provenance only to v2.
        if yaml.safe_load(self.config_path.read_text()).get('schema_version', 1) == 2:
            self.identity.update(
                schema_version=2,
                config_sha256=hashlib.sha256(self.config_path.read_bytes()).hexdigest(),
                mapping_sha256=hashlib.sha256(Path(mapping_file).read_bytes()).hexdigest(),
                entries=self.entries)

    def resolve_motion_file(self, directory, filename):
        return str(self._resolved_by_name[Path(filename).name])

    def process_motions(self, dof_names):
        if len(dof_names) != 29 or self.mapping != {name: i for i, name in enumerate(dof_names)}:
            raise ValueError("HOLD/CarryWith requires the audited 29-joint mapping order")
        for skill in self.skills:
            for entry, clip in zip(self.entries[skill], self.motion_data[skill]):
                path = self._resolved_by_name[Path(entry["file"]).name]
                n = len(clip["base_height"])
                if entry.get('source_kind') == 'generated':
                    metadata = json.loads(path.with_suffix('.json').read_text())
                    if metadata.get('joint_names') != list(dof_names):
                        raise ValueError(f'{path}: generated joint-name mapping mismatch')
                    if 'box_quat' not in clip:
                        raise ValueError(f'{path}: generated reference requires full box rotation')
                    for key in ('base_quat', 'box_quat'):
                        if (clip[key][1:] * clip[key][:-1]).sum(-1).lt(0).any():
                            raise ValueError(f'{path}: discontinuous quaternion signs')
                if n < 1:
                    raise ValueError(f"{path}: expert clip must contain at least one pose")
                if any(isinstance(value, torch.Tensor) and not torch.isfinite(value).all()
                       for value in clip.values()):
                    raise ValueError(f"{path}: expert clip contains non-finite values")
                contracts = (("base_height", ()), ("base_position", (3,)), ("base_quat", (4,)),
                             ("joint_position", (29,)), ("joint_velocity", (29,)),
                             ("box_pos_local", (3,)))
                for key, tail in contracts:
                    if (key not in clip or clip[key].shape != (n, *tail)
                            or not torch.isfinite(clip[key]).all()):
                        raise ValueError(f"{path}: invalid {key} feature contract")
                links = clip.get("link_position")
                if (links is None or links.ndim != 3 or links.shape[0] != n
                        or links.shape[1] < 5 or links.shape[2] != 3
                        or not torch.isfinite(links).all()):
                    raise ValueError(f"{path}: invalid hands/feet/head link positions")
                for key in ("base_quat", "box_quat"):
                    if key in clip:
                        quat = clip[key]
                        if quat.shape != (n, 4) or not torch.isfinite(quat).all():
                            raise ValueError(f"{path}: invalid {key} feature contract")
                        if not torch.allclose(quat.norm(dim=-1), torch.ones(n), atol=1e-3, rtol=1e-3):
                            raise ValueError(f"{path}: {key} must contain unit quaternions")
        super().process_motions(dof_names)

    def _sample_pose(self, skill, batch_size):
        ids = torch.multinomial(self.motion_weights[skill], batch_size, replacement=True)
        length = self.motion_len[skill][ids]
        # Draw a valid continuous reference-frame coordinate. For a one-frame
        # clip, floor == ceil == 0; otherwise interpolation stays in bounds.
        coordinate = torch.rand(batch_size, device=self.device) * (length - 1).clamp_min(0)
        floor = coordinate.floor().long()
        ceil = torch.minimum(floor + 1, length - 1)
        offsets = self.motion_start_ids[skill][ids]
        blend = (coordinate - floor).unsqueeze(-1)

        def sample(tensor):
            return tensor[offsets + floor] * (1 - blend) + tensor[offsets + ceil] * blend

        raw_pose = torch.cat([sample(t) for t in (
            self.motion_base_height,
            self.motion_dof_pos,
            self.motion_end_effector_pos,
            self.motion_box_pos,
            self.motion_base_lin_vel,
            self.motion_base_ang_vel,
            self.motion_base_rot,
        )], dim=-1)
        return project_pose_amp(raw_pose)

    def get_expert_obs(self, batch_size, stand_mode=None):
        if stand_mode is None:
            stand_mode = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
        else:
            stand_mode = torch.as_tensor(stand_mode, device=self.device).bool().reshape(-1)
            if len(stand_mode) != batch_size:
                raise ValueError("Expert Stand/Moving labels must match batch_size")
        pose = torch.empty(batch_size, 54, device=self.device)
        for mode, skill in ((False, "carryWith"), (True, "hold")):
            selected = stand_mode == mode
            if not selected.any():
                continue
            # CarryWith-only remains an explicit ablation. Its Stand-labelled
            # rows keep the discriminator condition even when the source falls back.
            source = skill if skill in self.skills else "carryWith"
            pose[selected] = self._sample_pose(source, int(selected.sum()))
        return condition_pose_observation(pose, stand_mode)


class TemporalPoseAMPMotionLib(PoseAMPMotionLib):
    """Unconditioned, clip-local windows at the actual policy control interval."""
    def __init__(self, *args, carrywith_ratio=.70, hold_ratio=.30, **kwargs):
        self.group_probabilities = dict(carryWith=carrywith_ratio, hold=hold_ratio)
        if (any(not math.isfinite(p) or p <= 0 for p in self.group_probabilities.values())
                or not math.isclose(carrywith_ratio + hold_ratio, 1.)):
            raise ValueError("Temporal expert group probabilities must be positive and sum to one")
        self.length_audit = []
        super().__init__(*args, **kwargs)
        if set(self.skills) != set(self.group_probabilities):
            raise ValueError("Temporal Pose AMP requires both carryWith and hold groups")
        self.window_length = 10
        self.env_fps = 1. / self.control_dt
        self.motion_probabilities = torch.cat([
            self.group_probabilities[skill] * self.motion_weights[skill] / self.motion_weights[skill].sum()
            for skill in self.skills])
        self.identity.update(source="Task-Agnostic-Temporal-Pose-HOLD+CarryWith",
                             pose_history=10, condition=None,
                             group_probabilities=self.group_probabilities,
                             clip_probabilities=self.motion_probabilities.tolist(),
                             ratio_random_range=[1., 1.], chronological_order="oldest_to_newest",
                             length_audit=self.length_audit)

    def load_motions(self, motion_file, mapping_file):
        super().load_motions(motion_file, mapping_file)
        span = 9 * self.fps * self.control_dt
        required = math.ceil(span) + 1
        for skill in self.skills:
            for i, clip in enumerate(self.motion_data[skill]):
                n = int(self.motion_len[skill][i])
                extended = n - 1 < span
                name = self.entries[skill][i]["file"]
                if n < 1:
                    raise ValueError(f"{name}: empty temporal reference")
                if extended:
                    # Audit actual motion, not just a group/category label. A short
                    # moving clip must fail loudly; never wrap, concatenate or drop.
                    keys = ("base_position", "base_height", "base_quat", "joint_position",
                            "link_position", "box_pos_local", "box_quat")
                    static = skill == "hold" and all(
                        torch.allclose(clip[k], clip[k][:1].expand_as(clip[k]), atol=1e-6, rtol=0.)
                        for k in keys if k in clip)
                    static &= torch.allclose(clip["joint_velocity"],
                                             torch.zeros_like(clip["joint_velocity"]), atol=1e-6, rtol=0.)
                    if not static:
                        raise ValueError(f"{name}: {n} frames cannot cover {span:.6g} reference-frame intervals; not static HOLD")
                    # Extend only in memory. Disk reference bytes and weights stay intact.
                    for key, value in list(clip.items()):
                        if isinstance(value, torch.Tensor) and value.ndim and len(value) == n:
                            clip[key] = value[:1].expand(required, *value.shape[1:]).clone()
                    self.motion_len[skill][i] = required
                self.length_audit.append(dict(file=name, frames=n, span_frames=span,
                                              static_extension=extended,
                                              sampling_frames=int(self.motion_len[skill][i])))
        # Recompute offsets after legal in-memory static extension, before preprocessing.
        offset = 0
        for skill in self.skills:
            self.tot_len[skill] = self.motion_len[skill].sum()
            self.motion_end_ids[skill] = self.motion_len[skill].cumsum(0) + offset
            self.motion_start_ids[skill] = self.motion_end_ids[skill] - self.motion_len[skill]
            offset += int(self.tot_len[skill])
        self.motion_start_ids_tot = torch.cat(list(self.motion_start_ids.values()))
        self.motion_end_ids_tot = torch.cat(list(self.motion_end_ids.values()))
        self.motion_len_tot = torch.cat(list(self.motion_len.values()))

    def sample_window_coordinates(self, batch_size):
        ids = torch.multinomial(self.motion_probabilities, batch_size, replacement=True)
        spacing = self.fps * self.control_dt
        last = self.motion_len_tot[ids] - 1
        start = torch.rand(batch_size, device=self.device) * (last - 9 * spacing)
        coordinates = start[:, None] + torch.arange(10, device=self.device) * spacing
        return ids, coordinates

    def get_expert_obs(self, batch_size):
        ids, coordinates = self.sample_window_coordinates(batch_size)
        last = self.motion_len_tot[ids, None] - 1
        floor = torch.minimum(coordinates.floor().long(), last)
        ceil = torch.minimum(floor + 1, last)
        blend = (coordinates - floor).unsqueeze(-1)
        offset = self.motion_start_ids_tot[ids, None]

        def sample(tensor):
            return tensor[offset + floor] * (1 - blend) + tensor[offset + ceil] * blend

        raw = torch.cat([sample(t) for t in (
            self.motion_base_height, self.motion_dof_pos, self.motion_end_effector_pos,
            self.motion_box_pos, self.motion_base_lin_vel, self.motion_base_ang_vel,
            self.motion_base_rot)], dim=-1)
        return project_temporal_pose_amp(raw.flatten(1))
