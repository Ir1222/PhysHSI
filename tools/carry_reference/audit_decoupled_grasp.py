"""Recompute v3 expert-window and grasp calibration evidence before training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from legged_gym.soft_grasp import SoftGraspRegion

ROOT = Path(__file__).resolve().parents[2]
NAME = "temporal_pose_amp_v3_decoupled_grasp"


def summary(samples):
    return dict(zip(("p05", "p50", "p95", "mean"),
                    [*np.quantile(samples, [.05, .5, .95]), float(np.mean(samples))]))


def audit_windows():
    path = ROOT / "legged_gym/resources/config" / (NAME + ".yaml")
    config = yaml.safe_load(path.read_text())
    rows, totals, mixture = [], {}, []
    # Stratify the continuous uniform start coordinate per clip. Global rows
    # use the same quadrature density per unit of sampling probability.
    columns = ("heading_vx_m_s", "heading_vy_m_s", "yaw_rad_s", "amp_base_height_m", "pelvis_z_m")
    for group, entries in config["motions"].items():
        mass = {"carryWith": .7, "hold": .3}[group]
        for entry in entries:
            prob = mass * entry["weight"] / sum(e["weight"] for e in entries)
            category = entry["sampling_category"]
            totals[category] = totals.get(category, 0) + prob
            clip = torch.load(path.parent / config["dataset_root"] / entry["file"], weights_only=False)
            pos = np.asarray(clip["base_position"])
            yaw = np.unwrap(Rotation.from_quat(clip["base_quat"]).as_euler("xyz")[:, 2])
            n = round(100000 * prob)
            start = (np.arange(n) + .5) / n * (len(pos) - 1 - 10.8)
            coords = start[:, None] + 1.2 * np.arange(10)
            def interp(data):
                return np.interp(coords, np.arange(len(pos)), data)
            angle = interp(yaw)
            mid = (angle[:, :-1] + angle[:, 1:]) / 2
            dx, dy = (np.diff(interp(pos[:, k]), axis=1) / .02 for k in (0, 1))
            vx = (dx * np.cos(mid) + dy * np.sin(mid)).mean(1)
            vy = (dy * np.cos(mid) - dx * np.sin(mid)).mean(1)
            windows = np.stack((vx, vy, (angle[:, -1] - angle[:, 0]) / .18,
                                interp(np.asarray(clip["base_height"]).reshape(-1)).mean(1),
                                interp(pos[:, 2]).mean(1)), axis=1)
            mixture.append(windows)
            rows.append(dict(file=entry["file"], sha256=entry["sha256"], category=category,
                             probability=prob, net_yaw_degrees=np.degrees(yaw[-1]-yaw[0]),
                             negative_vx_fraction=float((vx < 0).mean()),
                             windows={k: summary(v) for k, v in zip(columns, windows.T)}))
    return dict(fps=60, control_dt=.02, window_frames=10, stratified_windows=100000,
                category_mass=totals, clips=rows,
                mixture={k: summary(v) for k, v in zip(columns, np.concatenate(mixture).T)})


def audit_grasp(symmetry=False):
    t = json.loads((ROOT / "evaluation/carry_reference_round1/grasp_template.json").read_text())
    path = ROOT / t["source"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == t["source_sha256"]
    data = np.load(path)
    with path.with_suffix("").with_suffix(".csv").open() as stream:
        rows = list(csv.DictReader(stream))
        selected = [int(r["step"]) + 1 for r in rows
                    if r["executed_phase"] == "1" and r["robot_reset"] == "False"
                    and all(json.loads(r["hand_contact"]))]
    # Identify recorded body indices from the known source frame, then hold
    # them fixed for the entire rollout. Runtime resolves named palm links.
    i = t["source_frame"]
    b = data["box"][i, 0]
    local = Rotation.from_quat(b[3:7]).inv().apply(data["body"][i, 0, :, :3] - b[:3])
    ids = []
    for palm in t["T_box_palms"]:
        error = np.linalg.norm(local - np.array(palm)[:3, 3], axis=1)
        assert error.min() < .0001
        ids.append(error.argmin())
    body, box, size = (torch.tensor(data[k][selected, 0]) for k in ("body", "box", "box_size"))
    region = SoftGraspRegion("cpu")
    if symmetry:
        gates = [int(r["step"]) + 1 for r in rows if r["handoff_trigger"] == "True"]
        assert len(gates) == 1 and gates[0] < min(selected) and len(selected) == 662
        gate = gates[0]
        pelvis = torch.tensor(data["root"][gate, :, 3:7])
        gate_box = torch.tensor(data["box"][gate, :, 3:7])
        report = dict(source=t["source"], sha256=t["source_sha256"], handoff_frame=gate, frames=len(selected))
        original = None
        for label in ("original", "local_z_180"):
            pose = box.clone()
            handoff_quat = gate_box.clone()
            if label == "local_z_180":
                z180 = Rotation.from_quat([0, 0, 1, 0])
                for quat in (pose[:, 3:7], handoff_quat):
                    quat[:] = torch.from_numpy((Rotation.from_quat(quat) * z180).as_quat())
            choice = region.handoff_half_turn(pelvis, handoff_quat)
            fixed = region.measure(body[:, ids], pose, size)
            locked = region.measure(body[:, ids], pose, size, choice.expand(len(pose)))
            def metrics(result):
                reward, error, wrong = result
                return dict(mean_reward=reward.mean().item(), wrong_fraction_lr=wrong.float().mean(0).tolist(),
                            mean_region_error_m_lr=error.mean(0).tolist())
            report[label] = dict(half_turn_at_handoff=choice.item(), fixed=metrics(fixed), locked=metrics(locked))
            if original is None:
                original = locked
            else:
                for before, after in zip(original, locked):
                    torch.testing.assert_close(before, after, atol=2e-5, rtol=0)
                report["max_paired_reward_difference"] = (original[0] - locked[0]).abs().max().item()
        return report
    reward, error, wrong = region.measure(body[:, ids], box, size)
    swapped, _, _ = region.measure(body[:, ids[::-1]], box, size)
    assert len(selected) > 50 and reward.median() > .9 and swapped.max() == 0
    return dict(source=t["source"], sha256=t["source_sha256"], cohort="Student, both instantaneous contacts, no reset",
                frames=len(selected), left_error_m=summary(error[:, 0].numpy()),
                right_error_m=summary(error[:, 1].numpy()), reward=summary(reward.numpy()),
                wrong_side_fraction=float(wrong.float().mean()), swapped_max_reward=float(swapped.max()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--grasp-symmetry", action="store_true")
    args = parser.parse_args()
    destination = ROOT / "evaluation" / NAME
    destination.mkdir(exist_ok=True)
    reports = ([("grasp_symmetry", audit_grasp(symmetry=True))] if args.grasp_symmetry else
               [("expert_windows", audit_windows()), ("grasp_calibration", audit_grasp())])
    for filename, report in reports:
        (destination / (filename + ".json")).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
