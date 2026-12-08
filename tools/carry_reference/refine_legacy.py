"""Inspect the seven uncertain legacy grasps and recover two distinct high holds."""
import json

import numpy as np

from audit import audit_clip
from common import DATA, REPORT, ROOT, export, heading_stats, load, sha, write_json

BASE = "6b13743d71b605b75569fcce1d04403d9590820d"
AUDIT = ROOT / "evaluation/temporal_pose_amp_v4_reference_refined/reference_audit"
OUT = DATA / "carry_reference_v4_refined"
DECISIONS = {
    "carrywith1": "Keep original for inspection. Unknown box geometry. Forward motion is already covered.",
    "carrywith2": "Use existing v4_backward_grasp transplant of this recording; do not count it twice.",
    "carrywith3": "Rapid initial pivot with low forward speed followed by mostly straight travel. "
                  "The apparent low-yaw intervals are short and often disagree with the ground course. "
                  "Full transplant also exceeds the round-one single-joint frame-step limit at frame 103.",
    "hold_carrywith1": "Transplant calibrated grasp. This donor has a 0.777 m high stance.",
    "hold_carrywith2": "Transplant calibrated grasp. This donor has a distinct 0.764 m bent-knee stance.",
    "hold_pickup2": "Standing height is above the maximum. Retain actual measured height.",
    "hold_pickup3": "Standing height is above the maximum. Retain actual measured height.",
}


def inspect():
    previous = ROOT / "evaluation/temporal_pose_amp_v4_command_aware/reference_audit/coverage.json"
    template = json.loads((REPORT / "grasp_template.json").read_text())
    findings = {}
    for row in json.loads(previous.read_text())["sources"]:
        if row["source_kind"] != "legacy":
            continue
        path = DATA / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError(f"Changed legacy artifact {path}")
        d = load(path)
        p, q, j = (d[k].astype(float) for k in ("base_position", "base_quat", "joint_position"))
        native = row["original"]
        motion, _ = heading_stats(p, q)
        source = dict(source=str(path.relative_to(ROOT)), source_sha256=sha(path), dataset_revision=BASE,
                      frames=len(p), fps=60, pelvis_height_m=motion["pelvis_ground_height_m"],
                      median_knees_rad=np.median(j[:, [3, 9]], axis=0).tolist(),
                      root_motion=motion, box_rotation_recorded="box_quat" in d, box_dimensions_recorded=False,
                      original_hand_gap_assuming_nominal_box_m=native["hand_mesh_signed_gap_lr"],
                      original_soft_grasp_assuming_nominal_box=native["soft_grasp"],
                      decision=DECISIONS[path.stem])
        findings[path.stem] = source
        if "hand_contact_force" in d:
            source["stored_median_hand_force"] = np.median(d["hand_contact_force"], axis=0).tolist()
        if path.stem not in ("hold_carrywith1", "hold_carrywith2"):
            continue
        j[:, 12:] = np.asarray(template["joint_position"])[12:]
        target = OUT / ("ref_" + path.stem + "_grasp.pt")
        export(target, p, q, j, template, dict(
            source=source["source"], source_sha256=sha(path), dataset_revision=BASE,
            source_frames=[0, len(j)], source_fps=60, group="local", category="high_static",
            conversion="Unchanged synthetic donor root and twelve leg angles; calibrated waist, arms and box SE(3).",
            resampling="none", ground_z_m=0., independent_source=row["file"],
            transferred_contact_forces=False))
        checked = audit_clip(target, template)
        if checked["kinematics"] != "passed":
            raise ValueError(f"{target}: {checked['audit']['failures']}")
        source["converted_reference"] = str(target.relative_to(DATA))
        source["converted_sha256"] = sha(target)
        source["audit"] = checked["audit"]["metrics"]
    write_json(AUDIT / "historical_recovery.json", findings)


if __name__ == "__main__":
    inspect()
