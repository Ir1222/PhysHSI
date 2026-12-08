"""Reuse the round-one local-donor grasp transplant for the narrow backward pool."""

import json
from common import DATA, REPORT, ROOT, export, load, sha
from audit import audit_clip


def build():
    template = json.loads((REPORT / "grasp_template.json").read_text())
    donor = DATA / "carryWith/carrywith2.pt"
    data = load(donor)
    joints = data["joint_position"].astype(float)
    joints[:, 12:] = template["joint_position"][12:]
    path = DATA / "carry_reference_v4/v4_backward_grasp.pt"
    export(
        path,
        data["base_position"].astype(float),
        data["base_quat"].astype(float),
        joints,
        template,
        dict(
            source=str(donor.relative_to(ROOT)),
            source_sha256=sha(donor),
            source_frames=[0, len(joints)],
            source_fps=60,
            group="local",
            category="backward",
            conversion="Unchanged recorded pelvis and 12 leg joints; round-one waist, arms and box transform.",
            resampling="none",
            ground_z_m=0.0,
        ),
    )
    result = audit_clip(path, template)
    if result["kinematics"] != "passed":
        raise ValueError(result["audit"]["failures"])
    print(path, sha(path), sha(path.with_suffix(".json")))


if __name__ == "__main__":
    build()
