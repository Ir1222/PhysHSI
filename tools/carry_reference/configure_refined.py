"""Write the opt-in V4 YAML from reviewed source payloads and their signed-off audits."""
import hashlib
import json
from pathlib import Path

import yaml

from refine_pools import default_refinement


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "legged_gym/resources/config"
STATIC = [
    "ref_hold_carrywith1_grasp", "ref_hold_carrywith2_grasp", "rf_height_hold_lower",
    "rf_height_hold_raise", "rf_static_historical", "rf_static_teacher", "rf_static_v3_1",
    "rf_static_v3_6", "rf_static_v3_low",
]
TURN = [
    "rf_turn_B13", "rf_turn_S0_normal", "rf_turn_S1_slow_gentle", "rf_turn_S1_slow_normal",
    "rf_turn_S5_slow_arc", "rf_turn_S8_slow_gentle", "rf_turn_u4_slow",
]


def main():
    cfg = yaml.safe_load((CONFIG / "temporal_pose_amp_v4_command_aware.yaml").read_text())
    dataset = CONFIG / cfg["dataset_root"]
    cfg["description"] = "Refined V4 carry references. Each valid policy window requests its matching pool."
    cfg["v4"]["manifest"] = "../../../evaluation/temporal_pose_amp_v4_reference_refined/reference_audit/manifest.json"
    cfg["v4"]["expert"].update(context_s=1.5, straight_yaw_max=0.09, turn_yaw_min=0.10)
    cfg["v4"]["refinement"] = default_refinement()
    for entries in cfg["motions"].values():
        for entry in entries:
            if entry["source_kind"] == "legacy":
                entry["eligible_pools"] = []
    for group, names, pools in [
        ("hold", STATIC, ["STATIC_LOW", "STATIC_MID", "STATIC_HIGH"]),
        ("carryWith", TURN, ["LEFT_TURN", "RIGHT_TURN"]),
    ]:
        for name in names:
            motion = Path("carry_reference_v4_refined") / (name + ".pt")
            sidecar = motion.with_suffix(".json")
            meta_bytes = (dataset / sidecar).read_bytes()
            meta = json.loads(meta_bytes)
            digest = hashlib.sha256((dataset / motion).read_bytes()).hexdigest()
            if meta["kinematics"] != "passed" or meta["sha256"] != digest or meta["file"] != motion.name:
                raise ValueError(f"Invalid reviewed reference {motion}")
            cfg["motions"][group].append(dict(
                file=str(motion), weight=1, source_kind="generated", sha256=digest,
                metadata_file=str(sidecar), metadata_sha256=hashlib.sha256(meta_bytes).hexdigest(),
                category=meta["category"], group=meta["group"], physics=meta["physics"],
                sampling_category="turn" if group == "carryWith" else "height", eligible_pools=pools.copy(),
            ))
    target = CONFIG / "temporal_pose_amp_v4_reference_refined.yaml"
    target.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(target)


if __name__ == "__main__":
    main()
