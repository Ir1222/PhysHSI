"""Inspect and transplant selected local and HOLD turning donors using the PhysHSI FK/exporter."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from common import (
    DATA,
    FPS,
    NAMES,
    REPORT,
    ROOT,
    R,
    Robot,
    derivative,
    export,
    heading_stats,
    load,
    resample,
    sha,
    transform,
    write_json,
)
from audit import audit_clip

DEST = ROOT / "evaluation/temporal_pose_amp_v4_reference_refined/reference_audit"
OUT = DATA / "carry_reference_v4_refined"
HOLD_REV = "f80b04d384d4ec8922c88deada878c88597a3cf9"
BASE_REV = "6b13743d71b605b75569fcce1d04403d9590820d"
WALKS = (
    "S0_normal_walk_0",
    "S1_slow_walk_1",
    "s13_normal_walk_000",
    "s11_normal_walk_000",
    "S6_normal_walk",
    "u4_normal_walk",
    "u4_slow_walk",
    "S8_slow_walk",
    "S5_slow_walk_0",
    "s11_slow_walk_000",
)
LOCAL = ("B9", "B10", "B12", "B13")
# Selected source intervals in seconds. Boundaries are mapped to original
# integer frames before any interpolation.
CHOICES = {
    "B13": [("rf_turn_B13", 0.0, 2.25)],
    "S0_normal_walk_0": [("rf_turn_S0_normal", 30.25, 33.9)],
    "S1_slow_walk_1": [("rf_turn_S1_slow_gentle", 49.5, 56.4), ("rf_turn_S1_slow_normal", 69.7, 76.3)],
    "S5_slow_walk_0": [("rf_turn_S5_slow_arc", 34.0, 47.0)],
    "S8_slow_walk": [("rf_turn_S8_slow_gentle", 78.65, 82.15)],
    "u4_slow_walk": [("rf_turn_u4_slow", 23.15, 27.1)],
}


REVIEW = {
    "B9": "Existing 90-degree left source retained in the original bank. Strong curvature occupies the initial turn.",
    "B12": "Existing 90-degree right source retained in the original bank. Strong curvature occupies the initial turn.",
    "B10": "Mostly straight after the initial local bend. Only 0.68 seconds meet the candidate screen; no separate transplant.",
    "B13": "The initial continuous right arc is usable. Exclude the later straight path and its deepest sole penetration.",
    "S0_normal_walk_0": "Select a continuous moderate-to-gentle left arc including context around several steps.",
    "S1_slow_walk_1": "Two disjoint low-speed arcs at different magnitudes. These share one source family.",
    "S5_slow_walk_0": "Long clockwise curved walk. Use 13 seconds of its sustained, multi-cycle arc.",
    "S8_slow_walk": "Select the gentle left-arc interval with near-zero lateral speed. Other segments contain stops and reversals.",
    "u4_slow_walk": "Select a sustained moderate right arc. The take also contains backward and near-stationary intervals.",
    "u4_normal_walk": "The candidate 47.70–51.10 s failed the round-one joint velocity/jump criterion. No export.",
    "s13_normal_walk_000": "The curved path is primarily backward, with median heading vx about -0.46 m/s.",
    "s11_normal_walk_000": "The curved path is primarily lateral, with median heading vy about 0.30 m/s.",
    "s11_slow_walk_000": "Primarily lateral motion, with median heading vy about 0.24 m/s.",
    "S6_normal_walk": "The ground path circles while the progressing direction switches between forward, sideways and backward; short local matches add little independent coverage.",
}


def planted_floor(pos, quat, joints, fps):
    """Recover the flat ground datum of each walking take from stationary sole surfaces."""
    robot = Robot()
    stride = max(1, round(fps / 20))
    ankle, sole = [], []
    for p, q, j in zip(pos[::stride], quat[::stride], joints[::stride]):
        robot.set(p, q, j)
        ankle.append([robot.pose(side + "_ankle_roll_link")[:3, 3] for side in ("left", "right")])
        sole.append([robot.points(gs[0])[:, 2].min() for gs in robot.foot_geoms])
    sole = np.asarray(sole)
    speed = np.linalg.norm(derivative(np.asarray(ankle)[:, :, :2], fps / stride), axis=2)
    planted = (speed < 0.12) & (sole < sole.min(1)[:, None] + 0.015)
    if np.count_nonzero(planted) < 15:
        raise ValueError("Insufficient stationary sole samples to establish walking source ground")
    z = sole[planted]
    shift = -float(np.median(z))
    if abs(shift) > 0.025:
        raise ValueError(f"Uncertain walking donor ground datum, offset {shift} m")
    return shift, dict(
        samples=int(len(z)),
        q05_m=float(np.quantile(z, 0.05)),
        q50_m=float(np.median(z)),
        q95_m=float(np.quantile(z, 0.95)),
        speed_threshold_m_s=0.12,
        method="constant vertical translation from median planted URDF sole height; 20 Hz FK, lower foot within 15 mm",
    )


def decode_hold(cache, decoder, stage, rel):
    path = cache / rel
    if not path.is_file() or path.stat().st_size < 512:
        raise FileNotFoundError(f"Missing HDF5 payload: {path}")
    temp = stage / (path.stem + ".npz")
    subprocess.run(
        [decoder, str(Path(__file__).with_name("read_hold.py")), str(path), str(temp)], check=True
    )
    with np.load(temp, allow_pickle=False) as data:
        p, q, j = (data[k] for k in ("pos", "quat", "joints"))
        meta = json.loads(str(data["metadata"]))
    pointer = subprocess.check_output(
        ["git", "-C", str(cache), "show", HOLD_REV + ":" + rel], text=True
    )
    if f"oid sha256:{meta['source_sha256']}" not in pointer.splitlines():
        raise ValueError(f"HOLD content differs from pinned LFS identity for {rel}")
    return p, q, j, meta


def source(name, cache, decoder, stage):
    if name in LOCAL:
        path = next((DATA / "loco_direction").glob(name + "_*.pt"))
        d = load(path)
        p, q, j = (
            np.asarray(d[k], dtype=float) for k in ("base_position", "base_quat", "joint_position")
        )
        meta = dict(
            source=str(path.relative_to(ROOT)),
            dataset_revision=BASE_REV,
            source_sha256=sha(path),
            source_fps=FPS,
            source_quat="xyzw",
            joint_labels=NAMES,
            group="local",
        )
    else:
        rel = f"data/g1/locomotion/walk/{name}.h5"
        p, q, j, meta = decode_hold(cache, decoder, stage, rel)
        shift, ground = planted_floor(p, q, j, meta["source_fps"])
        p[:, 2] += shift
        meta.update(ground_offset_m=shift, ground_calibration=ground)
        meta.update(
            source=rel,
            license="CC BY 4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            upstream="https://github.com/rai-opensource/hold",
            group="hold_g1",
        )
    return p, q, j, meta


def walking_frame_check(robot, pos, quat, joints, fps):
    """Compare stance speed using both candidate interpretations of the sole upstream body."""
    pos, quat, joints = resample(pos, quat, joints, fps)
    pos, quat, joints = pos[::3], quat[::3], joints[::3]
    ankles = {"urdf_pelvis": [], "measured_base_as_pelvis": []}
    for p, q, j in zip(pos, quat, joints):
        robot.set(p, q, j)
        # Reconstruct the recorded upstream base from the decoded pelvis before
        # instantiating the alternative root hypothesis at identical leg angles.
        torso = robot.pose("torso_link").copy()
        for hypothesis, values in ankles.items():
            if hypothesis == "measured_base_as_pelvis":
                robot.set(torso[:3, 3], R.from_matrix(torso[:3, :3]).as_quat(), j)
            values.append([robot.pose(side + "_ankle_roll_link")[:2, 3] for side in ("left", "right")])
    hz = FPS / 3
    moving = np.linalg.norm(derivative(pos[:, :2], hz), axis=1) > 0.4
    return {
        key: stats(np.linalg.norm(derivative(np.asarray(values), hz), axis=2).min(1)[moving])
        for key, values in ankles.items()
    }


def examine(robot, p, q, j):
    """Monitor both actual sole meshes and their near-ground material points."""
    heading = np.unwrap(R.from_quat(q).as_euler("xyz")[:, 2])
    tilt = np.rad2deg(np.arccos(np.clip(R.from_quat(q).as_matrix()[:, 2, 2], -1, 1)))
    _, v = heading_stats(p, q)
    feet, sole, slip, previous = [], [], [], None
    for a, b, c in zip(p, q, j):
        robot.set(a, b, c)
        clouds = [robot.points(g[0]) for g in robot.foot_geoms]
        feet.append([robot.pose(s + "_ankle_roll_link")[:3, 3] for s in ("left", "right")])
        mins = [xyz[:, 2].min() for xyz in clouds]
        sole.append(mins)
        sliding = [np.nan, np.nan]
        if previous is not None:
            for side, (u, w) in enumerate(zip(previous, clouds)):
                contact = (u[:, 2] <= 0.015) & (w[:, 2] <= 0.015)
                if contact.any():
                    sliding[side] = float(np.median(np.linalg.norm((w - u)[contact, :2], axis=1)) * FPS)
        slip.append(sliding)
        previous = clouds
    feet, sole, slip = map(np.asarray, (feet, sole, slip))
    # Candidate search only. The bank independently fits heading/course plus a
    # stride harmonic in a local context for final window indexing.
    vx, vy, omega = uniform_filter1d(v, 79, axis=0).T
    tangent = gaussian_filter1d(derivative(p[:, :2]), 15, axis=0)
    course = np.unwrap(np.arctan2(tangent[:, 1], tangent[:, 0]))
    rate = uniform_filter1d(derivative(course), 79)
    limits = robot.limits[:12]
    excess = np.maximum(np.maximum(limits[:, 0] - j[:, :12], j[:, :12] - limits[:, 1]), 0.0).max(1)
    vratio = (abs(derivative(j[:, :12])) / limits[:, 2]).max(1)
    return dict(
        vx=vx,
        vy=vy,
        yaw=omega,
        course=rate,
        heading=heading,
        pelvis=p[:, 2],
        tilt=tilt,
        feet=feet,
        sole=sole,
        slip=slip,
        excess=excess,
        velocity_ratio=vratio,
    )


def stats(x):
    a = np.asarray(x)
    a = a[np.isfinite(a)]
    return (
        dict(zip(("min", "p05", "p50", "p95", "max"), np.quantile(a, [0, 0.05, 0.5, 0.95, 1]).tolist()))
        if len(a)
        else None
    )


def inspect(name, p, q, j, meta, robot):
    source_frame_count = len(p)
    p, q, j = resample(p, q, j, meta["source_fps"])
    raw = examine(robot, p, q, j)
    good = (
        (raw["vx"] >= 0.4)
        & (raw["vx"] <= 1.05)
        & (abs(raw["vy"]) < 0.18)
        & (np.abs(raw["yaw"]) >= 0.1)
        & (np.abs(raw["yaw"]) <= 0.7)
        & (np.sign(raw["yaw"]) * raw["course"] >= 0.075)
        & (raw["excess"] <= 0.005)
        & (raw["velocity_ratio"] <= 1.0)
        & (raw["tilt"] <= 22)
        & (raw["sole"].min(1) > -0.045)
    )
    ed = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2)
    rows = [
        dict(
            start_s=float(a / FPS),
            end_s=float(b / FPS),
            length_s=float((b - a) / FPS),
            median_yaw=float(np.median(raw["yaw"][a:b])),
            median_vx=float(np.median(raw["vx"][a:b])),
        )
        for a, b in ed
        if b - a >= 15
    ]
    summary = dict(
        source=meta["source"],
        source_revision=meta["dataset_revision"],
        source_sha256=meta["source_sha256"],
        source_fps=meta["source_fps"],
        resampled_frames=len(p),
        duration_s=(len(p) - 1) / FPS,
        source_frame_count=source_frame_count,
        heading_range_deg=float(np.rad2deg(np.ptp(raw["heading"]))),
        signed_net_heading_deg=float(np.rad2deg(raw["heading"][-1] - raw["heading"][0])),
        measured={
            k: stats(raw[k])
            for k in (
                "vx",
                "vy",
                "yaw",
                "course",
                "pelvis",
                "tilt",
                "sole",
                "slip",
                "excess",
                "velocity_ratio",
            )
        },
        stance_fraction_lr=(raw["sole"] < 0.015).mean(axis=0).tolist(),
        candidate_runs=sorted(rows, key=lambda v: v["length_s"], reverse=True)[:12],
        review=REVIEW[name],
        checked_frame_count=int(len(p)),
        raw_joint_names=NAMES,
        raw_joint_bounds_rad=np.column_stack((j.min(0), j.max(0))).tolist(),
        raw_joint_peak_speed_rad_s=abs(derivative(j)).max(0).tolist(),
        ground_calibration=meta.get("ground_calibration"),
        ground_offset_m=meta.get("ground_offset_m", 0.0),
        source_schema={
            k: meta[k]
            for k in (
                "body_labels",
                "joint_labels",
                "dataset_shapes",
                "quat_order",
                "frame_check",
                "min_dt_s",
                "max_dt_s",
            )
            if k in meta
        },
    )
    return raw, p, q, j, summary


def plot_overview(collection, filepath):
    fig, ax = plt.subplots(
        len(collection), 3, figsize=(12, 2.25 * len(collection)), squeeze=False, constrained_layout=True
    )
    for row, (name, (raw, p, j, summary)) in zip(ax, collection.items()):
        t = np.arange(len(p)) / FPS
        row[0].plot(*p[:, :2].T, lw=1)
        row[0].axis("equal")
        row[0].set(xlabel="x (m)", ylabel="y (m)", title=name)
        row[1].plot(t, raw["yaw"], label="heading rate")
        row[1].plot(t, raw["course"], alpha=0.75, label="course rate")
        row[1].set_ylim(-2.1, 2.1)
        row[1].set(ylabel="rad/s", xlabel="source time (s)")
        row[2].plot(t, raw["vx"], label="vx")
        row[2].plot(t, raw["vy"], label="vy")
        row[2].set(ylabel="m/s", xlabel="source time (s)")
        row[1].legend(fontsize=7)
        row[2].legend(fontsize=7)
        for _, a, b in CHOICES.get(name, []):
            for axis in row[1:]:
                axis.axvspan(a, b, alpha=0.14, color="green")
            selected = (t >= a) & (t <= b)
            row[0].plot(*p[selected, :2].T, lw=2, color="green")
    fig.savefig(filepath, dpi=95)
    plt.close(fig)


def prepare(template, label, a_s, b_s, orig, stage):
    p, q, j, meta = orig
    a, b = np.clip(np.rint(np.array([a_s, b_s]) * meta["source_fps"]).astype(int), 0, len(p))
    pos, quat, joints = resample(p[a:b], q[a:b], j[a:b], meta["source_fps"])
    baseline = dict(base_position=pos, base_quat=quat, joint_position=joints.copy())
    joints[:, 12:] = template["joint_position"][12:]
    meta = dict(
        meta,
        source_frames=[int(a), int(b)],
        category="forward_turn",
        conversion="Unchanged donor pelvis and first twelve leg joints. Calibrated waist, arms and pelvis-relative box. No yaw or time edits.",
        resampling="60 Hz, linear root/joints and shortest-arc quaternion SLERP",
        reference_role="turn",
        body_origin_check="Independent URDF FK, labeled root and anatomically ordered G1 joint names.",
    )
    path = stage / (label + ".pt")
    export(path, pos, quat, joints, template, meta)
    result = audit_clip(path, template, donor_baseline=baseline)
    if result["kinematics"] != "passed":
        return result
    OUT.mkdir(parents=True, exist_ok=True)
    for output in (path, path.with_suffix(".json")):
        destination = OUT / output.name
        if destination.exists() and sha(destination) != sha(output):
            raise ValueError(f"Output differs from published reference {destination}; use a new name")
    for output in (path, path.with_suffix(".json")):
        if not (OUT / output.name).exists():
            output.replace(OUT / output.name)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hold-cache", type=Path, default=ROOT.parent / "PhysHSI-data-cache/HOLD")
    parser.add_argument("--hdf-python", default="python", help="Interpreter with h5py and numpy")
    parser.add_argument(
        "--available-only", action="store_true", help="Inspect downloaded candidates during acquisition"
    )
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    template = json.loads((REPORT / "grasp_template.json").read_text())
    robot = Robot(template["box_size_m"], template["box_mass_kg"])
    collection = {}
    reports = {}
    tracks = {}
    sample_columns = (
        "time_s",
        "pelvis_x",
        "pelvis_y",
        "pelvis_z",
        "heading_unwrapped",
        "vx_context",
        "vy_context",
        "yaw_context",
        "course_context",
        "tilt_deg",
        "left_ankle_x",
        "left_ankle_y",
        "left_ankle_z",
        "right_ankle_x",
        "right_ankle_y",
        "right_ankle_z",
        "left_sole_z",
        "right_sole_z",
        "left_proximity_slip",
        "right_proximity_slip",
    )
    tracks["columns"] = np.asarray(sample_columns)
    tracks["slip_missing_rule"] = np.asarray(
        "NaN when no sole material point was within 15 mm in both adjacent frames"
    )
    with tempfile.TemporaryDirectory(prefix="hold_turn_refine_") as tmp:
        stage = Path(tmp)
        frame_evidence = {
            "revision": HOLD_REV,
            "teleop": {},
            "walking": {},
            "walking_metric": "20 Hz FK slower ankle horizontal speed m/s while pelvis planar speed exceeds 0.4 m/s",
        }
        for filename in ("squating_000", "squatting_001"):
            rel = f"data/g1/teleop/{filename}.h5"
            if args.available_only and not (args.hold_cache / rel).exists():
                continue
            *_, info = decode_hold(args.hold_cache, args.hdf_python, stage, rel)
            frame_evidence["teleop"][rel] = dict(
                source_sha256=info["source_sha256"], **info["frame_check"]
            )
        for name in (*LOCAL, *WALKS):
            try:
                donor = source(name, args.hold_cache, args.hdf_python, stage)
            except FileNotFoundError:
                if args.available_only:
                    continue
                raise
            if name in ("S0_normal_walk_0", "S1_slow_walk_1"):
                p, q, j, info = donor
                frame_evidence["walking"][info["source"]] = walking_frame_check(
                    robot, p, q, j, info["source_fps"]
                )
            raw, p, q, j, summary = inspect(name, *donor, robot)
            collection[name] = (raw, p, j, summary)
            reports[name] = summary
            tracks[name] = np.column_stack(
                (
                    np.arange(len(p)) / FPS,
                    p,
                    raw["heading"],
                    raw["vx"],
                    raw["vy"],
                    raw["yaw"],
                    raw["course"],
                    raw["tilt"],
                    raw["feet"].reshape(len(p), 6),
                    raw["sole"],
                    raw["slip"],
                )
            )[::6].astype(np.float32)
            print(name, summary["candidate_runs"][:4], flush=True)
            if args.export:
                for label, a, b in CHOICES.get(name, []):
                    result = prepare(template, label, a, b, donor, stage)
                    summary.setdefault("selected", []).append(
                        dict(
                            file=result["file"],
                            source_frames=result["source_frames"],
                            kinematics=result["kinematics"],
                            failures=result["audit"]["failures"],
                        )
                    )
            else:
                summary["proposed_intervals"] = CHOICES.get(name, [])
    write_json(DEST / "hold_frame_evidence.json", frame_evidence)
    write_json(DEST / "turn_donor_screen.json", reports)
    np.savez_compressed(DEST / "turn_donor_tracks_10hz.npz", **tracks)
    plot_overview(collection, DEST / "turn_donor_paths.png")
    failed = [
        item["file"]
        for report in reports.values()
        for item in report.get("selected", [])
        if item["kinematics"] != "passed"
    ]
    if failed:
        raise RuntimeError(f"Selected turning donors failed their independent audit: {failed}")


if __name__ == "__main__":
    main()
