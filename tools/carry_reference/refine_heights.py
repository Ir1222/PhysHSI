"""Build and inspect the shallow height donors and measured free-box holds for refined V4."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Slerp
import torch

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
    load,
    resample,
    sha,
    transform,
    write_json,
)
from audit import IndependentFK, geometry_metrics
from command_windows import canonical, geometry
from fetch_omni import REVISION as OMNI_REVISION
from select_omni import joint_order, read_omni
from legged_gym.soft_grasp import SoftGraspRegion

DEST = DATA / "carry_reference_v4_refined"
AUDIT = ROOT / "evaluation/temporal_pose_amp_v4_reference_refined/reference_audit"
CACHE = ROOT.parent / "PhysHSI-data-cache"
REV = "f80b04d384d4ec8922c88deada878c88597a3cf9"
# Continuous shallow phases. Start is inclusive and end exclusive.
SQUATS = [("lower", "squating_000.h5", 49, 64), ("raise", "squatting_001.h5", 363, 379)]
# Indices refer to post-physics CSV control steps, not the initial env.reset() row.
RECORDS = [
    ("historical", "template_rollout_with_mass", 0, 636, 706, 1, False),
    ("v3_1", "v3_static", 1, 720, 810, 1, False),
    ("v3_6", "v3_static", 6, 620, 710, 1, False),
    ("teacher", "teacher_postpickup", 1, 520, 590, 0, True),
    ("v3_low", "v3_static", 4, 1264, 1364, 1, True),
]
TEMPLATE = json.loads((REPORT / "grasp_template.json").read_text())


def extrema(values):
    return dict(zip(("min", "median", "p95", "max"), np.percentile(values, [0, 50, 95, 100]).tolist()))


def kinematic_checks(path, meta):
    d = load(path)
    bot = Robot(meta["box_size_m"], meta["box_mass_kg"])
    fk = IndependentFK()
    from common import ENDPOINTS

    err = 0.0
    for frame in range(len(d["base_position"])):
        p = d["base_position"][frame]
        poses = fk(p, d["base_quat"][frame], d["joint_position"][frame])
        expected = np.asarray([poses[s][:3, 3] - p for s in ENDPOINTS])
        err = max(err, float(abs(expected - d["link_position"][frame]).max()))
    g = geometry_metrics(d, bot)
    g.update(
        fk_max_error_m=err,
        max_joint_excess_rad=float(
            np.maximum(bot.limits[:, 0] - d["joint_position"], d["joint_position"] - bot.limits[:, 1])
            .clip(0)
            .max()
        ),
        velocity_limit_ratio_max=float(np.max(abs(d["joint_velocity"]) / bot.limits[:, 2])),
        root_quat_norm_error_max=float(abs(np.linalg.norm(d["base_quat"], axis=1) - 1).max()),
        box_quat_norm_error_max=float(abs(np.linalg.norm(d["box_quat"], axis=1) - 1).max()),
    )
    gg = geometry(canonical(path), bot, SoftGraspRegion("cpu"))
    g["hand_signed_gap_m"] = extrema(gg["gap"])
    g["calibrated_score"] = extrema(gg["score"])
    g["height_speed_m_s"] = extrema(abs(derivative(d["base_position"][:, 2])))
    if (
        err > 2e-5
        or g["max_joint_excess_rad"] > 0.01
        or g["velocity_limit_ratio_max"] > 1.02
        or g["root_quat_norm_error_max"] > 1e-5
        or g["box_quat_norm_error_max"] > 1e-5
        or g["forbidden_box_min_signed_contact_m"] < -0.012
        or g["sole_min_z_m"] < -0.012
        or g["robot_self_min_signed_contact_m"] < -0.015
        or gg["score"].min() < 0.25
        or gg["gap"].max() > 0.015
        or gg["gap"].min() < -0.006
    ):
        raise ValueError(f"{path.name} height geometry failed: {g}")
    meta.update(kinematics="passed", kinematic_measurements=g)
    write_json(path.with_suffix(".json"), meta)
    return gg


def capture_source(prefix, env, a, b):
    with np.load(prefix.with_suffix(".states.npz")) as state:
        with prefix.with_suffix(".csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if int(r["env_id"]) == env]
        # The initial viewer reset itself calls step(). Confirm alignment before slicing.
        offset = len(state["phase"]) - len(rows)
        assert offset == 1 and np.array_equal(
            state["phase"][offset:, env], [int(r["executed_phase"]) for r in rows]
        )
        ids = slice(a + offset, b + offset)
        keys = ("root", "box", "joints", "joint_velocity", "box_size", "box_mass", "phase", "reset")
        samples = {k: state[k][ids, env].copy() for k in keys}
        for name in ("hand_contact", "hand_force", "executed_command", "box_clearance"):
            samples[name] = np.asarray([json.loads(r[name]) for r in rows[a:b]])
        samples["executed_height"] = np.asarray([float(r.get("executed_height", 0)) for r in rows[a:b]])
        # Save the original hand/box measured signal and shape even for transplanted geometry.
        samples["step"] = np.arange(a, b)
    return samples


def measured_recordings(cache):
    for label, cap, env, a, b, phase, transplant in RECORDS:
        hist = cap == "template_rollout_with_mass"
        prefix = (REPORT if hist else cache / "height_capture_v4") / cap
        observed = AUDIT / "height_evidence" / (label + ".npz")
        if not observed.is_file():
            source = capture_source(prefix, env, a, b)
            observed.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(observed, **source)
            source_meta = json.loads(prefix.with_suffix(".metadata.json").read_text())
            write_json(
                observed.with_suffix(".json"),
                dict(
                    capture=cap,
                    capture_env=env,
                    csv_steps_exclusive=[a, b],
                    full_states_sha256=sha(prefix.with_suffix(".states.npz")),
                    full_csv_sha256=sha(prefix.with_suffix(".csv")),
                    source_config=source_meta,
                ),
            )
        else:
            with np.load(observed, allow_pickle=False) as payload:
                source = dict(payload)
        evidence = json.loads(observed.with_suffix(".json").read_text())
        root, box, joints = source["root"], source["box"], source["joints"]
        h = source["hand_contact"].all(1)
        if (
            not np.all(source["phase"] == phase)
            or source["reset"].any()
            or h.mean() < 0.95
            or source["box_clearance"].min() < 0.05
            or (phase == 1 and np.max(abs(source["executed_command"])) > 1e-6)
        ):
            raise ValueError("Unstable or mismatched source segment " + cap)
        # Translate XY together to keep large vector-environment origins out of float32 FK.
        origin = np.r_[root[0, :2], 0.0]
        pp, qq, jj = resample(root[:, :3] - origin, root[:, 3:7], joints, 50)
        bp, bq, _ = resample(box[:, :3] - origin, box[:, 3:7], joints[:, :1], 50)
        measured_boxes = np.asarray([transform(p, q) for p, q in zip(bp, bq)])
        template = TEMPLATE.copy()
        sensor = dict(
            integrated_planar_speed_m_s=float(
                np.linalg.norm(root[-1, :2] - root[0, :2]) / ((len(root) - 1) / 50)
            ),
            avg_planar_speed_m_s=float(np.linalg.norm(root[:, 7:9], axis=1).mean()),
            mean_box_speed_m_s=float(np.linalg.norm(box[:, 7:10], axis=1).mean()),
            mean_signed_yaw_rate_rad_s=float(root[:, 12].mean()),
            bilateral_ratio=float(h.mean()),
            minimum_box_clearance_m=float(source["box_clearance"].min()),
            resets=int(source["reset"].sum()),
            min_max_pelvis_m=[float(root[:, 2].min()), float(root[:, 2].max())],
        )
        source_geometry = geometry(
            dict(p=pp, q=qq, j=jj, jv=derivative(jj), b=bp, bq=bq),
            Robot(source["box_size"][0], source["box_mass"][0]),
            SoftGraspRegion("cpu"),
        )
        source_diagnostics = dict(
            soft_score=extrema(source_geometry["score"]),
            hand_gap_m=extrema(source_geometry["gap"]),
            raw_foot_clearance_m=extrema(source_geometry["sole"]),
        )
        if transplant:
            jj[:, 12:] = TEMPLATE["joint_position"][12:]
        else:
            template.update(
                box_size_m=source["box_size"][0].tolist(), box_mass_kg=float(source["box_mass"][0])
            )
        path = DEST / ("rf_static_" + label + ".pt")
        m = dict(
            source=str(observed.relative_to(ROOT)),
            source_sha256=sha(observed),
            source_metadata_sha256=sha(observed.with_suffix(".json")),
            source_revision="6b13743d71b605b75569fcce1d04403d9590820d",
            source_fps=50,
            independent_source=f"{cap}/env{env}",
            capture=evidence,
            source_frames=[a, b],
            source_frame_basis="original CSV step; raw NPZ index = step + 1",
            category="static_recorded",
            group="height",
            box_size_m=template["box_size_m"],
            box_mass_kg=template["box_mass_kg"],
            source_free_box_metrics=sensor,
            source_grasp_diagnostics=source_diagnostics,
            conversion=(
                "Recorded root/legs with calibrated waist, arms and box transplant; source grasp differed from calibrated region."
                if transplant
                else "Measured robot and independent box trajectories, common world XY translation; no grasp transplant."
            ),
            resampling="50 to 60 Hz linear translation/joints, shortest path SLERP for pelvis and actual box",
        )
        meta = export(path, pp, qq, jj, template, m, box_poses=None if transplant else measured_boxes)
        if not transplant:
            meta.update(
                physics="observed_source_free_box",
                physics_reason="Contiguous real policy-controlled PhysX carrying interval; independently simulated box. Stored 60 Hz reference interpolates the 50 Hz observations.",
            )
        kinematic_checks(path, meta)
        print(path.name, sensor, flush=True)


def feet_targets(bot, p, q, j):
    """Each measured ankle heading/XY defines one level fixed sole contact."""
    bot.set(p, q, j)
    goals = []
    for side, geoms in zip(("left", "right"), bot.foot_geoms):
        frame = bot.pose(side + "_ankle_roll_link")
        sole = (bot.points(geoms[0]) - frame[:3, 3]) @ frame[:3, :3]
        frame[:3, :3] = R.from_euler("z", R.from_matrix(frame[:3, :3]).as_euler("xyz")[2]).as_matrix()
        frame[2, 3] = -sole[:, 2].min()
        goals.append(frame)
    return goals


def squat(path, label, a, b, data):
    pos, quat, joints, t = (data[k].astype(float) for k in ("pos", "quat", "joints", "time"))
    idx = slice(a, b)
    p, q, j = pos[idx].copy(), quat[idx].copy(), joints[idx].copy()
    # The shallow source branch is monotone; parameterize its *whole-body* movement by height.
    # Use a bounded quintic height velocity for this stationary adaptation.
    hz = p[:, 2].copy()
    sign = 1 if hz[-1] > hz[0] else -1
    if np.min(sign * np.diff(hz)) <= 0:
        raise ValueError("Nonmonotone selected height branch")
    span = abs(hz[-1] - hz[0])
    duration = np.ceil(1.875 * span / 0.042 * FPS) / FPS
    u = np.linspace(0, 1, round(duration * FPS) + 1)
    z = hz[0] + (hz[-1] - hz[0]) * (10 * u**3 - 15 * u**4 + 6 * u**5)
    src_t = np.interp(sign * z, sign * hz, t[idx])
    original_xy = p[0, :2].copy()
    p[:, :2] -= original_xy
    prior = PchipInterpolator(t[idx], p, axis=0)(src_t)
    prior[:, 2] = z
    qout = Slerp(t[idx], R.from_quat(q))(src_t).as_quat()
    prior_j = PchipInterpolator(t[idx], j, axis=0)(src_t)
    bot = Robot(TEMPLATE["box_size_m"], TEMPLATE["box_mass_kg"])
    neutral = np.asarray(TEMPLATE["joint_position"])
    neutral_p = np.asarray(TEMPLATE["base_position"])
    neutral_q = np.asarray(TEMPLATE["base_quat"])
    box0 = transform(neutral_p, neutral_q) @ np.asarray(TEMPLATE["T_pelvis_box"])
    bot.set(neutral_p, neutral_q, neutral, box0)
    torso_box = np.linalg.inv(bot.pose("torso_link")) @ box0
    targets = feet_targets(bot, p[0], q[0], j[0])
    soles = []
    for side, target, g in zip(("left", "right"), targets, bot.foot_geoms):
        pose = bot.pose(side + "_ankle_roll_link")
        pts = ((bot.points(g[0]) - pose[:3, 3]) @ pose[:3, :3]) @ target[:3, :3].T + target[:3, 3]
        soles.extend(pts[pts[:, 2] < 0.004, :2])
    support = ConvexHull(soles).equations
    pelvis = bot.model.body("pelvis").id
    rm = bot.model.body_subtreemass[pelvis]
    mass = TEMPLATE["box_mass_kg"]
    lo = np.r_[bot.limits[:12, 0], [-0.3, -0.3]]
    hi = np.r_[bot.limits[:12, 1], [0.3, 0.3]]
    lo[[3, 9]] = 0.02
    result_p = []
    result_j = []
    boxes = []
    feet_errors = []
    rot_errors = []
    margins = []
    x = np.clip(np.r_[j[0, :12], p[0, :2]], lo + 1e-7, hi - 1e-7)
    for n in range(len(z)):
        upper = neutral[12:].copy()
        upper[:3] += prior_j[n, 12:15] - prior_j[0, 12:15]

        def state(v):
            pp = np.r_[v[12:], z[n]]
            jj = np.r_[v[:12], upper]
            bot.set(pp, qout[n], jj)
            bx = bot.pose("torso_link") @ torso_box
            total = (bot.data.subtree_com[pelvis] * rm + bx[:3, 3] * mass) / (rm + mass)
            err = []
            rot = []
            for side, target in zip(("left", "right"), targets):
                now = bot.pose(side + "_ankle_roll_link")
                err.extend(now[:3, 3] - target[:3, 3])
                rot.extend(R.from_matrix(target[:3, :3].T @ now[:3, :3]).as_rotvec())
            return pp, jj, bx, np.asarray(err), np.asarray(rot), support[:, :2] @ total[:2] + support[:, 2]

        def residual(v):
            _, _, _, foot, rot, dist = state(v)
            return np.r_[
                foot * 100,
                rot * 15,
                np.maximum(dist + 0.012, 0) * 50,
                (v[:12] - prior_j[n, :12]) * 0.07,
                (v[12:] - prior[n, :2]) * 0.4,
            ]

        sol = least_squares(residual, x, bounds=(lo, hi), max_nfev=45, ftol=2e-8, xtol=2e-8, gtol=2e-8)
        x = sol.x
        pp, jj, bx, foot, rot, dist = state(x)
        feet_errors.append(abs(foot).max())
        rot_errors.append(abs(rot).max())
        margins.append(-dist.max())
        result_p.append(pp)
        result_j.append(jj)
        boxes.append(bx)
    if max(feet_errors) > 0.001 or min(margins) < 0.008 or max(rot_errors) > 0.004:
        raise ValueError(f"Height IK residual {max(feet_errors)} {max(rot_errors)} {min(margins)}")
    # The cross-frame numerical test is published once per take in
    # hold_frame_evidence.json. The sidecar records the source schema and identity.
    hold_meta = {k: v for k, v in json.loads(str(data["metadata"])).items() if k != "frame_check"}
    m = dict(
        source="data/g1/teleop/" + path.name,
        source_frames=[a, b],
        source_sha256=sha(path),
        source_fps=1 / np.median(np.diff(t)),
        source_revision=REV,
        source_url="https://github.com/rai-opensource/hold/blob/" + REV + "/data/g1/teleop/" + path.name,
        attribution="HOLD, RAI Institute and Boston Dynamics. CC BY 4.0. Shallow G1 motion adapted by PhysHSI.",
        license="https://creativecommons.org/licenses/by/4.0/",
        independent_source=path.name,
        group="height",
        category="height_adjustment",
        box_size_m=TEMPLATE["box_size_m"],
        box_mass_kg=mass,
        source_h5=hold_meta,
        source_ground_z_m=0.0,
        source_frames_exclusive=[a, b],
        source_duration_s=float(t[b - 1] - t[a]),
        resampling="Stationary contact-constrained adaptation, entire donor pose parameterized by its monotone pelvis-height branch. PCHIP root XY and joint prior, shortest-path SLERP; quintic height with 0.042 m/s maximum.",
        conversion="Fitted root XY and 12 leg joints, fixed ground-level soles, IK bounded to joint limits, source pelvis orientation and relative waist motion. Calibrated arms and torso-to-box transform.",
        foot_fk_max_residual_m=max(feet_errors),
        ankle_orientation_max_residual_rad=max(rot_errors),
        minimum_combined_com_support_margin_m=min(margins),
        peak_pelvis_vertical_velocity_m_s=float(max(abs(derivative(z)))),
        fitted_leg_difference_from_prior_max_rad=float(
            np.max(abs(np.asarray(result_j)[:, :12] - prior_j[:, :12]))
        ),
        source_to_export_duration_s=[float(t[b - 1] - t[a]), duration],
    )
    out = DEST / ("rf_height_hold_" + label + ".pt")
    m = export(out, np.array(result_p), qout, np.asarray(result_j), TEMPLATE, m, box_poses=boxes)
    kinematic_checks(out, m)
    print(out.name, m["minimum_combined_com_support_margin_m"], m["foot_fk_max_residual_m"], flush=True)


def inspect_heights(cache, h5_python):
    bot = Robot(TEMPLATE["box_size_m"], TEMPLATE["box_mass_kg"])
    old = {}
    for name in ("r1_height_cycle", "r1_hold_low", "r1_hold_mid"):
        path = DATA / "carry_reference_round1" / (name + ".pt")
        d = load(path)
        z = d["base_position"][:, 2].astype(float)
        v = derivative(z)
        old[name] = dict(
            sha256=sha(path),
            pelvis_height_m=extrema(z),
            vertical_speed_m_s=extrema(abs(v)),
            peak_vertical_accel_m_s2=float(abs(derivative(v)).max()),
            knee_ranges_rad=[extrema(d["joint_position"][:, i]) for i in (3, 9)],
            ankle_pitch_range_rad=[extrema(d["joint_position"][:, i]) for i in (4, 10)],
            waist_excursion_rad=np.ptp(d["joint_position"][:, 12:15], axis=0).tolist(),
            absolute_pelvis_tilt_deg=extrema(
                np.degrees(np.arccos(R.from_quat(d["base_quat"]).as_matrix()[:, 2, 2].clip(-1, 1)))
            ),
            geometry=geometry_metrics(d, bot),
            native_pd="Failed 11 s free-base + free-box joint PD; historical PD baseline also failed.",
            learned_execution="unverified",
            decision="retained",
        )
    write_json(AUDIT / "existing_height_audit.json", old)
    for label, file, a, b in SQUATS:
        src = cache / "HOLD/data/g1/teleop" / file
        sha_lfs = subprocess.check_output(
            ["git", "-C", str(cache / "HOLD"), "show", REV + ":data/g1/teleop/" + file], text=True
        )
        if "oid sha256:" + sha(src) not in sha_lfs:
            raise ValueError("HOLD file hash differs from pinned LFS pointer")
        npz = cache / "height_capture_v4" / (file + ".npz")
        npz.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [h5_python, str(Path(__file__).with_name("read_hold.py")), str(src), str(npz)], check=True
        )
        with np.load(npz, allow_pickle=False) as d:
            pos, j, t = d["pos"], d["joints"], d["time"]
            q = d["quat"]
            rawfeet = []
            for p0, q0, j0 in zip(pos, q, j):
                bot.set(p0, q0, j0)
                rawfeet.append([bot.points(g[0])[:, 2].min() for g in bot.foot_geoms])
            feet = np.array(rawfeet)
            m = dict(
                file=file,
                source_sha256=sha(src),
                revision=REV,
                total_frames=len(pos),
                selected_frames_exclusive=[a, b],
                root_height=extrema(pos[:, 2]),
                root_tilt_deg=extrema(np.degrees(np.arccos(R.from_quat(q).as_matrix()[:, 2, 2].clip(-1, 1)))),
                knee_range_rad=[extrema(j[:, i]) for i in (3, 9)],
                ankle_pitch_range_rad=[extrema(j[:, i]) for i in (4, 10)],
                foot_min_z_lr_m=[extrema(f) for f in feet.T],
                selected_foot_excursion_m=np.ptp(feet[a:b], axis=0).tolist(),
                source_vertical_speed_m_s=extrema(abs(np.gradient(pos[:, 2], t))),
                rejection="Full unloaded trajectory includes deep and fast squats, shifting feet, inconsistent carrying posture. Only specified shallow branch used.",
            )
            write_json(AUDIT / ("source_" + file + ".json"), m)
            squat(src, label, a, b, d)


def screen_omni(cache):
    """Screen the original robot-object retargets; augmentations would repeat subjects."""
    folder = cache / "omni"
    order = joint_order(folder)
    # The eight sustained lifted candidates all use this upstream object. Its URDF
    # uses an unscaled mesh at identity. Validate both assets before measuring.
    model = folder / "models/largebox"
    asset_hashes = {
        "largebox.obj": "dbcc11281f62e9226f49165252375080d2e490e5a3f0ab6ba917acbd8f7abc1c",
        "largebox.urdf": "627b7cf5b46500c89ca69afdd3ebdcaf64db6c6810dae43b94120eacafbab37e",
    }
    for filename, digest in asset_hashes.items():
        path = model / filename
        if not path.is_file() or sha(path) != digest:
            raise ValueError(
                f"Fetch models/largebox/{filename} from OmniRetarget_Dataset revision {OMNI_REVISION} "
                f"to {path}. Required SHA-256 {digest}"
            )
    with (model / "largebox.obj").open() as stream:
        vertices = np.asarray([np.fromstring(line[2:], sep=" ") for line in stream if line.startswith("v ")])
    tree = cKDTree(vertices)
    robot = Robot()
    inventory = []
    for path in sorted((folder / "robot-object").glob("*_original.npz")):
        p, q, j, fps = read_omni(path, order)
        with np.load(path) as d:
            obj = d["qpos"][:, -3:]
            obj_quat = d["qpos"][:, [37, 38, 39, 36]]
        if not np.allclose(np.linalg.norm(obj_quat, axis=1), 1.0, atol=1e-3):
            raise ValueError(f"Invalid Omni object quaternion in {path.name}")
        z = obj[:, 2]
        lifted = z > np.percentile(z, 5) + 0.12
        yaw = np.unwrap(R.from_quat(q).as_euler("xyz")[:, 2])
        xyv = np.linalg.norm(gaussian_filter1d(derivative(p[:, :2], fps), 0.2 * fps, axis=0), axis=1)
        yr = abs(gaussian_filter1d(derivative(yaw, fps), 0.2 * fps))
        carried = np.linalg.norm(obj - p, axis=1) < 0.60
        good = lifted & carried & (xyv < 0.075) & (yr < 0.16) & (p[:, 2] > 0.67) & (p[:, 2] < 0.80)
        runs = np.flatnonzero(np.diff(np.r_[False, good, False])).reshape(-1, 2)
        eligible = [
            dict(frames=[int(a), int(b)], duration_s=(b - a) / fps, height_span_m=float(np.ptp(p[a:b, 2])))
            for a, b in runs
            if (b - a) / fps >= 1.2
        ]
        for segment in eligible:
            if "_largebox_" not in path.name:
                raise ValueError("Inspect source object geometry for new shortlist entry " + path.name)
            nearest, palm_positions = [], []
            for i in range(*segment["frames"]):
                robot.set(p[i], q[i], j[i])
                rotation = R.from_quat(obj_quat[i]).as_matrix()
                gaps = []
                palms = []
                for geom in robot.hand_geoms:
                    hand = (robot.points(geom) - obj[i]) @ rotation
                    gaps.append(tree.query(hand)[0].min())
                    palms.append(hand.mean(axis=0))
                nearest.append(gaps)
                palm_positions.append(palms)
            nearest = np.asarray(nearest)
            segment.update(
                minimum_vertex_separation_m_lr=[extrema(values) for values in nearest.T],
                bilateral_within_15mm_vertex_fraction=float((nearest.max(axis=1) < 0.015).mean()),
                hand_centroid_travel_in_object_frame_m_lr=[
                    float(np.linalg.norm(np.ptp(track, axis=0)))
                    for track in np.swapaxes(palm_positions, 0, 1)
                ],
            )
        inventory.append(
            dict(file=path.name, sha256=sha(path), source_fps=fps, stationary_lifted_candidates=eligible)
        )
    result = dict(
        revision=OMNI_REVISION,
        source="https://huggingface.co/datasets/omniretarget/OmniRetarget_Dataset",
        coordinate_order="qw qx qy qz x y z for both base and object; named URDF 29 joint map",
        geometry_assets=asset_hashes,
        geometry_metric="Unsigned nearest vertex distance between PhysHSI rubber hands and the source object's scan in its actual frame; diagnostic of geometry only, without contact forces.",
        decision="Screened original lifted intervals. Existing free-box recordings and contact-anchored HOLD shallow cycles supply these bins. No Omni static candidates converted.",
        screening="Object above its own fifth-percentile Z by >0.12m, pelvis/object <0.60m, 0.67<z<0.80, smoothed xy speed <0.075m/s, |yaw|<0.16rad/s for >=1.2s. This is a geometric shortlist only.",
        inventory=inventory,
    )
    write_json(AUDIT / "omni_height_screen.json", result)


def height_review():
    cycle = load(DATA / "carry_reference_round1/r1_height_cycle.pt")
    z = cycle["base_position"][:, 2].astype(float)
    v = derivative(z)
    acc = derivative(v)
    boundary = np.array([29, 149, 179, 299, 329, 449, 479, 599])
    report = dict(
        historical_cycle=dict(
            pelvis_height_m=extrema(z),
            measured_peak_abs_dz_m_s=float(np.max(abs(v))),
            commanded_rate_limit_m_s=0.05,
            analytic_quintic_peak_m_s=0.05 / 2 * 1.875,
            maximum_abs_velocity_at_join_m_s=float(np.max(abs(v[boundary]))),
            maximum_abs_acceleration_at_join_m_s2=float(np.max(abs(acc[boundary]))),
            largest_one_step_velocity_change_m_s=float(np.max(abs(np.diff(v)))),
            join_frames=boundary.tolist(),
            joint_ranges_rad={
                NAMES[i]: extrema(cycle["joint_position"][:, i]) for i in (3, 4, 5, 9, 10, 11, 12, 13, 14)
            },
            fixed_waist_range_rad=np.ptp(cycle["joint_position"][:, 12:15], axis=0).tolist(),
            body_orientation_excursion_rad=float(
                (R.from_quat(cycle["base_quat"][0]).inv() * R.from_quat(cycle["base_quat"])).magnitude().max()
            ),
            kinematic_assessment="Existing fixed waist, torso orientation and calibrated upper body admit this quasi-static cycle at its sampled heights. The same posture family occurs throughout; independent free-box validation of a policy following the entire cycle is unavailable. Retained original bytes.",
        ),
        data_selection=dict(
            earliest_native_capture="Historical V1 Student hold. Crop from same recorded episode that supplied the original calibration template.",
            measured_v3="V3 seed 1, 8 independent PhysX envs, fixed 0.72 m target. Select stable near-zero root displacement, small heading change, fully supported bilateral contacts and no resets. Envs 1 and 6 retain measured grasp. Env 4 contributes an independent low dwell via grasp transplant.",
            teacher="Teacher/V3 seed 4, 4 envs at 0.745 m with 3s stable gate did not yield a sufficiently calm compatible carry. Delaying gate for 12s in 8 envs at seed 1 exposed a steady original Teacher high-chest carry. Its native geometry scored poorly against the calibrated template and only its root/legs were used.",
            rejected="Additional low candidates in V3 envs 0, 2, 3 and 7 had unsuitable or wrong-side original grasps, excessive boundary excursions or would duplicate an already covered pose regime. No originals with incorrect faces entered the bank.",
            hold_adaptation="Two different teleop recordings. Each chosen shallow monotone branch supplies the full posture prior, including torso orientation/waist, foot stance and leg progression. Foot-fixed IK and quintic timing target the loaded carrying task. No deep unloaded pose is imported.",
        ),
        accepted={},
    )
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), constrained_layout=True)
    for (label, file, a, b), color in zip(SQUATS, ["#204f72", "#ae5e24"]):
        m = json.loads((DEST / ("rf_height_hold_" + label + ".json")).read_text())
        d = load(DEST / m["file"])
        t = np.arange(len(d["base_position"])) / FPS
        axes[0, 0].plot(t, d["base_position"][:, 2], color=color, label=label)
        axes[0, 1].plot(t, derivative(d["base_position"][:, 2]), color=color, label=label)
        axes[1, 0].plot(t, d["joint_position"][:, 3], color=color, label=label)
        axes[1, 1].plot(
            t, np.rad2deg(d["joint_position"][:, 14] - d["joint_position"][0, 14]), color=color, label=label
        )
        axes[1, 1].plot(
            t, np.rad2deg(d["joint_position"][:, 12] - d["joint_position"][0, 12]), "--", color=color
        )
        report["accepted"][m["file"]] = dict(
            source=file,
            source_frames=[a, b],
            duration_s=t[-1],
            height_m=extrema(d["base_position"][:, 2]),
            maximum_dz_m_s=float(np.max(np.abs(derivative(d["base_position"][:, 2])))),
            waist_excursion_deg=np.rad2deg(np.ptp(d["joint_position"][:, 12:15], axis=0)).tolist(),
            min_com_margin_m=m["minimum_combined_com_support_margin_m"],
            max_foot_translation_residual_m=m["foot_fk_max_residual_m"],
            dynamic_status=m["physics"],
        )
    for label, _, _, _, _, _, _ in RECORDS:
        path = DEST / ("rf_static_" + label + ".pt")
        m = json.loads(path.with_suffix(".json").read_text())
        d = load(path)
        tt = np.arange(len(d["base_position"])) / FPS
        axes[2, 0].plot(tt, d["base_position"][:, 2], label=label)
        with np.load(ROOT / m["source"]) as e:
            clearance = e["box_clearance"]
            z0 = e["root"][:, 2]
            bil = e["hand_contact"].all(1)
            axes[2, 1].plot(np.arange(len(clearance)) / 50, clearance, label=label)
        report["accepted"][path.name] = dict(
            actual_height_m=extrema(z0),
            actual_free_box_bilateral_fraction=float(bil.mean()),
            geometry_source=m["conversion"],
            original_soft_grasp=m["source_grasp_diagnostics"]["soft_score"],
            actual_force_recording=m["source"],
            dynamic_status=m["physics"],
            combined_com_max_outside_m=m["kinematic_measurements"]["total_com_max_outside_support_m"],
        )
    axes[0, 0].plot(np.arange(len(z)) / FPS, z, "--", color="gray", label="original cycle")
    axes[0, 1].plot(np.arange(len(z)) / FPS, v, "--", color="gray", label="original cycle")
    for ax, title in zip(
        axes.flat,
        (
            "Pelvis height (m)",
            "Vertical velocity (m/s)",
            "Left knee (rad)",
            "Waist change (degrees), pitch solid / yaw dashed",
            "Recorded pelvis height (m)",
            "Recorded box clearance above support (m)",
        ),
    ):
        ax.set_title(title)
        ax.set_xlabel("Time (s)")
        ax.legend(fontsize=8, ncol=2)
        ax.grid(alpha=0.2)
    fig.savefig(AUDIT / "height_review.png", dpi=125)
    plt.close(fig)
    write_json(AUDIT / "height_selection_and_feasibility.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["recordings", "squats", "omni", "review", "all"])
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument(
        "--h5-python", default=sys.executable, help="Python with numpy and h5py, independent of Isaac Gym"
    )
    args = parser.parse_args()
    if args.stage in ("recordings", "all"):
        measured_recordings(args.cache)
    if args.stage in ("squats", "all"):
        inspect_heights(args.cache, args.h5_python)
    if args.stage in ("omni", "all"):
        screen_omni(args.cache)
    if args.stage in ("review", "all"):
        height_review()
