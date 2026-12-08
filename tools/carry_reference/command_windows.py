"""Build the content-addressed, clip-local V4 expert index from the released sources."""

import argparse
import json
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.spatial import ConvexHull, QhullError

from common import (
    DATA,
    ENDPOINTS,
    FPS,
    MAPPING,
    NAMES,
    REPORT,
    ROOT,
    URDF,
    R,
    Robot,
    angular_velocity,
    derivative,
    heading_stats,
    load,
    sha,
    transform,
    write_json,
)
from legged_gym.soft_grasp import SoftGraspRegion

NAME = "temporal_pose_amp_v4_command_aware"
CONFIG = MAPPING.parent / (NAME + ".yaml")
DEST = ROOT / "evaluation" / NAME / "reference_audit"
POOLS = (
    "STATIC_LOW",
    "STATIC_MID",
    "STATIC_HIGH",
    "FORWARD",
    "SLOW_FORWARD",
    "BACKWARD",
    "LEFT_TURN",
    "RIGHT_TURN",
)
S = np.diag([1.0, -1.0, 1.0])
SWAP = [1, 0, 3, 2, 4]
SPAN = 9 * 0.02 * FPS


def joint_mapping():
    joints = {j.get("name"): j for j in ET.parse(URDF).findall("joint")}
    axes = np.array([np.fromstring(joints[n].find("axis").get("xyz"), sep=" ") for n in NAMES])
    other = [
        NAMES.index(n.replace("left_", "right_") if n.startswith("left_") else n.replace("right_", "left_"))
        for n in NAMES
    ]
    sign = np.sum((-axes[other] @ S) * axes, axis=1)
    np.testing.assert_allclose(abs(sign), 1, atol=1e-8)
    np.testing.assert_array_equal(np.array(other)[other], np.arange(29))
    np.testing.assert_array_equal(sign * sign[other], 1)
    return other, sign


def canonical(path):
    d = {k: np.asarray(v, dtype=np.float64) for k, v in load(path).items()}
    p, q = d["base_position"], d["base_quat"]
    heading = R.from_quat(q).as_euler("xyz")[:, 2]
    return dict(
        p=p,
        q=q,
        j=d["joint_position"],
        jv=d["joint_velocity"],
        b=p + d["box_pos_local"],
        bq=d.get("box_quat", R.from_euler("z", heading).as_quat()),
    )


def mirror(data, other, sign):
    def rotation(q):
        matrix = S @ R.from_quat(q).as_matrix() @ S
        np.testing.assert_allclose(np.linalg.det(matrix), 1, atol=1e-6)
        return R.from_matrix(matrix).as_quat()

    return dict(
        p=data["p"] @ S,
        q=rotation(data["q"]),
        j=data["j"][:, other] * sign,
        jv=data["jv"][:, other] * sign,
        b=data["b"] @ S,
        bq=rotation(data["bq"]),
    )


def stats(x):
    x = np.asarray(x)
    return dict(
        zip(
            ("min", "p05", "median", "mean", "p95", "max"),
            map(float, [x.min(), *np.quantile(x, [0.05, 0.5]), x.mean(), np.quantile(x, 0.95), x.max()]),
        )
    )


def geometry(data, robot, region, refined=False):
    p, q, j, b, bq = (data[k] for k in ("p", "q", "j", "b", "bq"))
    endpoints, palms, feet, sole, gaps, slip, support = [], [], [], [], [], [], []
    prev = None
    additional = {
        k: []
        for k in ("frame_slip", "body_box_depth", "self_depth", "body_ground_depth", "box_bottom", "support")
    }
    for pos, quat, joints, box_pos, box_quat in zip(p, q, j, b, bq):
        robot.set(pos, quat, joints, transform(box_pos, box_quat))
        ends = [robot.pose(n) for n in ENDPOINTS]
        endpoints.append(np.array([e[:3, 3] for e in ends]) - pos)
        palms.append([np.r_[e[:3, 3], R.from_matrix(e[:3, :3]).as_quat()] for e in ends[:2]])
        clouds = [robot.points(gs[0]) for gs in robot.foot_geoms]
        feet.append([robot.pose(s + "_ankle_roll_link")[:3, 3] for s in ("left", "right")])
        sole.append([c[:, 2].min() for c in clouds])
        start_slip = len(slip)
        if prev is not None:
            for old, new in zip(prev, clouds):
                near = (old[:, 2] < 0.015) & (new[:, 2] < 0.015)
                if near.any():
                    slip.append(np.median(np.linalg.norm((new - old)[near, :2], axis=1)) * FPS)
        prev = clouds
        if refined:
            additional["frame_slip"].append(max(slip[start_slip:], default=0.0))
            body_box, body_self, body_ground = 0.0, 0.0, 0.0
            for c in robot.data.contact:
                geoms = {int(c.geom1), int(c.geom2)}
                if robot.box_geom in geoms and not geoms.intersection(robot.hand_geoms):
                    body_box = max(body_box, -float(c.dist))
                elif 0 not in geoms and robot.box_geom not in geoms:
                    body_self = max(body_self, -float(c.dist))
                elif 0 in geoms and not any(geoms.intersection(foot) for foot in robot.foot_geoms):
                    body_ground = max(body_ground, -float(c.dist))
            additional["body_box_depth"].append(body_box)
            additional["self_depth"].append(body_self)
            additional["body_ground_depth"].append(body_ground)
            additional["box_bottom"].append(
                box_pos[2] - abs(R.from_quat(box_quat).as_matrix()[2]) @ robot.box_size / 2
            )
        gap = []
        for geom in robot.hand_geoms:
            local = (robot.points(geom) - box_pos) @ R.from_quat(box_quat).as_matrix()
            face = np.sign(local[:, 1].mean())
            pt = local[np.argmin(face * local[:, 1])]
            separation = face * pt[1] - robot.box_size[1] / 2
            # An extremal vertex projecting inside the face attains the SAT
            # lower bound. Use the full convex query for all other cases.
            if separation >= 0 and (abs(pt[[0, 2]]) <= robot.box_size[[0, 2]] / 2).all():
                gap.append(separation)
            else:
                gap.append(robot.distance(geom)[0])
        gaps.append(gap)
        points = np.concatenate(clouds)
        points = points[points[:, 2] < 0.004, :2]
        before_support = len(support)
        if len(points) >= 3:
            try:
                eq = ConvexHull(points).equations
                # World subtree includes the robot and the independent box.
                com = robot.data.subtree_com[0, :2]
                support.append((eq[:, :2] @ com + eq[:, 2]).max())
            except QhullError:
                pass
        if refined:
            additional["support"].append(support[-1] if len(support) > before_support else np.nan)
    ends, palms, feet, sole, gaps = map(np.asarray, (endpoints, palms, feet, sole, gaps))
    rot = R.from_quat(q)
    inv = rot.inv().as_matrix()
    yaw = np.unwrap(rot.as_euler("xyz")[:, 2])
    rotation = (R.from_euler("z", -yaw) * rot).as_matrix()
    # Same 54 columns as V3. Recompute endpoints from the actual training URDF.
    box_rel = np.einsum("nij,nj->ni", inv, b - p)
    if np.any(np.linalg.norm(box_rel[:, :2], axis=-1) > 0.7):
        raise ValueError("Distant box would require the inherited AMP distance mask")
    height = -ends[:, 2:4, 2].min(1)
    pose = np.column_stack(
        (
            height,
            j,
            (ends @ inv.transpose(0, 2, 1)).reshape(len(p), 15),
            box_rel,
            rotation[:, :, 0],
            rotation[:, :, 2],
        )
    ).astype("float32")
    assert pose.shape == (len(p), 54)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32)

    box = tensor(np.c_[b, bq])
    choice = region.handoff_half_turn(tensor(q[:1]), box[:1, 3:]).expand(len(p))
    score, errors, wrong = region.measure(
        tensor(palms), box, tensor(robot.box_size).expand(len(p), 3), choice
    )
    limits = robot.limits
    violation = np.maximum(limits[:, 0] - j, j - limits[:, 1]).max(1).clip(0)
    speed_excess = (abs(data["jv"]) - limits[:, 2]).max(1).clip(0)
    loc = (palms[:, :, :3] - b[:, None, :]) @ R.from_quat(bq).as_matrix()
    return dict(
        **{k: np.asarray(v) for k, v in additional.items()},
        speed_ratio=np.max(abs(data["jv"]) / limits[:, 2], axis=1),
        wrong=wrong.numpy(),
        pose=pose,
        ends=ends,
        sole=sole,
        feet=feet,
        yaw=yaw,
        local_palms=loc,
        gap=gaps,
        score=score.numpy(),
        violation=violation,
        speed_excess=speed_excess,
        report=dict(
            amp_height=stats(height),
            pelvis_height=stats(p[:, 2]),
            vertical_velocity=stats(derivative(p[:, 2])),
            height_variation_m=float(np.ptp(p[:, 2])),
            heading_change_rad=float(yaw[-1] - yaw[0]),
            upright_heading_derivative_minus_world_omega_z=stats(derivative(yaw) - angular_velocity(q)[:, 2]),
            sole_clearance_lr=[stats(c) for c in sole.T],
            stance_slip=stats(slip) if slip else None,
            box_translation_pelvis_m=[stats(c) for c in box_rel.T],
            box_orientation_pelvis_rotvec_rad=[stats(c) for c in (rot.inv() * R.from_quat(bq)).as_rotvec().T],
            hand_mesh_signed_gap_lr=[stats(c) for c in gaps.T],
            soft_grasp=stats(score.numpy()),
            soft_region_error_lr=[stats(c) for c in errors.numpy().T],
            wrong_face_fraction_lr=wrong.float().mean(0).tolist(),
            joint_limit_excess_rad=stats(violation),
            joint_speed_excess_rad_s=stats(speed_excess),
            support_signed_outside_m=stats(support) if support else None,
        ),
    )


def classify(data, g, cfg):
    p = data["p"]
    _, velocity = heading_stats(p, data["q"])
    start = np.arange(len(p) - int(np.ceil(SPAN)))
    mid = start + SPAN / 2
    radius = cfg["expert"]["context_s"] * FPS / 2
    # Truncated symmetric context at boundaries. Fit a line to unwrapped heading
    # to reduce periodic pelvis sway; require both half-context slopes for turns.
    x = cfg["expert"]
    labels, rows = [], []
    for i, center in zip(start, mid):
        a, b = max(0, int(np.ceil(center - radius))), min(len(p), int(center + radius) + 1)
        t = np.arange(a, b) / FPS
        heading = g["yaw"][a:b]
        slope = lambda tt, yy: np.dot(tt - tt.mean(), yy - yy.mean()) / np.sum((tt - tt.mean()) ** 2)
        rate = slope(t, heading)
        half = len(t) // 2
        sub = [slope(t[:half], heading[:half]), slope(t[half:], heading[half:])]
        vx, vy = velocity[a:b, :2].mean(0)
        # Sustained turning must also bend the ground trajectory. Ordinary
        # left/right pelvis sway while progressing along a line is ambiguous.
        xy = p[a:b, :2]
        v1 = xy[half] - xy[0]
        v2 = xy[-1] - xy[half]
        course_rate = np.arctan2(v1[0] * v2[1] - v1[1] * v2[0], np.dot(v1, v2)) / ((b - a - 1) / FPS / 2)
        z = p[i : i + int(np.ceil(SPAN)) + 1, 2]
        edges = cfg["height_edges"]
        bins = np.searchsorted(edges[1:-1], z, side="right")
        pool = -1
        straight = abs(rate) <= x["straight_yaw_max"]
        if np.hypot(vx, vy) <= x["static_speed"] and straight:
            if bins.min() == bins.max() and z.min() >= edges[0] - 1e-6 and z.max() <= edges[-1] + 1e-6:
                pool = int(bins[0])
        elif abs(vy) <= x["lateral_max"]:
            if straight and vx >= x["min_speed"]:
                pool = 3 if vx >= cfg["forward_boundary"] else 4
            elif straight and vx <= -x["min_speed"]:
                pool = 5
            elif (
                vx >= cfg["forward_boundary"]
                and abs(rate) >= x["turn_yaw_min"]
                and min(np.sign(rate) * np.array(sub)) > 0
                and np.sign(rate) * course_rate >= x["turn_yaw_min"]
            ):
                pool = 6 if rate > 0 else 7
        rows.append((vx, vy, rate, z.mean(), g["score"][i : i + 12].mean()))
        labels.append(pool)
    return np.array(labels), np.array(rows)


def compare(original, mirrored, twice, a, b):
    errors = {}

    def check(name, residual, tolerance):
        delta = abs(np.asarray(residual))
        errors[name] = dict(max=float(delta.max()), mean=float(delta.mean()))
        if delta.max() > tolerance:
            raise ValueError(f"{name}: {delta.max()} exceeds {tolerance}")

    for k in original:
        d = (
            twice[k] - original[k]
            if k not in ("q", "bq")
            else (R.from_quat(twice[k]) * R.from_quat(original[k]).inv()).magnitude()
        )
        check("twice_" + k, d, 1e-6)
    check("foot_fk_m", a["feet"][:, ::-1] @ S - b["feet"], 2e-5)
    check("palm_box_local_m", a["local_palms"][:, ::-1] @ S - b["local_palms"], 2e-5)
    check("hands_feet_endpoints_m", a["ends"][:, SWAP[:4]] @ S - b["ends"][:, :4], 2e-5)
    # mid360_joint is +30 micrometres off the sagittal plane in the URDF.
    head_displacement = np.linalg.norm(a["ends"][:, 4] @ S - b["ends"][:, 4], axis=1)
    check("head_offset_residual_m", head_displacement - 2 * 0.00003, 2e-6)
    check("height", original["p"][:, 2] - mirrored["p"][:, 2], 1e-7)
    va = heading_stats(original["p"], original["q"])[1]
    vb = heading_stats(mirrored["p"], mirrored["q"])[1]
    check("vx_vy_heading_rate", va * [1, -1, -1] - vb, 2e-5)
    check("box_linear_velocity", derivative(original["b"]) @ S - derivative(mirrored["b"]), 1e-7)
    check("box_world_omega", angular_velocity(original["bq"]) @ (-S) - angular_velocity(mirrored["bq"]), 1e-7)
    check("world_omega", angular_velocity(original["q"]) @ (-S) - angular_velocity(mirrored["q"]), 1e-5)
    return errors


def figures(path, pair, metrics, labels, rows):
    fig, axes = plt.subplots(4, 2, figsize=(10, 8), sharex=True, constrained_layout=True)
    for col, (d, g, lab, row) in enumerate(zip(pair, metrics, labels, rows)):
        t = np.arange(len(d["p"])) / FPS
        w = (np.arange(len(lab)) + SPAN / 2) / FPS
        for i, key in enumerate(("vx", "vy", "yaw rate")):
            axes[0, col].plot(w, row[:, i], label=key)
        axes[0, col].set_title("Mirrored" if col else "Original")
        axes[1, col].plot(t, d["p"][:, 2], label="pelvis z (m)")
        axes[1, col].plot(t, g["yaw"] - g["yaw"][0], label="heading (rad)")
        axes[2, col].plot(t, g["sole"][:, 0], label="left sole z (m)")
        axes[2, col].plot(t, g["sole"][:, 1], label="right sole z (m)")
        axes[3, col].step(w, lab, where="mid")
        axes[3, col].set(yticks=range(-1, 8), yticklabels=("ambiguous",) + POOLS, xlabel="time (s)")
        for ax in axes[:3, col]:
            ax.legend(fontsize=7)
    fig.suptitle(path.stem)
    fig.savefig(DEST / (path.stem + ".png"), dpi=95)
    plt.close(fig)


def build():
    cfg = yaml.safe_load(CONFIG.read_text())
    settings = cfg["v4"]
    refine = settings.get("refinement")
    if refine:
        import refine_pools
    audit_parts = []
    robots = {}
    prior = yaml.safe_load((MAPPING.parent / "temporal_pose_amp_v3_decoupled_grasp.yaml").read_text())
    source_hash = {e["file"]: e["sha256"] for e in sum(cfg["motions"].values(), [])}
    for entry in sum(prior["motions"].values(), []):
        if source_hash.get(entry["file"]) != entry["sha256"]:
            raise ValueError("Historical reference differs from V3: " + entry["file"])
    if refine:
        base_cfg = yaml.safe_load((MAPPING.parent / (NAME + ".yaml")).read_text())
        base_audit = (MAPPING.parent / base_cfg["v4"]["manifest"]).resolve().parent
        historical_straight = refine_pools.baseline_straight_windows(base_audit)
        for historical in sum(base_cfg["motions"].values(), []):
            if source_hash.get(historical["file"]) != historical["sha256"]:
                raise ValueError("Historical reference differs from V4: " + historical["file"])
    t = json.loads((REPORT / "grasp_template.json").read_text())
    robot = Robot(t["box_size_m"], t["box_mass_kg"])
    legacy_robot = Robot()  # Original HOLD probe uses the nominal .30 x .30 x .25 box.
    region = SoftGraspRegion("cpu")
    other, sign = joint_mapping()
    frames, indices, rows, clips, sources = [], [], [], [], []
    DEST.mkdir(parents=True, exist_ok=True)
    trajectories = {}
    offset = 0
    for source, entry in enumerate(sum(cfg["motions"].values(), [])):
        path = DATA / entry["file"]
        if sha(path) != entry["sha256"]:
            raise ValueError(str(path))
        meta = (
            json.loads(path.with_suffix(".json").read_text()) if entry["source_kind"] == "generated" else {}
        )
        d = canonical(path)
        if refine:
            refine_pools.validate_pose(d)
            if meta and (
                meta["joint_names"] != list(NAMES)
                or meta["fps"] != FPS
                or sha(path.with_suffix(".json")) != entry["metadata_sha256"]
            ):
                raise ValueError(f"Unverified joint mapping, metadata identity or frame rate: {path}")
        pair = [d, mirror(d, other, sign)]
        probe_robot = legacy_robot if entry["source_kind"] == "legacy" else robot
        if refine and "box_size_m" in meta:
            key = (tuple(meta["box_size_m"]), meta["box_mass_kg"])
            if key not in robots:
                robots[key] = Robot(*key)
            probe_robot = robots[key]
        metrics = [geometry(v, probe_robot, region, refined=bool(refine)) for v in pair]
        errors = compare(*pair, mirror(pair[1], other, sign), *metrics)
        if refine:
            labels, values, courses, stride_hz = zip(
                *(
                    refine_pools.classify(v, g, settings, heading_stats(v["p"], v["q"])[1])
                    for v, g in zip(pair, metrics)
                )
            )
        else:
            labels, values = zip(*(classify(v, g, settings) for v, g in zip(pair, metrics)))
        np.testing.assert_array_equal(np.choose(labels[0] + 1, [-1, 0, 1, 2, 3, 4, 5, 7, 6]), labels[1])
        # Pair acceptance. A joint-limit failure or loss of calibrated grasp in
        # either partner excludes that window from both sampling distributions.
        bad = np.logical_or.reduce(
            [
                (g["violation"] > 1e-6)
                | (g["speed_excess"] > 1e-5)
                | (g["gap"] > 0.004).any(1)
                | (g["gap"] < -0.003).any(1)
                | (g["score"] < 0.5)
                for g in metrics
            ]
        )
        bad_window = np.lib.stride_tricks.sliding_window_view(bad, 12).any(1)
        if refine and entry["file"] in historical_straight:
            for side, (lab, row, course) in enumerate(zip(labels, values, courses)):
                prior_label = historical_straight[entry["file"]][side]
                _, prior_motion = classify(pair[side], metrics[side], base_cfg["v4"])
                refine_pools.keep_straight_support(
                    lab, row, course, prior_label, prior_motion, settings, pair[side]["p"]
                )
            np.testing.assert_array_equal(np.choose(labels[0] + 1, [-1, 0, 1, 2, 3, 4, 5, 7, 6]), labels[1])
        kinematic_counts = np.bincount(labels[0] + 1, minlength=9).tolist()
        screening = {}
        if refine:
            tier, strict, reasons = refine_pools.pair_quality(metrics, refine)
            np.testing.assert_array_equal(strict, ~bad_window)
            allow = [POOLS.index(k) for k in entry.get("eligible_pools", POOLS)]
            scoped = [np.isin(lab, allow) for lab in labels]
            if not np.array_equal(scoped[0], scoped[1]):
                raise ValueError("Source scope must preserve reflected eligibility")
            classified = labels[0] >= 0
            screening = dict(
                classified=int(classified.sum()),
                in_scope=int(scoped[0].sum()),
                strict_geometry_classified=int((classified & strict).sum()),
                strict_geometry_in_scope=int((scoped[0] & strict).sum()),
                refined_in_scope=int((scoped[0] & (tier > 0)).sum()),
                hard_rejected_any_motion=int((tier == 0).sum()),
                eligible_by_tier={
                    name: int((scoped[0] & (tier == j)).sum())
                    for j, name in enumerate(refine_pools.TIERS)
                    if j
                },
                hard_rejection_reasons={k: int(v.sum()) for k, v in reasons.items()},
                stride_hz=stride_hz[0],
                **refine_pools.provenance(entry, meta),
            )
            bad_window = (tier == 0) | ~scoped[0]
        for label in labels:
            label[bad_window] = -1
        if not refine:
            figures(path, pair, metrics, labels, values)
        elif path.parent.name == "carry_reference_v4_refined":
            refine_pools.plot_timeline(DEST, path.stem, pair, metrics, labels, values, courses, tier)
        original = load(path)
        sources.append(
            dict(
                **entry,
                **({"screening": screening, **refine_pools.provenance(entry, meta)} if refine else {}),
                geometry_box_size_m=probe_robot.box_size.tolist(),
                box_size_source=(
                    "historical nominal probe assumption"
                    if entry["source_kind"] == "legacy"
                    else ("source metadata" if refine and "box_size_m" in meta else "measured template")
                ),
                original_capture_fps=meta.get("source_fps"),
                frames=len(d["p"]),
                fps=FPS,
                duration_s=(len(d["p"]) - 1) / FPS,
                windows=len(labels[0]),
                before_grasp_filter_counts=kinematic_counts,
                geometry_excluded=int((tier == 0).sum() if refine else bad_window.sum()),
                mirror_errors=errors,
                stored_minus_fk_amp_height=stats(original["base_height"] - metrics[0]["pose"][:, 0]),
                stored_minus_fk_endpoint_m=stats(
                    np.linalg.norm(original["link_position"][:, :5] - metrics[0]["ends"], axis=2)
                ),
                primary_label=entry["sampling_category"],
                original=metrics[0]["report"],
                mirrored=metrics[1]["report"],
                physics_status=entry.get("physics", "unverified_recording"),
            )
        )
        for mirrored, (g, lab, row) in enumerate(zip(metrics, labels, values)):
            starts = np.arange(len(lab))
            indices.extend(
                zip(np.full_like(starts, source), np.full_like(starts, mirrored), starts + offset, lab)
            )
            rows.extend(row)
            if refine:
                phase = refine_pools.height_phases(pair[mirrored]["p"][:, 2], g["pose"], refine)
                details = refine_pools.window_telemetry(g, tier, strict, phase, courses[mirrored])
                audit_parts.append(details)
                screening["box_mass_kg"] = float(probe_robot.model.body("reference_box").mass[0])
            frames.append(g["pose"])
            prefix = path.stem + ("_mirror" if mirrored else "_original")
            velocity_stats, measured = heading_stats(pair[mirrored]["p"], pair[mirrored]["q"])
            g["report"]["heading_frame_motion"] = velocity_stats
            g["report"]["foot_xyz_excursion_lr_m"] = np.ptp(g["feet"], axis=0).tolist()
            trajectories[prefix + "_frames"] = np.column_stack(
                (
                    measured,
                    g["yaw"],
                    pair[mirrored]["p"][:, 2],
                    g["pose"][:, 0],
                    g["feet"].reshape(len(measured), 6),
                    g["sole"],
                    g["gap"],
                )
            ).astype("float32")
            window_columns = (lab, row, details) if refine else (lab, row)
            trajectories[prefix + "_windows"] = np.column_stack(window_columns).astype("float32")
            clips.append((source, mirrored, offset, len(g["pose"])))
            offset += len(g["pose"])
        print(path.name, np.bincount(labels[0] + 1, minlength=9), flush=True)
    index = np.asarray(indices, dtype=np.int32)
    values = np.array(rows)
    pools = {}
    if refine:
        audit_values = np.concatenate(audit_parts)
    weights = np.zeros(len(index))
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for pool, name in enumerate(POOLS):
        mask = index[:, 3] == pool
        if not mask.any():
            raise ValueError("Empty required expert pool " + name)
        src, mirror_id, start, _ = index[mask].T
        # A source's mass is proportional to its weight times its compatible
        # fraction, divided by two for each partner. Normalize inside each pool.
        mass = np.array([sources[i]["weight"] / (2 * sources[i]["windows"]) for i in src])
        if refine:
            obs = audit_values[mask]
            mass = refine_pools.pool_mass(
                pool, index[mask], values[mask], sources, obs[:, 0].astype(int), obs[:, 2].astype(int), refine
            )
        elif pool in (6, 7):
            # Equal original/mirror mass inside either turn pool, preserving
            # identical probabilities for sign-reflected rows across the pair.
            for side in (0, 1):
                side_mask = mirror_id == side
                if not side_mask.any():
                    raise ValueError("Turn pool needs both physical directions: " + name)
                mass[side_mask] *= 0.5 / mass[side_mask].sum()
        if refine and pool == 7:
            # A matched right window inherits the exact binary probability of its
            # opposite left window, even if summing CDF masses in a different order.
            weights[mask] = refine_pools.reflected_mass(index, weights, clips)
        else:
            weights[mask] = mass / mass.sum()
        v = values[mask]
        weighted_means = np.average(v, axis=0, weights=weights[mask])
        duration = 0.0
        for i in np.unique(src):
            for side in (0, 1):
                coord = start[(src == i) & (mirror_id == side)]
                if len(coord):
                    duration += (SPAN + np.minimum(np.diff(coord), SPAN).sum()) / FPS
        pools[name] = dict(
            covered_clip_time_s=float(duration),
            sampling_weighted_means=dict(
                zip(("vx", "vy", "yaw", "pelvis_height", "soft_grasp"), weighted_means)
            ),
            windows=int(mask.sum()),
            original_windows=int((mirror_id == 0).sum()),
            mirrored_windows=int(mirror_id.sum()),
            original_clips=int(len(set(src[mirror_id == 0]))),
            mirrored_clips=int(len(set(src[mirror_id == 1]))),
            start_time_measure_s=float(mask.sum() / FPS),
            conditional_source_probabilities={
                sources[i]["file"]: [
                    float(weights[mask][(src == i) & (mirror_id == j)].sum()) for j in (0, 1)
                ]
                for i in np.unique(src)
            },
            distributions={
                k: stats(col) for k, col in zip(("vx", "vy", "yaw", "pelvis_height", "soft_grasp"), v.T)
            },
        )
        axes_to_target = {
            3: ("vx", 0, 0.4, 1.2),
            4: ("vx", 0, 0.1, 0.4),
            5: ("vx", 0, -0.6, -0.1),
            6: ("yaw", 2, 0.1, 0.7),
            7: ("yaw", 2, -0.7, -0.1),
        }
        if pool < 3:
            key, col = "height", 3
            low, high = settings["height_edges"][pool : pool + 2]
        else:
            key, col, low, high = axes_to_target[pool]
        edges = np.linspace(low, high, 9)
        # Match the accepted float32 endpoint tolerance. A recorded low hold
        # differs from the exact configured lower bound by 2.4e-8 m.
        histogram_values = v[:, col].copy()
        if pool < 3:
            histogram_values = np.clip(histogram_values, low, high)
        coverage = {
            "axis": key,
            "edges": edges.tolist(),
            "conditional_mass": np.histogram(histogram_values, edges, weights=weights[mask])[0].tolist(),
        }
        if pool >= 6:
            coverage["vx_yaw_conditional_mass"] = np.histogram2d(
                v[:, 0], v[:, 2], bins=(np.linspace(0.4, 1.0, 7), edges), weights=weights[mask]
            )[0].tolist()
        pools[name]["scheduler_range_coverage"] = coverage
        ax = axes.flat[pool]
        ax.hist2d(
            v[:, 0],
            v[:, 2],
            bins=(22, 22),
            range=((-0.8, 1.3), (-2.6, 2.6)),
            weights=weights[mask],
            cmap="Blues",
        )
        ax.set(title=name, xlabel="heading vx (m/s)", ylabel="signed yaw (rad/s)")
    fig.savefig(DEST / "coverage.png", dpi=110)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3), constrained_layout=True)
    for ax, ids, col, signs, title in zip(
        axes,
        ((6, 7), (3, 4, 5), (0, 1, 2)),
        (2, 2, 3),
        ((1, -1), (1, 1, 1), (1, 1, 1)),
        ("Sign-reflected turn yaw", "Straight yaw", "Static pelvis height"),
    ):
        for i, sign_i in zip(ids, signs):
            mask = index[:, 3] == i
            ax.hist(
                values[mask, col] * sign_i, weights=weights[mask], bins=25, histtype="step", label=POOLS[i]
            )
        ax.set_title(title)
        ax.legend(fontsize=7)
    fig.savefig(DEST / "symmetry.png", dpi=110)
    plt.close(fig)
    if refine:
        refine_pools.report_comparison(
            DEST,
            ROOT / "evaluation" / NAME / "reference_audit",
            POOLS,
            pools,
            sources,
            np.asarray(clips),
            index,
            values,
            weights,
            audit_values,
            refine,
        )
    bank = DEST / "windows.npz"
    np.savez_compressed(
        bank, frames=np.concatenate(frames), index=index, probability=weights, clips=np.array(clips)
    )
    np.savez_compressed(DEST / "trajectories.npz", **trajectories)
    write_json(
        DEST / "coverage.json",
        dict(
            frame_columns=[
                "vx",
                "vy",
                "yaw_rate",
                "unwrapped_heading",
                "pelvis_z",
                "amp_height",
                "left_foot_x",
                "left_foot_y",
                "left_foot_z",
                "right_foot_x",
                "right_foot_y",
                "right_foot_z",
                "left_sole_z",
                "right_sole_z",
                "left_hand_gap",
                "right_hand_gap",
            ],
            window_columns=["pool", "vx", "vy", "yaw_rate", "pelvis_z", "soft_grasp"]
            + (refine_pools.TELEMETRY if refine else []),
            scheduler_target_mass=dict(
                hold=0.15, height=0.15, forward=0.15, slow=0.10, backward=0.20, left=0.125, right=0.125
            ),
            pools=pools,
            ambiguous_windows=int((index[:, 3] < 0).sum()),
            sources=sources,
        ),
    )
    write_json(
        DEST / "manifest.json",
        dict(
            **({"parent_manifest_sha256": sha(base_audit / "manifest.json")} if refine else {}),
            config_sha256=sha(CONFIG),
            urdf_sha256=sha(URDF),
            mapping_sha256=sha(MAPPING),
            template_sha256=sha(REPORT / "grasp_template.json"),
            bank_sha256=sha(bank),
            bank=bank.name,
            joint_partner=other,
            joint_sign=sign.tolist(),
            reflection=S.tolist(),
            pools=POOLS,
            conditions=settings,
            sources=[
                {
                    k: v
                    for k, v in e.items()
                    if k
                    in (
                        "file",
                        "sha256",
                        "source_kind",
                        "metadata_file",
                        "metadata_sha256",
                        "frames",
                        "windows",
                        "weight",
                    )
                }
                for e in sources
            ],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    from pathlib import Path

    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--replay", metavar="SOURCE_BASENAME")
    parser.add_argument("--video-dir", default="/tmp/physhsi_v4_replay")
    args = parser.parse_args()
    CONFIG = args.config.resolve()
    manifest = yaml.safe_load(CONFIG.read_text())["v4"]["manifest"]
    DEST = args.output_dir or (CONFIG.parent / manifest).resolve().parent
    if not args.replay:
        build()
    else:
        from visualize import render
        import tempfile

        entries = sum(yaml.safe_load(CONFIG.read_text())["motions"].values(), [])
        path = next(DATA / e["file"] for e in entries if Path(e["file"]).stem == Path(args.replay).stem)
        original = canonical(path)
        template = json.loads((REPORT / "grasp_template.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            for suffix, data in (("original", original), ("mirrored", mirror(original, *joint_mapping()))):
                target = Path(tmp) / (path.stem + "_" + suffix + ".pt")
                fields = dict(
                    base_position=data["p"],
                    base_quat=data["q"],
                    joint_position=data["j"],
                    box_pos_local=data["b"] - data["p"],
                    box_quat=data["bq"],
                )
                torch.save({k: torch.from_numpy(v) for k, v in fields.items()}, target)
                write_json(target.with_suffix(".json"), dict(kinematics="FK", physics="unvalidated"))
                if path.parent.name in ("hold_synthetic", "carryWith"):
                    template = dict(template, box_size_m=[0.3, 0.3, 0.25], box_mass_kg=1.125)
                elif path.with_suffix(".json").is_file():
                    meta = json.loads(path.with_suffix(".json").read_text())
                    if "box_size_m" in meta:
                        template = dict(
                            template, box_size_m=meta["box_size_m"], box_mass_kg=meta["box_mass_kg"]
                        )
                render(target, template, Path(args.video_dir))
