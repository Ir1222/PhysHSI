"""Offline window selection and conditional sampling for the V4 reference refinement."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import find_peaks


TURN_BANDS = ("gentle", "moderate", "normal", "sharp")
HEIGHT_PHASES = ("repeated_hold", "variable_hold", "lowering", "raising")
TIERS = ("rejected", "usable", "good", "high")
N_BRACKETS = 12
FPS = 60
SPAN = 10.8


def default_refinement():
    """Serialized in the refined YAML and hence in each checkpoint's manifest."""
    return dict(
        min_context_s=0.95,
        straight_course_max=0.16,
        turn_course_min=0.075,
        course_to_yaw_ratio=[0.35, 2.8],
        min_turn_run_s=0.30,
        max_turn_vx=1.0,
        turn_band_edges=[0.1, 0.25, 0.5, 0.7],
        turn_mass=[0.25, 0.35, 0.30, 0.10],
        static_phase_mass=[0.10, 0.30, 0.30, 0.30],
        changing_height_speed_m_s=0.007,
        min_height_excursion_m=0.0035,
        repeated_joint_excursion_rad=0.0005,
        source_saturation_s=0.55,
        turn_target_supported_families=1.5,
        slow_line_rms_m=0.018,
        tier_weights=[0.0, 0.35, 0.7, 1.0],
        hard=dict(
            gap_max_m=0.025,
            gap_p95_m=0.015,
            overlap_max_m=0.012,
            overlap_p95_m=0.006,
            joint_excess_rad=0.02,
            joint_speed_ratio=1.25,
            body_box_penetration_m=0.010,
            self_penetration_m=0.025,
            ground_penetration_m=0.045,
            body_ground_penetration_m=0.010,
            box_ground_penetration_m=0.005,
            median_grasp_score=0.10,
        ),
        good=dict(
            hand_gap_m=0.010,
            hand_overlap_m=0.005,
            bad_frame_fraction=0.17,
            median_grasp_score=0.35,
            sole_depth_m=0.012,
            slip_m_s=0.35,
        ),
        high=dict(sole_depth_m=0.005, slip_m_s=0.15),
    )


def validate_pose(data):
    for name, a in data.items():
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite reference field {name}")
    for name in ("q", "bq"):
        if np.max(abs(np.linalg.norm(data[name], axis=1) - 1)) > 1e-4:
            raise ValueError(f"Invalid unit xyzw quaternion in {name}")
    if len(data["p"]) < N_BRACKETS:
        raise ValueError("A clip must contain a complete temporal window")


def estimate_stride_hz(feet, heading):
    """Peak spacing of left-minus-right ankle displacement in the heading frame."""
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    delta = np.sum((feet[:, 0, :2] - feet[:, 1, :2]) * forward, axis=1)
    intervals = []
    for sign in (-1, 1):
        peaks = find_peaks(sign * delta, distance=int(0.48 * FPS), prominence=0.08)[0]
        intervals.extend(np.diff(peaks) / FPS)
    intervals = [x for x in intervals if 0.55 <= x <= 1.85]
    return 1.0 / np.median(intervals) if len(intervals) >= 1 else None


def fit_context(t, heading, xy, stride_hz):
    """Fit local heading rate and signed path curvature at the context midpoint.

    Regression separates left/right stride oscillation where a stride frequency can
    be measured. The rate is the XY course derivative (vx*ay-vy*ax)/speed².
    """
    t = t - t.mean()
    linear = np.column_stack((np.ones(len(t)), t))
    curve = np.column_stack((linear, 0.5 * t**2))
    if stride_hz is not None and np.ptp(t) * stride_hz >= 0.9:
        phase = 2 * np.pi * stride_hz * t
        harmonic = np.column_stack((np.sin(phase), np.cos(phase)))
        linear = np.column_stack((linear, harmonic))
        curve = np.column_stack((curve, harmonic))
    yaw = np.linalg.lstsq(linear, heading - heading[0], rcond=None)[0][1]
    _, v, a = np.linalg.lstsq(curve, xy - xy[0], rcond=None)[0][:3]
    speed_sq = np.dot(v, v)
    course = (v[0] * a[1] - v[1] * a[0]) / speed_sq if speed_sq > 0.05**2 else 0.0
    return yaw, course


def classify(data, geometry, settings, velocity):
    cfg = settings["refinement"]
    e = settings["expert"]
    p = data["p"]
    count = len(p) - N_BRACKETS + 1
    starts = np.arange(count)
    stride_hz = estimate_stride_hz(geometry["feet"], geometry["yaw"])
    radius = e["context_s"] * FPS / 2
    rows = []
    labels = np.full(count, -1, dtype=int)
    course = np.zeros(count)
    for i, center in enumerate(starts + SPAN / 2):
        a, b = max(0, int(np.ceil(center - radius))), min(len(p), int(center + radius) + 1)
        t = np.arange(a, b) / FPS
        yaw, course[i] = fit_context(t, geometry["yaw"][a:b], p[a:b, :2], stride_hz)
        vx, vy = velocity[a:b, :2].mean(axis=0)
        z = p[i : i + N_BRACKETS, 2]
        edges = settings["height_edges"]
        bins = np.searchsorted(edges[1:-1], z, side="right")
        if np.hypot(vx, vy) <= e["static_speed"] and abs(yaw) <= e["straight_yaw_max"]:
            if bins.min() == bins.max() and z.min() >= edges[0] - 1e-6 and z.max() <= edges[-1] + 1e-6:
                labels[i] = int(bins[0])
        elif abs(vy) <= e["lateral_max"] and np.ptp(t) >= cfg["min_context_s"]:
            # At slow speeds a small lateral sway makes course direction noisy.
            # The permitted cross-track acceleration scales with forward speed.
            straight_course = abs(course[i]) <= cfg["straight_course_max"] * max(1.0, 0.4 / max(abs(vx), 0.1))
            if abs(yaw) <= e["straight_yaw_max"] and straight_course:
                if vx >= settings["forward_boundary"]:
                    labels[i] = 3
                elif vx >= e["min_speed"]:
                    labels[i] = 4
                elif vx <= -e["min_speed"]:
                    labels[i] = 5
            elif (
                settings["forward_boundary"] <= vx <= cfg["max_turn_vx"]
                and abs(yaw) >= e["turn_yaw_min"]
                and np.sign(yaw) * course[i] >= cfg["turn_course_min"]
                and cfg["course_to_yaw_ratio"][0] <= course[i] / yaw <= cfg["course_to_yaw_ratio"][1]
            ):
                labels[i] = 6 if yaw > 0 else 7
        rows.append((vx, vy, yaw, z.mean(), geometry["score"][i : i + N_BRACKETS].mean()))
    for k in (6, 7):
        edges = np.flatnonzero(np.diff(np.r_[False, labels == k, False])).reshape(-1, 2)
        for a, b in edges:
            if b - a < np.ceil(cfg["min_turn_run_s"] * FPS):
                labels[a:b] = -1
    return labels, np.asarray(rows), course, stride_hz


def height_phases(pelvis_z, pose, cfg):
    """Require net vertical motion over 0.5 s and directional consistency."""
    phases = []
    for i, joints in enumerate(sliding_window_view(pose[:, 1:30], N_BRACKETS, axis=0)):
        z = pelvis_z[max(0, i - 9) : min(len(pelvis_z), i + N_BRACKETS + 9)]
        delta = z[-1] - z[0]
        path = np.abs(np.diff(z)).sum()
        speed = delta * FPS / (len(z) - 1)
        if (
            abs(speed) >= cfg["changing_height_speed_m_s"]
            and abs(delta) >= cfg["min_height_excursion_m"]
            and abs(delta) >= 0.65 * path
        ):
            phases.append(2 if speed < 0 else 3)
        elif np.ptp(joints, axis=1).max() <= cfg["repeated_joint_excursion_rad"] and np.ptp(z) <= 0.0002:
            phases.append(0)
        else:
            phases.append(1)
    return np.asarray(phases)


def pair_quality(pair, cfg):
    """Evaluate both mirrors using the worst partner's geometry at each exposure."""
    q = cfg["hard"]
    good = cfg["good"]
    high = cfg["high"]

    def windows(name, reduce=np.max):
        merged = np.concatenate([g[name].reshape(len(g[name]), -1) for g in pair], axis=1)
        return sliding_window_view(reduce(merged, axis=1), N_BRACKETS)

    gap, near = windows("gap"), windows("gap", np.min)
    score = windows("score", np.min)
    joint, speed = windows("violation"), windows("speed_ratio")
    sole, slide = windows("sole", np.min), windows("frame_slip")
    strict = (
        (near.min(1) >= -0.003)
        & (gap.max(1) <= 0.004)
        & (score.min(1) >= 0.5)
        & (joint.max(1) <= 1e-6)
        & (windows("speed_excess").max(1) <= 1e-5)
    )
    reasons = dict(
        hand_separation=(gap.max(1) > q["gap_max_m"]) | (np.quantile(gap, 0.95, axis=1) > q["gap_p95_m"]),
        hand_overlap=(near.min(1) < -q["overlap_max_m"])
        | (np.quantile(near, 0.05, axis=1) < -q["overlap_p95_m"]),
        wrong_side=windows("wrong").any(1),
        incompatible_grasp=np.median(score, axis=1) < q["median_grasp_score"],
        joint_limit=joint.max(1) > q["joint_excess_rad"],
        joint_speed=speed.max(1) > q["joint_speed_ratio"],
        body_box_penetration=windows("body_box_depth").max(1) > q["body_box_penetration_m"],
        body_self_penetration=windows("self_depth").max(1) > q["self_penetration_m"],
        sole_penetration=sole.min(1) < -q["ground_penetration_m"],
        box_ground_penetration=windows("box_bottom", np.min).min(1) < -q["box_ground_penetration_m"],
        body_ground_penetration=windows("body_ground_depth").max(1) > q["body_ground_penetration_m"],
    )
    hard = np.logical_or.reduce(list(reasons.values()))
    fraction = (
        (gap > good["hand_gap_m"]) | (near < -good["hand_overlap_m"]) | (score < good["median_grasp_score"])
    ).mean(1)
    slip_p95 = np.quantile(slide, 0.95, axis=1)
    good_mask = (
        (fraction <= good["bad_frame_fraction"])
        & (np.median(score, axis=1) >= good["median_grasp_score"])
        & (sole.min(1) >= -good["sole_depth_m"])
        & (slip_p95 <= good["slip_m_s"])
    )
    high_mask = strict & (sole.min(1) >= -high["sole_depth_m"]) & (slip_p95 <= high["slip_m_s"])
    tier = np.select([hard, high_mask, good_mask], [0, 3, 2], default=1)
    return tier, strict, reasons


def turn_band(yaw, edges):
    # 0.25 belongs to moderate, 0.5 to normal and exactly 0.7 remains in range.
    a = np.abs(yaw)
    return np.where(a < edges[1], 0, np.where(a < edges[2], 1, np.where(a <= edges[3], 2, 3)))


def stratified_mass(stratum, targets, source, family, quality, saturation):
    """Target stratum mass, then independent families, clips and measured quality.

    A fragment with very few valid starts gets proportionally less mass than a
    family with at least 'saturation' starts. Quality also affects source mass.
    """
    result = np.zeros(len(source))
    for s in np.unique(stratum):
        group = np.flatnonzero(stratum == s)
        families = np.unique(family[group])
        clips, family_scores = [], []
        for name in families:
            members = group[family[group] == name]
            ids = np.unique(source[members])
            clip_scores = np.array(
                [
                    min(1.0, (source[members] == i).sum() / saturation)
                    * quality[members[source[members] == i]].mean()
                    for i in ids
                ]
            )
            clips.append((members, ids, clip_scores / clip_scores.sum()))
            family_scores.append(min(1.0, len(members) / saturation) * quality[members].mean())
        family_mass = np.array(family_scores) / np.sum(family_scores)
        for (members, ids, clip_mass), fm in zip(clips, family_mass):
            for i, cm in zip(ids, clip_mass):
                rows = members[source[members] == i]
                result[rows] = targets[s] * fm * cm * quality[rows] / quality[rows].sum()
    return result / result.sum()


def pool_mass(pool, index, values, sources, quality_tiers, phases, cfg):
    src = index[:, 0]
    quality = np.asarray(cfg["tier_weights"])[quality_tiers]
    if (quality <= 0).any():
        raise ValueError("Rejected sample entered refined sampling")
    family = np.array([sources[i]["independent_source"] for i in src])
    if pool >= 6:
        bands = turn_band(values[:, 2], cfg["turn_band_edges"])
        targets = np.asarray(cfg["turn_mass"]).copy()
        saturation = cfg["source_saturation_s"] * FPS
        # A handful of nearby starts from a single donor cannot take an entire
        # stratum quota. Missing/sparse mass is redistributed among supported bands.
        for band in range(len(targets)):
            counts = np.unique(family[bands == band], return_counts=True)[1]
            support = np.minimum(1.0, counts / saturation).sum()
            targets[band] *= min(1.0, support / cfg["turn_target_supported_families"])
        return stratified_mass(bands, targets, src, family, quality, saturation)
    if pool < 3:
        return stratified_mass(
            phases, cfg["static_phase_mass"], src, family, quality, 2 * cfg["source_saturation_s"] * FPS
        )
    mass = np.asarray([sources[i]["weight"] / (2 * sources[i]["windows"]) for i in src]) * quality
    return mass / mass.sum()


TELEMETRY = [
    "quality_tier",
    "strict_geometry_pass",
    "height_phase",
    "course_rate",
    "median_hand_gap_m",
    "p95_hand_gap_m",
    "max_hand_gap_m",
    "max_hand_overlap_m",
    "p95_stance_slip_m_s",
    "sole_min_z_m",
    "support_outside_m",
    "support_measured_fraction",
]


def window_telemetry(g, tier, strict, phase, course):
    gap = sliding_window_view(np.max(g["gap"], axis=1), N_BRACKETS)
    penetration = sliding_window_view(np.min(g["gap"], axis=1), N_BRACKETS)
    slip = sliding_window_view(g["frame_slip"], N_BRACKETS)
    sole = sliding_window_view(g["sole"].min(1), N_BRACKETS)
    support = sliding_window_view(g["support"], N_BRACKETS)
    observed = np.isfinite(support)
    worst = np.where(observed, support, -np.inf).max(1)
    # Zero is only a storage sentinel. Report distributions on rows with measured support.
    return np.column_stack(
        (
            tier,
            strict,
            phase,
            course,
            np.median(gap, axis=1),
            np.quantile(gap, 0.95, axis=1),
            gap.max(1),
            np.maximum(0, -penetration.min(1)),
            np.quantile(slip, 0.95, axis=1),
            sole.min(1),
            np.where(observed.any(1), worst, 0.0),
            observed.mean(1),
        )
    )


def weighted_summary(v, w):
    v, w = np.asarray(v), np.asarray(w)
    order = np.argsort(v, kind="stable")
    v, w = v[order], w[order]
    cdf = w.cumsum() / w.sum()
    quant = v[np.searchsorted(cdf, [0.05, 0.25, 0.5, 0.75, 0.95])]
    return dict(
        min=float(v[0]),
        p05=float(quant[0]),
        p25=float(quant[1]),
        p50=float(quant[2]),
        p75=float(quant[3]),
        p95=float(quant[4]),
        max=float(v[-1]),
        mean=float(np.average(v, weights=w)),
    )


def plot_timeline(dest, stem, pair, geom, labels, values, courses, tier):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(11, 8), constrained_layout=True)
    for m in (0, 1):
        p, g, lab, r = pair[m]["p"], geom[m], labels[m], values[m]
        t = np.arange(len(p)) / FPS
        w = (np.arange(len(lab)) + SPAN / 2) / FPS
        l = "mirror" if m else "native"
        axes[0, 0].plot(*(p[:, :2] - p[0, :2]).T, label=l)
        axes[0, 0].set_aspect("equal", adjustable="datalim")
        axes[0, 1].plot(w, r[:, 2], label=l + " yaw")
        axes[0, 1].plot(w, courses[m], "--", lw=0.8, label=l + " course")
        if not m:
            axes[1, 0].plot(w, r[:, :2], label=["vx (m/s)", "vy (m/s)"])
            axes[1, 0].plot(t, p[:, 2], label="pelvis z (m)")
            axes[1, 1].plot(t, g["sole"], label=["L clearance (m)", "R clearance (m)"])
            axes[1, 1].plot(t, g["feet"][:, 0, 0] - g["feet"][0, 0, 0], ":", label="L ankle Δx (m)")
            axes[1, 1].plot(t, g["feet"][:, 1, 0] - g["feet"][0, 1, 0], ":", label="R ankle Δx (m)")
            axes[2, 0].plot(t, 1000 * g["gap"], label=["L gap (mm)", "R gap (mm)"])
        axes[2, 1].step(w, lab, where="mid", label=l + " pool")
    axes[2, 1].step(w, tier - 6, where="mid", color="grey", label="tier − 6")
    for ax, title in zip(
        axes.flat,
        (
            "Root trajectory (m)",
            "Fitted turning rates (rad/s)",
            "Heading velocity and height",
            "Feet",
            "Hand geometry",
            "Window classification (−1 = excluded)",
        ),
    ):
        ax.set_title(title)
        ax.legend(fontsize=8)
        if ax != axes[0, 0]:
            ax.set_xlabel("Time (s)")
    fig.suptitle(stem)
    fig.savefig(dest / (stem + ".png"), dpi=105)
    plt.close(fig)


def summarize(indices, weights, row, phase, sources, clips, cfg, fields=None):
    src, side, start, _ = indices.T
    duration = 0.0
    synthesized, unverified, capture = 0.0, 0.0, {}
    # Union starts of both mirrored sides on each original physical timeline.
    for i in np.unique(src):
        coords = []
        for _, mirror, offset, _ in clips[clips[:, 0] == i]:
            coords.extend(start[(src == i) & (side == mirror)] - offset)
        ordered = np.unique(coords)
        extent = (SPAN + np.minimum(np.diff(ordered), SPAN).sum()) / FPS
        duration += extent
        donor = sources[i]
        kind = donor["reference_time_kind"]
        if kind == "capture_time":
            capture.setdefault(donor["independent_source"], []).extend(donor["donor_start_s"] + ordered / FPS)
        elif kind == "synthesized":
            synthesized += extent
        else:
            unverified += extent
    capture_time = sum(
        SPAN / FPS + np.minimum(np.diff(np.unique(t)), SPAN / FPS).sum() for t in capture.values()
    )
    pool = int(indices[0, 3])
    result = dict(
        independent_source_families=len(
            {sources[i].get("independent_source", sources[i]["file"]) for i in src}
        ),
        physical_clips=len(np.unique(src)),
        contributing_mirrored_timelines=len(np.unique(src[side == 1])),
        native_window_mass=float(weights[side == 0].sum()),
        eligible_windows=len(src),
        motion_seconds_excluding_mirrors=float(duration),
        independent_recorded_motion_s=float(capture_time),
        synthesized_reference_s=float(synthesized),
        undocumented_time_s=float(unverified),
        source_mass={sources[i]["file"]: float(weights[src == i].sum()) for i in np.unique(src)},
        source_family_mass={},
        weighted_distributions={
            k: weighted_summary(v, weights)
            for k, v in zip(("vx", "vy", "signed_yaw", "pelvis_height", "grasp_score"), row.T)
        },
    )
    for i in np.unique(src):
        family = sources[i].get("independent_source", sources[i]["file"])
        result["source_family_mass"][family] = result["source_family_mass"].get(family, 0.0) + float(
            weights[src == i].sum()
        )
    if pool >= 6:
        yaw = abs(row[:, 2])
        band = turn_band(yaw, cfg["turn_band_edges"])
        result["in_command_yaw_mass"] = float(weights[(yaw >= 0.1) & (yaw <= 0.7)].sum())
        result["in_joint_turn_command_mass"] = float(
            weights[(yaw >= 0.1) & (yaw <= 0.7) & (row[:, 0] >= 0.4) & (row[:, 0] <= 1.0)].sum()
        )
        result["absolute_yaw"] = weighted_summary(yaw, weights)
        result["turn_band_mass"] = {k: float(weights[band == i].sum()) for i, k in enumerate(TURN_BANDS)}
        result["turn_band_starts"] = {k: int((band == i).sum()) for i, k in enumerate(TURN_BANDS)}
        result["turn_band_sources"] = {
            k: [sources[j]["file"] for j in np.unique(src[band == i])] for i, k in enumerate(TURN_BANDS)
        }
    if pool < 3:
        result["height_phase_mass"] = {
            k: float(weights[phase == j].sum()) for j, k in enumerate(HEIGHT_PHASES)
        }
        result["source_physics_status"] = {
            sources[i]["file"]: sources[i]["physics_status"] for i in np.unique(src)
        }
    if fields is not None:
        result["quality_mass"] = {k: float(weights[fields[:, 0] == j].sum()) for j, k in enumerate(TIERS)}
        result["strict_geometry_mass"] = float(weights[fields[:, 1].astype(bool)].sum())
        for j in range(4, fields.shape[1]):
            mask = (
                fields[:, 11] > 0 if TELEMETRY[j] == "support_outside_m" else np.ones(len(fields), dtype=bool)
            )
            result[TELEMETRY[j]] = weighted_summary(fields[mask, j], weights[mask]) if mask.any() else None
    else:
        result["strict_geometry_mass"] = 1.0
    return result


def reflected_mass(index, weights, clips):
    offsets = {(s, m): off for s, m, off, n in clips}
    left = {(s, m, start - offsets[s, m]): w for (s, m, start, p), w in zip(index, weights) if p == 6}
    return np.asarray([left[s, 1 - m, start - offsets[s, m]] for s, m, start, p in index if p == 7])


def report_comparison(dest, old_dir, names, pools, sources, clips, index, values, weights, details, cfg):
    import json
    from common import write_json
    from common import DATA

    baseline = json.loads((old_dir / "coverage.json").read_text())
    for donor in baseline["sources"]:
        sidecar = (DATA / donor["file"]).with_suffix(".json")
        donor.update(provenance(donor, json.loads(sidecar.read_text()) if sidecar.is_file() else {}))
    next_summary, previous = {}, {}
    with np.load(old_dir / "windows.npz") as bank, np.load(old_dir / "trajectories.npz") as motion:
        old_index, old_weights, frames, old_clips = (
            bank[k] for k in ("index", "probability", "frames", "clips")
        )
        old_values, phases, old_quality = [], [], []
        by_file = {s["file"]: i for i, s in enumerate(sources)}
        for src, side, start, n in old_clips:
            from pathlib import Path

            name = Path(baseline["sources"][src]["file"]).stem + ("_mirror" if side else "_original")
            old_values.append(motion[name + "_windows"][:, 1:].astype(float))
            file_id = by_file[baseline["sources"][src]["file"]]
            old_quality.append(details[(index[:, 0] == file_id) & (index[:, 1] == side)])
            phases.append(
                height_phases(motion[name + "_frames"][:, 4].astype(float), frames[start : start + n], cfg)
            )
        old_values, phases, old_quality = np.vstack(old_values), np.concatenate(phases), np.vstack(old_quality)
        for i, name in enumerate(names):
            m = old_index[:, 3] == i
            previous[name] = summarize(
                old_index[m], old_weights[m], old_values[m], phases[m], baseline["sources"], old_clips, cfg, old_quality[m]
            )
            m = index[:, 3] == i
            next_summary[name] = summarize(
                index[m], weights[m], values[m], details[m, 2], sources, clips, cfg, details[m]
            )
            previous[name]["scheduler_range_coverage"] = baseline["pools"][name]["scheduler_range_coverage"]
            next_summary[name]["scheduler_range_coverage"] = pools[name]["scheduler_range_coverage"]
            pools[name]["refined_sampling"] = next_summary[name]
    offsets = {(s, m): off for s, m, off, n in clips}
    wleft = {(s, m, start - offsets[s, m]): w for (s, m, start, p), w in zip(index, weights) if p == 6}
    wright = {(s, 1 - m, start - offsets[s, m]): w for (s, m, start, p), w in zip(index, weights) if p == 7}
    if wleft.keys() != wright.keys():
        raise ValueError("Reflected turning windows disagree")
    error = max(abs(v - wright[k]) for k, v in wleft.items())
    if error != 0.0:
        raise ValueError(f"Reflected turning probabilities differ by {error}")
    plot_distributions(dest, previous, next_summary)
    write_json(
        dest / "before_after.json",
        dict(
            duration_definition="Union of accepted intervals on each source timeline; each reflected interval is counted once with its physical source. IK and repeated holds have no independent recorded duration.",
            parameters=cfg,
            before=previous,
            after=next_summary,
            max_reflected_turn_probability_error=float(error),
            strict_vs_refined={s["file"]: s["screening"] for s in sources},
        ),
    )


def baseline_straight_windows(audit):
    """Load the archived index so unrelated straight pools cannot gain new donors."""
    from common import sha
    import json

    meta = json.loads((audit / "manifest.json").read_text())
    path = audit / meta["bank"]
    if sha(path) != meta["bank_sha256"]:
        raise ValueError("Original V4 baseline bank no longer matches its manifest")
    result = {}
    with np.load(path) as data:
        index = data["index"]
        for src, side, off, n in data["clips"]:
            labels = index[(index[:, 0] == src) & (index[:, 1] == side), 3]
            result.setdefault(meta["sources"][src]["file"], {})[int(side)] = labels.copy()
    return result


def keep_straight_support(labels, rows, course, prior, prior_rows, settings, pelvis):
    """Retain V4's 1 s straight windows unless a sustained course contradicts them.

    Small-speed or backward gait in a short clip makes stride-frequency fitting
    uncertain. Retain the original near-zero yaw test there, and veto sustained
    curved motion with an independent fitted course and heading.
    """
    refined_turn = labels >= 6
    yaw = rows[:, 2]
    curve = (
        (np.abs(yaw) >= settings["expert"]["turn_yaw_min"])
        & (np.sign(yaw) * course >= settings["refinement"]["turn_course_min"])
        & (abs(course) >= settings["refinement"]["course_to_yaw_ratio"][0] * abs(yaw))
    )
    old_straight = (prior >= 3) & (prior <= 5)
    permissible_course = settings["refinement"]["straight_course_max"] * np.maximum(
        1.0, 0.4 / np.maximum(0.1, abs(rows[:, 0]))
    )
    close_to_line = abs(course) <= permissible_course
    slow = old_straight & (prior == 4) & ~close_to_line & (abs(yaw) <= settings["expert"]["straight_yaw_max"])
    radius = settings["expert"]["context_s"] * FPS / 2
    for i in np.flatnonzero(slow):
        center = i + SPAN / 2
        a, b = max(0, int(np.ceil(center - radius))), min(len(pelvis), int(center + radius) + 1)
        xy = pelvis[a:b, :2]
        # At 0.15 m/s a few mm of periodic pelvic sway can imply a large
        # instantaneous course rate. Check orthogonal RMS from the fitted line.
        singular = np.linalg.svd(xy - xy.mean(axis=0), compute_uv=False)
        close_to_line[i] = singular[-1] / np.sqrt(len(xy)) <= settings["refinement"]["slow_line_rms_m"]
    retained = old_straight & ~curve & ~refined_turn & close_to_line
    labels[(labels >= 3) & (labels <= 5)] = -1
    labels[retained] = prior[retained]
    rows[retained, :3] = prior_rows[retained, :3]


def provenance(entry, sidecar):
    family = entry.get("independent_source") or sidecar.get("independent_source")
    if family is None:
        family = sidecar.get("source_sha256") or entry["sha256"]
    source = str(sidecar.get("source", ""))
    interval = sidecar.get("source_frames") or []
    source_fps = sidecar.get("source_fps")
    # An IK cycle seeded from one captured frame and a constant hold both add
    # synthesized duration. Neither adds seconds of independent captured motion.
    generated = (
        (sidecar.get("group") == "height" and sidecar.get("category") != "static_recorded")
        or "hold_synthetic/" in source
        or "hold_synthetic/" in entry["file"]
        or (len(interval) == 2 and interval[1] - interval[0] <= 1)
    )
    documented = len(interval) == 2 and source_fps and source_fps > 0
    time_kind = entry.get("reference_time_kind") or sidecar.get("reference_time_kind")
    if time_kind is None:
        time_kind = (
            "synthesized"
            if generated
            else "capture_time" if documented or entry["source_kind"] == "legacy" else "unverified"
        )
    return dict(
        independent_source=str(family),
        reference_time_kind=time_kind,
        donor_start_s=float(interval[0] / source_fps) if documented else 0.0,
    )


def plot_distributions(dest, previous, current):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    ax = axes[0]
    ticks = np.arange(4)
    for shift, summary, name in [(-0.19, previous, "V4"), (0.19, current, "Refined")]:
        mass = summary["LEFT_TURN"]["turn_band_mass"]
        ax.bar(ticks + shift, [mass[k] for k in TURN_BANDS], 0.36, label=name)
    ax.set(
        xticks=ticks,
        xticklabels=["0.1–0.25", "0.25–0.5", "0.5–0.7", ">0.7"],
        xlabel="Absolute turning rate (rad/s)",
        ylabel="Conditional sampling probability",
        title="Turning (sign-reflected pairs)",
        ylim=(0, 1),
    )
    ax.legend()
    ax = axes[1]
    colors = ["#a1a1a1", "#2a7977", "#4574a5", "#d89441"]
    for col, name in enumerate(("STATIC_LOW", "STATIC_MID", "STATIC_HIGH")):
        for off, summary in enumerate((previous, current)):
            pos = col * 3 + off
            base = 0.0
            for stage, color in zip(HEIGHT_PHASES, colors):
                mass = summary[name]["height_phase_mass"][stage]
                ax.bar(
                    pos,
                    mass,
                    0.83,
                    bottom=base,
                    color=color,
                    label=stage.replace("_", " ") if pos == 0 else None,
                )
                base += mass
    ax.set(
        xticks=[0.5, 3.5, 6.5],
        xticklabels=["Low", "Mid", "High"],
        ylabel="Conditional sampling probability",
        xlabel="Left bar V4, right bar refined",
        title="Static-height pools",
        ylim=(0, 1),
    )
    ax.legend(fontsize=8, loc="upper right")
    fig.savefig(dest / "refined_distributions.png", dpi=135)
    plt.close(fig)
