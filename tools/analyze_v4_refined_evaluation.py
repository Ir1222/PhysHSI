"""Summarize the three completed V4 sweeps and render the model_10000 report figures."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legged_gym/legged_gym/scripts"))
from summarize_velocity_sweep import aggregate_case

REFINED = "temporal_pose_amp_v4_reference_refined"
ACCEPT = ROOT / "experiments/temporal_pose_amp_v4_command_aware/acceptance/v4"
MODES = (
    "hold",
    "height",
    "forward",
    "slow",
    "backward",
    "left",
    "right",
    "brake",
    "restore",
    "velocity_ramp",
    "ood",
)
PROGRAMS = ("F-H-L-M-F", "F-Lt-Rt", "F-Rt-Lt", "F-L-M-F")
AXES = ("vx", "vy", "wz", "height")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scan_commands(path, suite, seed, case, dt, settle, bounds):
    """Continuous identical targets. A HEIGHT request that fails during braking still counts."""
    segments = []
    last_key = None
    ready_since = None
    previous_height = None
    lowering_speed = None
    terminal_stage = None
    terminal_mode = None
    last_step = -1
    with path.open() as stream:
        for row in csv.DictReader(stream):
            step = int(row["step"])
            if step != last_step + 1:
                raise ValueError(f"Nonconsecutive steps: {path}")
            last_step = step
            if row["executed_phase"] != "1":
                continue
            terminal_mode = MODES[int(row["command_mode"])]
            if suite == "sequence":
                terminal_stage = int(row["sequence_stage"])
            if float(row["student_time"]) <= float(row["student_initial_stand_duration"]) + 1e-6:
                continue
            target_mode = MODES[int(row["target_mode"])]
            vx, _, yaw = json.loads(row["target_command"])
            h = float(row["target_height"])
            applied = float(row["executed_height"])
            active = row["height_command_active"] == "True"
            key = (target_mode, vx, yaw, h)
            if key != last_key:
                segment = dict(
                    seed=seed,
                    case=case,
                    mode=target_mode,
                    vx=vx,
                    yaw=yaw,
                    height=h,
                    steps=0,
                    active_steps=0,
                    reached=False,
                    steady_steps=0,
                    steady_squared_height_error_m2=0.0,
                )
                segments.append(segment)
                last_key, ready_since, previous_height = key, None, None
            segment["steps"] += 1
            if active and target_mode == "height":
                segment["active_steps"] += 1
                at_height = abs(applied - h) <= 1e-5
                if at_height:
                    segment["reached"] = True
                    if ready_since is None:
                        ready_since = step
                    if (step - ready_since) * dt >= settle - 1e-6:
                        segment["steady_steps"] += 1
                        segment["steady_squared_height_error_m2"] += (
                            float(row["pelvis_ground_height"]) - applied
                        ) ** 2
                else:
                    ready_since = None
                if (
                    suite == "sequence"
                    and lowering_speed is None
                    and abs(h - bounds[0]) < 1e-5
                    and previous_height is not None
                    and applied < previous_height - 1e-6
                ):
                    lowering_speed = float(
                        np.linalg.norm(json.loads(row["student/measured_velocity_yaw"]))
                    )
            else:
                ready_since = None
            previous_height = applied if active else None
    return segments, terminal_mode, terminal_stage, lowering_speed


def suite_data(folder, suite, policy, baseline_manifest=None):
    mf = folder / "manifest.json"
    m = read(mf)
    digest = sha(mf)
    if m["mode"] != suite or not m.get("command_aware_cases"):
        raise ValueError(f"Unexpected suite in {mf}")
    if baseline_manifest is not None:
        for k in ("teacher_checkpoint_sha256", "cases", "episode_length_s", "settle_seconds"):
            if m[k] != baseline_manifest[k]:
                raise ValueError(f"V3/V4 {k} differs")
        if not set(m["seeds"]).issubset(baseline_manifest["seeds"]):
            raise ValueError("V3 baseline needs common evaluation seeds")
    cases = m["cases"]
    trials, mixed_segments, summaries = [], [], []
    for seed in m["seeds"]:
        d = folder / f"seed_{seed}"
        complete = read(d / "complete.json")
        if complete["cases"] != len(cases) or complete["manifest_sha256"] != digest:
            raise ValueError(f"Incomplete or stale evaluation: {d}")
        finished = (
            read(d / "sequence_completion.json")["completed_by_env"] if suite == "sequence" else []
        )
        for env, c in enumerate(cases):
            name = c["name"]
            path = d / (name + ".csv")
            s = read(d / (name + ".summary.json"))
            if (
                s["source_sha256"] != sha(path)
                or s["seed"] != seed
                or s["case"] != c
                or s["observed_episodes"] != 1
                or s["incomplete_episodes"]
            ):
                raise ValueError(f"Invalid first-episode source: {path}")
            e = s["episodes"][0]
            steady = s["constant_command_window"]
            t = s["trajectory"]
            r = dict(
                policy=policy,
                suite=suite,
                seed=seed,
                case=name,
                target_vx=(c["command"] or [None] * 3)[0],
                target_yaw=(c["command"] or [None] * 3)[2],
                target_height=c.get("height"),
                reached_student=e["reached_student"],
                outcome=e["terminal_phase"] + "_" + e["outcome"],
                reasons="|".join(e["student_termination_reasons"]),
                student_s=e["observed_student_duration_s"],
                steady_s=steady["duration_s"],
                bilateral_fraction=s["all_student"].get("bilateral_contact_fraction"),
                steady_bilateral_fraction=steady.get("bilateral_contact_fraction"),
                drift_deg=t.get("absolute_heading_drift_deg"),
                lateral_m=t.get("max_lateral_deviation_m"),
                program=PROGRAMS[env % 4] if finished else None,
                completed=finished[env] if finished else None,
                terminal_mode=None,
                terminal_stage=None,
                lowering_onset_speed=None,
                csv_sha256=s["source_sha256"],
            )
            for axis in AXES:
                metrics = (steady["axes"] or {}).get(axis) or {}
                for key in ("measured_mean", "rmse", "mae"):
                    r[f"{axis}_{key}"] = metrics.get(key)
            if policy == "V4":
                segments, r["terminal_mode"], r["terminal_stage"], r["lowering_onset_speed"] = (
                    scan_commands(
                        path,
                        suite,
                        seed,
                        name,
                        s["control_dt"],
                        m["settle_seconds"],
                        m["height_command"]["range_m"],
                    )
                )
                if suite == "mixed":
                    mixed_segments.extend(segments)
            trials.append(r)
            summaries.append(s)
    overview = aggregate_case({"name": suite}, summaries)
    if policy == "V4":
        native = read(folder / "overview.json")
        for k in (
            "trials",
            "reached_student",
            "student_failures",
            "horizon_with_student",
            "teacher_failures",
            "teacher_timeouts",
            "all_student",
            "constant_command_window",
        ):
            if k.endswith("window") or k == "all_student":
                for axis in AXES:
                    if not np.isclose(
                        overview[k]["axes"][axis]["rmse"], native[k]["axes"][axis]["rmse"]
                    ):
                        raise ValueError(f"RMSE mismatch: {suite} {k} {axis}")
            elif overview[k] != native[k]:
                raise ValueError(f"Outcome mismatch: {suite} {k}")
    return m, overview, trials, mixed_segments


def height_traces(fixed, sequence, trials):
    # All fixed-height trials and the first completed direct-lowering sequence
    # (seed, environment order). Store a 10 Hz display trace. Metrics use 50 Hz.
    selected = [
        t for t in trials if t["policy"] == "V4" and t["suite"] == "fixed" and t["target_height"]
    ]
    examples = [t for t in trials if t["program"] == "F-L-M-F" and t["completed"]]
    if examples:
        selected.append(min(examples, key=lambda t: (t["seed"], t["case"])))
    result = []
    for t in selected:
        folder = fixed if t["suite"] == "fixed" else sequence
        path = folder / f"seed_{t['seed']}" / (t["case"] + ".csv")
        frames = []
        with path.open() as f:
            for r in csv.DictReader(f):
                if r["executed_phase"] != "1":
                    continue
                active = r["height_command_active"] == "True"
                frames.append(
                    [
                        float(r["student_time"]),
                        float(r["pelvis_ground_height"]),
                        float(r["executed_height"]) if active else None,
                        float(r["target_height"]) if active else None,
                    ]
                )
        take = list(range(0, len(frames), 5))
        if take and take[-1] != len(frames) - 1:
            take.append(len(frames) - 1)
        result.append(
            dict(
                case=t["case"],
                seed=t["seed"],
                suite=t["suite"],
                goal=t["target_height"],
                outcome=t["outcome"],
                samples=[frames[i] for i in take],
            )
        )
    return result


def extract(args):
    data = dict(suites={}, trials=[], mixed_segments=[], sources={})
    manifests = {}
    for policy, suite, folder in (
        ("V4", "fixed", args.fixed),
        ("V4", "mixed", args.mixed),
        ("V4", "sequence", args.sequence),
        ("V3", "fixed", args.v3_fixed),
    ):
        m, overview, trials, seg = suite_data(
            folder, suite, policy, manifests.get("fixed") if policy == "V3" else None
        )
        key = f"{policy}_{suite}"
        if policy == "V4":
            if manifests and any(
                m[k] != manifests["fixed"][k]
                for k in (
                    "student_checkpoint_sha256",
                    "teacher_checkpoint_sha256",
                    "seeds",
                    "episode_length_s",
                    "settle_seconds",
                )
            ):
                raise ValueError(f"Incompatible checkpoint or protocol: {folder}")
            if not m.get("command_aware") or m["student_checkpoint_sha256"] != args.student_sha:
                raise ValueError(f"Unexpected V4 identity: {folder}")
            manifests[suite] = m
        data["sources"][key] = dict(
            manifest_sha256=sha(folder / "manifest.json"),
            seeds=m["seeds"],
            student_sha256=m["student_checkpoint_sha256"],
            teacher_sha256=m["teacher_checkpoint_sha256"],
            student=Path(m["student_checkpoint"]).parent.name + "/" + Path(m["student_checkpoint"]).name,
        )
        data["suites"][key] = overview
        data["trials"].extend(trials)
        data["mixed_segments"].extend(seg)
    v3 = read(args.v3_fixed / "manifest.json")
    for key in ("range_m", "rate_m_s"):
        if v3["height_command"][key] != manifests["fixed"]["height_command"][key]:
            raise ValueError(f"Different baseline height setting: {key}")
    for seed in v3["seeds"]:
        old, new = (read(p / f"seed_{seed}" / "environment.json") for p in [args.v3_fixed, args.fixed])
        for key in ("handoff", "box", "noise", "domain_rand", "control_dt", "num_envs"):
            if old[key] != new[key]:
                raise ValueError(f"Different baseline environment setting: {key}")
    source = {Path(k).name: v for k, v in v3["source_sha256"].items()}
    data["historical_source_hash_differences"] = sorted(
        Path(k).name
        for k, v in manifests["fixed"]["source_sha256"].items()
        if source.get(Path(k).name) != v
    )
    data["height_bounds"] = manifests["fixed"]["height_command"]["range_m"]
    data["height_traces"] = height_traces(args.fixed, args.sequence, data["trials"])
    return data


def figures(data, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    teal, rust, grey = "#177780", "#b45134", "#939eac"
    trials = data["trials"]
    fixed = [t for t in trials if t["suite"] == "fixed" and t["policy"] == "V4"]
    v3 = {t["case"]: t for t in trials if t["policy"] == "V3"}
    groups = [
        sorted(set(t["target_vx"] for t in fixed if t["target_yaw"] == 0 and t["target_vx"] != 0)),
        sorted(set(t["target_yaw"] for t in fixed if t["target_yaw"] != 0)),
        sorted(set(t["target_height"] for t in fixed if t["target_height"] is not None)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), constrained_layout=True)
    for ax, values, axis, title, unit in zip(
        axes,
        groups,
        ("vx", "wz", "height"),
        ("Straight walking", "Forward turns at 0.6 m/s", "Stationary pelvis height"),
        ("m/s", "rad/s", "m"),
    ):
        ax.plot(values, values, color=grey, ls="--", label="Command")
        for x in values:
            case = next(
                t["case"]
                for t in fixed
                if (axis == "vx" and t["target_vx"] == x and not t["target_yaw"])
                or (axis == "wz" and t["target_yaw"] == x)
                or (axis == "height" and t["target_height"] == x)
            )
            sample = [t for t in fixed if t["case"] == case and t[axis + "_measured_mean"] is not None]
            for t in sample:
                ax.scatter(
                    x,
                    t[axis + "_measured_mean"],
                    edgecolor=teal,
                    facecolor=teal if t["seed"] == 1 else "none",
                    zorder=3,
                    s=42,
                )
            b = v3[case][axis + "_measured_mean"]
            if b is not None:
                ax.scatter(x, b, c=rust, marker="x", s=52, zorder=4)
        ax.set(
            title=title,
            xlabel=f"Command ({unit})",
            ylabel=f"Measured trial mean ({unit})",
            xticks=values,
        )
        ax.tick_params(axis="x", labelrotation=20)
        ax.grid(axis="y", alpha=0.15)
    for color, marker, label, fill in [
        (teal, "o", "V4 seed 1", teal),
        (teal, "o", "V4 seeds 2, 3", "none"),
        (rust, "x", "Historical V3 seed 1", rust),
    ]:
        axes[0].plot([], [], marker=marker, mec=color, mfc=fill, color=color, ls="none", label=label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Fixed commands  |  Each point is one trial with a command-stable window")
    fig.savefig(output / "fixed_tracking.png", dpi=160)
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    suites = ["fixed", "mixed", "sequence"]
    base = np.zeros(3)
    for k, color, label in [
        ("horizon_with_student", teal, "Horizon with Student"),
        ("student_failures", rust, "Student failure"),
        ("teacher_failures", "#756485", "Teacher failure"),
        ("teacher_timeouts", grey, "Teacher timeout"),
    ]:
        vals = np.array([data["suites"]["V4_" + s][k] for s in suites])
        bars = ax.barh(suites, vals, left=base, color=color, label=label)
        for i, (b, v) in enumerate(zip(bars, vals)):
            if v:
                ax.text(
                    base[i] + v / 2,
                    b.get_y() + b.get_height() / 2,
                    str(v),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=9,
                )
        base += vals
    ax.set(xlabel="First episodes", title="Outcome of every trial")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    for i, x in enumerate(groups[0]):
        subset = [
            t
            for t in fixed
            if t["target_vx"] == x and not t["target_yaw"] and t["drift_deg"] is not None
        ]
        for t in subset:
            bx.scatter(
                x,
                t["drift_deg"],
                marker=["o", "s", "^"][t["seed"] - 1],
                color=[teal, grey, rust][t["seed"] - 1],
                s=45,
            )
    for s, (marker, color) in enumerate(zip(["o", "s", "^"], [teal, grey, rust]), 1):
        bx.scatter([], [], marker=marker, color=color, label=f"Seed {s}")
    bx.axhline(10, color="#374151", ls="--", label="10° target")
    bx.set(
        xticks=groups[0],
        xlabel="Straight command vx (m/s)",
        ylabel="Absolute heading change (deg)",
        title="First five continuous command-stable seconds",
    )
    bx.legend(fontsize=8, ncol=2)
    fig.savefig(output / "survival_drift.png", dpi=160)
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    heights = [s for s in data["mixed_segments"] if s["mode"] == "height"]
    lo, hi = data["height_bounds"]
    ax.hist([s["height"] for s in heights], np.linspace(lo, hi, 11), color=teal, edgecolor="white")
    for x in [lo + 0.025, hi - 0.025]:
        ax.axvline(x, color=grey, ls="--")
    ax.set(
        title=f"Mixed: {len(heights)} explicit height requests",
        xlabel="Target pelvis height (m)",
        ylabel="Contiguous target segments",
    )
    seq = [t for t in trials if t["suite"] == "sequence"]
    for i, (key, color, label) in enumerate(
        [
            ("reached_student", grey, "Handoff"),
            ("completed", teal, "Final command reached"),
            ("outcome", rust, "Survived to horizon"),
        ]
    ):
        vals = [
            sum(
                t[key] == "student_timeout" if key == "outcome" else bool(t[key])
                for t in seq
                if t["program"] == p
            )
            for p in PROGRAMS
        ]
        bx.bar(np.arange(4) + (i - 1) * 0.24, vals, 0.24, color=color, label=label)
    bx.set(
        xticks=range(4),
        xticklabels=PROGRAMS,
        ylim=(0, 10),
        ylabel="First episodes (9 per program)",
        title="Sequence: exposure and completion",
    )
    bx.legend(fontsize=8)
    fig.savefig(output / "height_sequence.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), constrained_layout=True)
    seeds = ["#216583", "#b06532", "#59864c"]
    for ax, goal in zip(axes.flat, groups[2]):
        ax.axhline(goal, color=grey, ls="--", label="Goal")
        for trace in data["height_traces"]:
            if trace["goal"] != goal or not trace["samples"]:
                continue
            arr = np.asarray(trace["samples"], dtype=float)
            color = seeds[trace["seed"] - 1]
            ax.plot(arr[:, 0], arr[:, 1], c=color, lw=1.4, label=f"Seed {trace['seed']}")
            ax.plot(arr[:, 0], arr[:, 2], c=color, ls=":", lw=1)
            if trace["outcome"] == "student_failure" and arr[-1, 0] <= 8:
                ax.scatter(arr[-1, 0], arr[-1, 1], c=rust, marker="x", s=50)
        ax.set(
            xlim=(0, 8),
            ylim=(0.60, 0.82),
            xlabel="Student time (s)",
            ylabel="Pelvis height (m)",
            title=f"Fixed goal {goal:.3f} m",
        )
        ax.legend(fontsize=8, ncol=2)
    ax = axes[1, 1]
    for trace in data["height_traces"]:
        if trace["suite"] != "sequence":
            continue
        arr = np.asarray(trace["samples"], dtype=float)
        ax.plot(arr[:, 0], arr[:, 1], c=teal, lw=1, label="Measured")
        ax.plot(arr[:, 0], arr[:, 2], c=rust, lw=1.6, ls=":", label="Applied")
        ax.plot(arr[:, 0], arr[:, 3], c=grey, ls="--", label="Goal")
        ax.set(
            title=f"Walk / lower / raise / walk  |  seed {trace['seed']}, {trace['case']}",
            xlabel="Student time (s)",
            ylabel="Pelvis height (m)",
        )
        ax.legend(fontsize=8)
    fig.suptitle("Height over time  |  Solid: measured    Dotted: applied    Dashed: goal")
    fig.savefig(output / "pelvis_height_traces.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, default=ACCEPT / "fixed")
    parser.add_argument(
        "--mixed", type=Path, default=ROOT / "experiments" / REFINED / "eval_10000/v4/mixed"
    )
    parser.add_argument("--sequence", type=Path, default=ACCEPT / "sequence")
    parser.add_argument(
        "--v3-fixed",
        type=Path,
        default=ROOT
        / "experiments/temporal_pose_amp_v4_command_aware/verification/evaluation/v3_trained/fixed",
    )
    parser.add_argument(
        "--student-sha", default="e69e0e59407aec6f78121c674823f0cb814ea4aaf1d3a527fbcd71ae7e0c2d67"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation" / REFINED / "model_10000")
    parser.add_argument(
        "--plots-only", action="store_true", help="Rebuild figures from the tracked measurements."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "measurements.json"
    if args.plots_only:
        data = read(path)
    else:
        data = extract(args)
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        write_csv(args.output / "trials.csv", data["trials"])
    figures(data, args.output)


if __name__ == "__main__":
    main()
