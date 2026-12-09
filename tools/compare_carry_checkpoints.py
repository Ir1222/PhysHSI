"""Compare complete V3 and refined V4 first episodes. Run from any directory."""

import argparse
from collections import Counter
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_v4_refined_evaluation import (
    ACCEPT,
    AXES,
    MODES,
    PROGRAMS,
    REFINED,
    ROOT,
    read,
    scan_commands,
    sha,
    write_csv,
)

STUDY = ROOT / "evaluation" / REFINED / "paired_10000"
RAW = ROOT / "experiments" / REFINED / "paired_10000"
POLICIES = ("V3", "V4")
STUDENTS = dict(
    V3="93b19c9245ee7a91d4605bb1e659cb09e71119a101ea6bc85102936b6fb03436",
    V4="e69e0e59407aec6f78121c674823f0cb814ea4aaf1d3a527fbcd71ae7e0c2d67",
)
TEACHER = "09f1a9bdab3471f00a895ae164354ee04384cd13a407998e93af51dd2fde9b0f"
SUITES = {"fixed": "fixed", "mixed": "mixed", "sequence": "sequence", "grid": "fixed", "cycles": "sequence"}


def folder_for(raw, policy, suite):
    path = raw / policy.lower() / suite
    if path.is_dir() or raw != RAW or policy == "V3" or suite in ("grid", "cycles"):
        return path
    if suite == "mixed":
        return ROOT / "experiments" / REFINED / "eval_10000/v4/mixed"
    return ACCEPT / suite


def source_hashes(manifest):
    result = {}
    for filename, digest in manifest["source_sha256"].items():
        path = Path(filename)
        part = next(
            i
            for i in range(len(path.parts) - 1)
            if path.parts[i] in ("legged_gym", "rsl_rl") and path.parts[i : i + 2] == (path.parts[i],) * 2
        )
        result[str(Path(*path.parts[part:]))] = digest
    return result


def match_protocol(a, b, suite):
    if source_hashes(a) != source_hashes(b):
        raise ValueError(f"{suite}: different evaluator source contents")
    for field in (
        "seeds",
        "cases",
        "mode",
        "episode_length_s",
        "settle_seconds",
        "rl_device",
        "teacher_checkpoint_sha256",
        "command_subset",
        "height_cycle_cases",
    ):
        if a.get(field) != b.get(field):
            raise ValueError(f"{suite}: different {field}")
    for field in ("range_m", "rate_m_s", "resampling_time_s"):
        if a["height_command"][field] != b["height_command"][field]:
            raise ValueError(f"{suite}: different height setting {field}")
    expected = [4, 5, 6] if suite in ("grid", "cycles") else [1, 2, 3]
    if (
        a["seeds"] != expected
        or a["mode"] != SUITES[suite]
        or bool(a.get("height_cycle_cases")) != (suite == "cycles")
    ):
        raise ValueError(f"{suite}: unexpected trial design")
    if a["episode_length_s"] != 60 or a["settle_seconds"] != 2:
        raise ValueError(f"{suite}: unexpected horizon or settling time")


@lru_cache(None)
def verify_checkpoint(filename, expected):
    if sha(Path(filename)) != expected:
        raise ValueError(f"Checkpoint content differs from manifest: {filename}")


def verify_environment(paths, seed):
    configs = [read(p / f"seed_{seed}" / "environment.json") for p in paths]
    for k in ("seed", "num_envs", "control_dt", "domain_rand", "box", "noise", "handoff", "profile"):
        if configs[0][k] != configs[1][k]:
            raise ValueError(f"Different {k} for seed {seed}: {paths}")
    # These fields describe the two policies' observation and reward contracts.
    envs = [c["environment"] for c in configs]
    for e in envs:
        e.pop("command_aware", None)
        e["height_command"].pop("reward_scale")
        rewards = e["student_rewards"]
        for k in ("yaw_huber_error_scale", "zero_yaw_threshold", "zero_yaw_multiplier"):
            rewards.pop(k, None)
        rewards["scales"].pop("carry_yaw_error", None)
        rewards["scales"].pop("carry_height_tracking")
    if envs[0] != envs[1]:
        raise ValueError(f"Different simulator or task settings for seed {seed}: {paths}")


def teacher_signature(path):
    """Compare recorded pre-handoff physics, including the last Teacher action."""
    h = hashlib.sha256()
    fields = (
        "pelvis_xy",
        "pelvis_heading",
        "pelvis_ground_height",
        "box_height",
        "student/measured_velocity_yaw",
        "student/measured_yaw_rate_world",
    )
    first = None
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["executed_phase"] != "0":
                break
            h.update(("|".join(row[k] for k in fields) + "\n").encode())
            if row["step"] == "0":
                first = h.hexdigest()
    if first is None:
        raise ValueError(f"Missing first Teacher frame: {path}")
    return first, h.hexdigest()


def cycle_measurements(path, trial):
    """Active height ramps, excluding Teacher/initial stand and the inactive braking interval."""
    bins, trace = {}, []
    with path.open() as f:
        for r in csv.DictReader(f):
            if r["executed_phase"] != "1":
                continue
            step, time = int(r["step"]), float(r["student_time"])
            active = r["height_command_active"] == "True"
            h, target, pelvis = (
                float(r[k]) for k in ("executed_height", "target_height", "pelvis_ground_height")
            )
            if step % 10 == 0:
                trace.append([round(time, 3), round(pelvis, 5), round(h, 5) if active else None])
            if (
                not active
                or time <= float(r["student_initial_stand_duration"]) + 1e-6
                or int(r["target_mode"]) != 1
            ):
                continue
            # Actual applied height moves toward the target. Exclude frames already at target.
            if abs(target - h) <= 1e-5:
                continue
            direction = "raise" if target > h else "lower"
            b = bins.setdefault(direction, [0, 0.0, 0])
            b[0] += 1
            b[1] += (pelvis - h) ** 2
            b[2] += r["student/bilateral_contact"] == "True"
    for direction in ("lower", "raise"):
        n, squared, contact = bins.get(direction, (0, 0, 0))
        trial[direction + "_steps"] = n
        trial[direction + "_rmse_m"] = np.sqrt(squared / n) if n else None
        trial[direction + "_contact"] = contact / n if n else None
    return trace


def mixed_mode_totals(path, totals):
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if (
                row["executed_phase"] != "1"
                or float(row["student_time"]) <= float(row["student_initial_stand_duration"]) + 1e-6
            ):
                continue
            mode = MODES[int(row["command_mode"])]
            cmd, _, yaw = json.loads(row["executed_command"])
            vx, vy = json.loads(row["student/measured_velocity_yaw"])
            wz = float(row["student/measured_yaw_rate_world"])
            b = totals.setdefault(mode, Counter())
            b.update(
                dict(
                    steps=1,
                    applied_vx=cmd,
                    applied_yaw=yaw,
                    measured_vx=vx,
                    measured_vy=vy,
                    measured_yaw=wz,
                    vx_mse=(vx - cmd) ** 2,
                    yaw_mse=(wz - yaw) ** 2,
                    bilateral=row["student/bilateral_contact"] == "True",
                )
            )


def collect(folder, suite, policy, m, trials, segments, traces, mixed_modes):
    identity = sha(folder / "manifest.json")
    for seed in m["seeds"]:
        d = folder / f"seed_{seed}"
        done = read(d / "complete.json")
        if (done["cases"], done["seed"], done["manifest_sha256"]) != (len(m["cases"]), seed, identity):
            raise ValueError(f"Incomplete {d}")
        ends = read(d / "sequence_completion.json")["completed_by_env"] if m["mode"] == "sequence" else None
        for i, case in enumerate(m["cases"]):
            name = case["name"]
            path = d / (name + ".csv")
            s = read(d / (name + ".summary.json"))
            if (
                s["source_sha256"] != sha(path)
                or s["case"] != case
                or s["seed"] != seed
                or s["observed_episodes"] != 1
                or s["incomplete_episodes"]
                or not np.isclose(s["control_dt"], 0.02)
            ):
                raise ValueError(f"Invalid first episode: {path}")
            ep = s["episodes"][0]
            t = dict(
                policy=policy,
                suite=suite,
                seed=seed,
                case=name,
                env=i,
                vx=(case["command"] or [None] * 3)[0],
                yaw=(case["command"] or [None] * 3)[2],
                height=case["height"],
                student=ep["reached_student"],
                student_s=ep["observed_student_duration_s"],
                outcome=ep["terminal_phase"] + "_" + ep["outcome"],
                reasons="|".join(ep["student_termination_reasons"]),
                program=None,
                last_target_applied=ends[i] if ends is not None else None,
                heading_deg=s["trajectory"].get("absolute_heading_drift_deg"),
                lateral_m=s["trajectory"].get("max_lateral_deviation_m"),
                csv_sha256=s["source_sha256"],
            )
            t["initial_signature"], t["teacher_signature"] = teacher_signature(path)
            for label, field in (("all", "all_student"), ("steady", "constant_command_window")):
                window = s[field]
                t[label + "_steps"] = window["samples"]
                t[label + "_contact"] = window.get("bilateral_contact_fraction")
                for axis in AXES:
                    m_axis = (window["axes"] or {}).get(axis) or {}
                    for key in ("measured_mean", "rmse", "mae", "bias"):
                        t["_".join((label, axis, key))] = m_axis.get(key)
            if suite == "sequence":
                t["program"] = PROGRAMS[i % len(PROGRAMS)]
            if suite == "cycles":
                t["program"] = case["program"]
                trace = cycle_measurements(path, t)
                if trace:
                    traces.append(
                        dict(policy=policy, seed=seed, env=i, program=t["program"], samples=trace)
                    )
            if suite == "mixed":
                mixed_mode_totals(path, mixed_modes)
            if suite in ("mixed", "cycles"):
                rows, *_ = scan_commands(
                    path,
                    m["mode"],
                    seed,
                    name,
                    s["control_dt"],
                    m["settle_seconds"],
                    m["height_command"]["range_m"],
                )
                if suite == "cycles":
                    lo, hi = m["height_command"]["range_m"]
                    requested = [
                        lo if token == "L" else hi for token in t["program"].split("-") if token != "F"
                    ]
                    height = [r for r in rows if r["mode"] == "height"]
                    t["height_stages_tracked"] = bool(
                        t["last_target_applied"]
                        and len(requested) == len(height)
                        and all(
                            abs(r["height"] - h) < 1e-5
                            and r["steady_steps"] >= round(1 / s["control_dt"])
                            and r["steady_squared_height_error_m2"] <= r["steady_steps"] * 0.02**2
                            for h, r in zip(requested, height)
                        )
                    )
                segments.extend(dict(policy=policy, suite=suite, **r) for r in rows)
            trials.append(t)


def avg(values, rms=False):
    vals = [x for x in values if x is not None]
    if not vals:
        return None
    return float(np.sqrt(np.mean(np.square(vals))) if rms else np.mean(vals))


def group_stats(rows):
    result = dict(
        n=len(rows),
        student=sum(r["student"] for r in rows),
        outcomes=dict(Counter(r["outcome"] for r in rows)),
    )
    for label in ("all", "steady"):
        for axis in AXES:
            key = label + "_" + axis + "_rmse"
            result[key] = avg([r[key] for r in rows], rms=True)
            result[key + "_n"] = sum(r[key] is not None for r in rows)
    result["all_contact"] = avg([r["all_contact"] for r in rows])
    result["failure_reasons"] = dict(
        Counter(
            reason for r in rows if r["outcome"] == "student_failure" for reason in r["reasons"].split("|")
        )
    )
    return result


def compare_rows(a, b):
    if [(r["seed"], r["case"]) for r in a] != [(r["seed"], r["case"]) for r in b]:
        raise ValueError("Comparison rows out of order")
    pairs = list(zip(a, b))
    result = dict(
        total=len(a),
        identical_initial=sum(x["initial_signature"] == y["initial_signature"] for x, y in pairs),
        identical_teacher_prefix=sum(x["teacher_signature"] == y["teacher_signature"] for x, y in pairs),
    )
    transitions = Counter(
        (x["outcome"] == "student_timeout", y["outcome"] == "student_timeout") for x, y in pairs
    )
    result["horizon_pairs"] = {
        key: transitions[bits]
        for key, bits in (
            ("both", (True, True)),
            ("v3_only", (True, False)),
            ("v4_only", (False, True)),
            ("neither", (False, False)),
        )
    }
    for axis in AXES:
        key = "steady_" + axis + "_rmse"
        joint = [(x[key], y[key]) for x, y in pairs if x[key] is not None and y[key] is not None]
        result[key] = dict(
            n=len(joint), V3=avg([x for x, y in joint], True), V4=avg([y for x, y in joint], True)
        )
    return result


def illustrative_slots(groups):
    # Prefer reaching the final command with both policies, then maximize common exposure.
    # The rule uses no tracking errors. Ties follow seed and slot order.
    slots = []
    for program in dict.fromkeys(r["program"] for r in groups[0]):
        candidates = [(a, b) for a, b in zip(*groups) if a["program"] == program]
        a, _ = max(
            candidates,
            key=lambda pair: (
                all(t["last_target_applied"] for t in pair),
                min(t["student_s"] for t in pair),
            ),
        )
        slots.append(a)
    return slots


def yaw_trace(path):
    with path.open() as stream:
        points = [
            [
                float(r["student_time"]),
                json.loads(r["executed_command"])[2],
                float(r["student/measured_yaw_rate_world"]),
            ]
            for r in csv.DictReader(stream)
            if r["executed_phase"] == "1"
        ]
    # 0.4-second block means, including the final partial block; 50 Hz source for all statistics.
    return [np.round(np.mean(points[i : i + 20], axis=0), 5).tolist() for i in range(0, len(points), 20)]


def extract(raw, dest):
    reversals = []
    trials, segments, traces, mixed_rows = [], [], [], []
    result = dict(policies=STUDENTS, teacher_sha256=TEACHER, sources={}, suites={}, evaluator_versions={})
    for suite in SUITES:
        paths = [folder_for(raw, p, suite) for p in POLICIES]
        ms = [read(p / "manifest.json") for p in paths]
        match_protocol(*ms, suite)
        hashes = source_hashes(ms[0])
        sweep_hash = hashes["legged_gym/legged_gym/scripts/sweep_velocity_tracking.py"]
        previous = result["evaluator_versions"].setdefault(sweep_hash, hashes)
        if previous != hashes:
            raise ValueError(f"Dependencies differ across suites using evaluator {sweep_hash}")
        for seed in ms[0]["seeds"]:
            verify_environment(paths, seed)
        per_suite = {}
        groups = []
        for policy, folder, m in zip(POLICIES, paths, ms):
            if (
                m["student_checkpoint_sha256"] != STUDENTS[policy]
                or m["teacher_checkpoint_sha256"] != TEACHER
                or bool(m.get("command_aware")) != (policy == "V4")
                or not m.get("command_aware_cases")
            ):
                raise ValueError(f"Unexpected model: {folder}")
            verify_checkpoint(m["student_checkpoint"], STUDENTS[policy])
            verify_checkpoint(m["teacher_checkpoint"], TEACHER)
            result["sources"][policy + "_" + suite] = dict(
                folder=str(folder.relative_to(ROOT)) if ROOT in folder.parents else str(folder),
                manifest_sha256=sha(folder / "manifest.json"),
                sweep_sha256=next(
                    h for f, h in m["source_sha256"].items() if Path(f).name == "sweep_velocity_tracking.py"
                ),
                seeds=m["seeds"],
                cases=len(m["cases"]),
                created_utc=m["created_utc"],
            )
            rows = []
            mixed_modes = {}
            collect(folder, suite, policy, m, rows, segments, traces, mixed_modes)
            for mode, totals in mixed_modes.items():
                n = totals.pop("steps")
                metrics = {k: val / n for k, val in totals.items()}
                metrics["vx_rmse"] = np.sqrt(metrics.pop("vx_mse"))
                metrics["yaw_rmse"] = np.sqrt(metrics.pop("yaw_mse"))
                mixed_rows.append(dict(policy=policy, mode=mode, steps=n, **metrics))
            groups.append(rows)
            trials.extend(rows)
            per_suite[policy] = group_stats(rows)
            native = read(folder / "overview.json")
            for label, field in (("all", "all_student"), ("steady", "constant_command_window")):
                for axis in AXES:
                    actual = (native[field]["axes"].get(axis) or {}).get("rmse")
                    expected = per_suite[policy][f"{label}_{axis}_rmse"]
                    if expected != actual and (
                        expected is None or actual is None or not np.isclose(expected, actual)
                    ):
                        raise ValueError(f"Native RMSE mismatch: {folder} {field} {axis}")
            if native["horizon_with_student"] != sum(t["outcome"] == "student_timeout" for t in rows):
                raise ValueError(f"Horizon count mismatch: {folder}")
        per_suite["matched"] = compare_rows(*groups)
        if suite == "cycles":
            selected = {(t["seed"], t["env"]) for t in illustrative_slots(groups)}
            traces = [t for t in traces if (t["seed"], t["env"]) in selected]
        if suite == "sequence":
            for t in illustrative_slots(groups):
                if t["program"] in ("F-Lt-Rt", "F-Rt-Lt"):
                    for p, folder in zip(POLICIES, paths):
                        path = folder / ("seed_" + str(t["seed"])) / (t["case"] + ".csv")
                        reversals.append(
                            dict(
                                policy=p,
                                program=t["program"],
                                seed=t["seed"],
                                env=t["env"],
                                samples=yaw_trace(path),
                            )
                        )
        result["suites"][suite] = per_suite
    dest.mkdir(parents=True, exist_ok=True)
    fields = dict.fromkeys(k for t in trials for k in t)
    write_csv(dest / "trials.csv", [dict(fields, **t) for t in trials])
    write_csv(dest / "command_segments.csv", segments)
    write_csv(dest / "mixed_modes.csv", mixed_rows)
    for name, data in (("comparison", result), ("cycle_traces", traces), ("turn_traces", reversals)):
        (dest / (name + ".json")).write_text(
            json.dumps(data, indent=2 if name == "comparison" else None, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--out", type=Path, default=STUDY)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    if not args.plots_only:
        extract(args.raw.resolve(), args.out)
    from plot_carry_comparison import render

    render(args.out)
