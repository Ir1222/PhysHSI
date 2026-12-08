"""Analyze play_vel_track_pose_amp.py --csv output without importing Isaac Gym.

Metrics compare pre-action applied commands to post-physics, pre-reset pelvis
measurements, exactly as the training reward does. Teacher rows are never scored.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


AXES = ("vx", "vy", "wz")
HEIGHT_COLUMNS = {"target_height", "executed_height", "pelvis_ground_height"}


def axes_for(samples):
    return AXES + (("height",) if samples and len(samples[0]["actual"]) == 4 else ())


def unit_for(axis):
    return "m" if axis == "height" else "rad/s" if axis == "wz" else "m/s"


REQUIRED = {
    "step", "env_id", "episode_time", "student_time", "executed_phase",
    "target_command", "executed_command", "student/measured_velocity_yaw",
    "student/measured_yaw_rate_world", "robot_reset", "failure", "timeout",
    "student/termination_reason", "student_initial_stand_duration",
}
REASONS = {1: "box_drop", 2: "box_separation", 4: "grasp_loss",
           8: "box_tilt", 16: "inherited_physical_failure", 32: "timeout"}


def boolean(value):
    if value in ("True", "true", "1", True):
        return True
    if value in ("False", "false", "0", False):
        return False
    raise ValueError("Invalid CSV boolean: " + repr(value))


def vector(value, size):
    result = np.asarray(json.loads(value), dtype=float)
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError("Invalid velocity vector: " + repr(value))
    return result


def read_samples(path, settle_seconds=2.0):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(missing)))
        height = bool(HEIGHT_COLUMNS & set(reader.fieldnames))
        if height and not HEIGHT_COLUMNS <= set(reader.fieldnames):
            raise ValueError("Height analysis requires target_height, executed_height and pelvis_ground_height")
        raw = list(reader)
    if not raw:
        raise ValueError("CSV contains no samples")
    # Older logs have no explicit dt; infer it only within an unreset episode.
    intervals, previous = [], {}
    for row in raw:
        env_id, step = int(row["env_id"]), int(row["step"])
        last = previous.get(env_id)
        if last is not None:
            delta_step = step - int(last["step"])
            if delta_step != 1:
                raise ValueError("Expected consecutive steps for each environment")
            if not boolean(last["robot_reset"]):
                intervals.append(float(row["episode_time"]) - float(last["episode_time"]))
        previous[env_id] = row
    dt = float(raw[0]["control_dt"]) if "control_dt" in raw[0] else float(np.median(intervals))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Cannot determine a positive control_dt from this CSV")
    samples, states = [], {}
    for row in raw:
        env_id, step = int(row["env_id"]), int(row["step"])
        state = states.setdefault(env_id, dict(episode=0, reset=False, target=None, ready_since=None))
        if state["reset"]:
            state.update(episode=state["episode"] + 1, target=None, ready_since=None)
        target, applied = vector(row["target_command"], 3), vector(row["executed_command"], 3)
        actual = np.r_[vector(row["student/measured_velocity_yaw"], 2),
                       float(row["student/measured_yaw_rate_world"])]
        if not np.isfinite(actual).all():
            raise ValueError("Non-finite measured velocity")
        if height:
            h = [float(row[k]) for k in ("target_height", "executed_height", "pelvis_ground_height")]
            if not np.isfinite(h).all():
                raise ValueError("Non-finite height command or measurement")
            target, applied, actual = (np.r_[v, x] for v, x in zip((target, applied, actual), h))
        phase = int(row["executed_phase"])
        if phase not in (0, 1):
            raise ValueError("Unexpected executed_phase")
        time = (step + 1) * dt
        changed = state["target"] is None or not np.allclose(target, state["target"], atol=1e-6, rtol=0)
        # This defines a command-stable window, not proof the robot has settled.
        ready = (phase == 1
                 and float(row["student_time"]) > float(row["student_initial_stand_duration"]) + 1e-6
                 and np.allclose(applied, target, atol=1e-5, rtol=0))
        if changed or not ready:
            state["ready_since"] = None
        if ready and state["ready_since"] is None:
            state["ready_since"] = time
        constant_window = ready and time - state["ready_since"] >= settle_seconds - 1e-6
        sample = dict(
            step=step, env_id=env_id, episode_id=state["episode"], time_s=time,
            episode_time_s=float(row["episode_time"]), student_time_s=float(row["student_time"]),
            student=phase == 1, constant_window=bool(constant_window),
            target=target, applied=applied, actual=actual,
            height_command_active=boolean(row["height_command_active"]) if "height_command_active" in row else height,
            reset=boolean(row["robot_reset"]), failure=boolean(row["failure"]),
            timeout=boolean(row["timeout"]), termination_reason=int(row["student/termination_reason"]),
            bilateral_contact=boolean(row["student/bilateral_contact"]) if "student/bilateral_contact" in row else None,
        )
        samples.append(sample)
        state.update(target=target, reset=sample["reset"])
    return samples, dt


def trajectory_metrics(path, samples, dt):
    """First continuous five steady seconds, preserving early failures and their exposure."""
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    run = []
    completed = None
    lowering = []
    for i,s in enumerate(samples):
        straight = s["student"] and s["constant_window"] and s["applied"][0] != 0 and s["applied"][2] == 0
        if straight:
            run.append(i)
            if completed is None and len(run) == round(5/dt)+1:
                completed = run.copy()
        else:
            run.clear()
        if i and s["student"] and samples[i-1]["student"] and s["height_command_active"]:
            prev=samples[i-1]
            if s["applied"][3]<prev["applied"][3]-1e-6 and (i==1 or
                    prev["applied"][3]>=samples[i-2]["applied"][3]-1e-6):
                lowering.append(dict(step=s["step"],planar_speed=float(np.linalg.norm(s["actual"][:2])),
                                     yaw_rate=float(s["actual"][2])))
    yaw=np.unwrap([float(row["pelvis_heading"]) for row in rows])
    upright=np.array([boolean(row["pelvis_upright"]) and sample["student"] for row,sample in zip(rows,samples)])
    omega=np.array([sample["actual"][2] for sample in samples])
    mask=upright[1:] & upright[:-1]
    delta=np.diff(yaw)[mask]/dt-(.5*(omega[1:]+omega[:-1]))[mask]
    result=dict(has_five_steady_seconds=completed is not None, lowering_onsets=lowering,
                upright_yaw_comparisons=len(delta),upright_world_z_vs_heading_rmse=float(np.sqrt(np.mean(delta**2))) if len(delta) else None)
    if completed is not None:
        heading=np.unwrap([float(rows[i]["pelvis_heading"]) for i in completed])
        xy=np.array([json.loads(rows[i]["pelvis_xy"]) for i in completed])
        lateral=(xy-xy[0]) @ np.array([-np.sin(heading[0]),np.cos(heading[0])])
        result.update(absolute_heading_drift_deg=float(abs(np.rad2deg(heading[-1]-heading[0]))),
                      max_lateral_deviation_m=float(abs(lateral).max()),first_step=completed[0],
                      mean_signed_yaw_rate=float(np.mean([samples[i]["actual"][2] for i in completed])))
    return result


def metrics(samples, dt):
    if not samples:
        return dict(samples=0, duration_s=0.0, axes=None)
    actual = np.array([s["actual"] for s in samples])
    applied = np.array([s["applied"] for s in samples])
    target = np.array([s["target"] for s in samples])
    error = actual - applied
    axes = {}
    for i, name in enumerate(axes_for(samples)):
        use = [s["height_command_active"] for s in samples] if name == "height" else slice(None)
        if name == "height" and not any(use):
            axes[name] = None
            continue
        axes[name] = dict(
            unit=unit_for(name),
            target_mean=float(target[use, i].mean()), command_mean=float(applied[use, i].mean()),
            measured_mean=float(actual[use, i].mean()), bias=float(error[use, i].mean()),
            mae=float(np.abs(error[use, i]).mean()), rmse=float(np.sqrt(np.mean(error[use, i] ** 2))),
            p95_abs_error=float(np.percentile(np.abs(error[use, i]), 95)),
        )
    contacts = [s["bilateral_contact"] for s in samples if s["bilateral_contact"] is not None]
    return dict(
        samples=len(samples), duration_s=len(samples) * dt, axes=axes,
        planar_vector_rmse=float(np.sqrt(np.mean(np.sum(error[:, :2] ** 2, axis=1)))),
        measured_planar_speed_mean=float(np.linalg.norm(actual[:, :2], axis=1).mean()),
        commanded_planar_speed_mean=float(np.linalg.norm(applied[:, :2], axis=1).mean()),
        bilateral_contact_fraction=float(np.mean(contacts)) if contacts else None,
    )


def summarize(samples, dt, settle_seconds):
    student = [s for s in samples if s["student"]]
    constant = [s for s in student if s["constant_window"]]
    groups, episodes = {}, {}
    for sample in constant:
        key = tuple(np.round(sample["target"], 5))
        groups.setdefault(key, []).append(sample)
    for sample in samples:
        episodes.setdefault((sample["env_id"], sample["episode_id"]), []).append(sample)
    episode_reports = []
    for (env_id, episode_id), rows in sorted(episodes.items()):
        owned = [s for s in rows if s["student"]]
        last = rows[-1]
        # Failure takes precedence when timeout and physical failure coincide.
        outcome = ("failure" if last["failure"] else "timeout" if last["timeout"]
                   else "reset" if last["reset"] else "incomplete")
        episode_reports.append(dict(
            env_id=env_id, episode_id=episode_id, reached_student=bool(owned),
            observed_student_duration_s=len(owned) * dt, outcome=outcome,
            terminal_phase="student" if last["student"] else "teacher",
            student_termination_reasons=[name for bit, name in REASONS.items()
                                         if last["termination_reason"] & bit],
            tracking=metrics(owned, dt),
        ))
    warnings = []
    if not student:
        warnings.append("No Student-controlled samples: tracking performance is not measurable.")
    elif not constant:
        warnings.append("No command-stable window: inspect short survival, command changes and ramp time.")
    if any(e["outcome"] == "incomplete" for e in episode_reports):
        warnings.append("Incomplete episodes are censored observations, not successful episodes.")
    return dict(
        control_dt=dt, settle_seconds=settle_seconds,
        measurement="pelvis heading-frame vx/vy; world-Z angular velocity wz; optional pelvis ground height in m",
        measurement_axes=list(axes_for(samples)),
        error="post-physics pre-reset measurement minus this action's applied command",
        constant_window_definition="Student only; initial forced stand excluded; all velocity and (if present) height targets unchanged and ramps complete for settle_seconds",
        aggregation="Per-control-step average; longer surviving episodes contribute more samples. Terminal samples included.",
        warnings=warnings,
        observed_episodes=len(episode_reports),
        episodes_reaching_student=sum(e["reached_student"] for e in episode_reports),
        teacher_failure_episodes=sum(e["outcome"] == "failure" and e["terminal_phase"] == "teacher" for e in episode_reports),
        student_failure_episodes=sum(e["outcome"] == "failure" and e["terminal_phase"] == "student" for e in episode_reports),
        timeout_only_episodes=sum(e["outcome"] == "timeout" for e in episode_reports),
        incomplete_episodes=sum(e["outcome"] == "incomplete" for e in episode_reports),
        all_student=metrics(student, dt), constant_command_window=metrics(constant, dt),
        per_command_constant_window=[dict(target_command=list(key[:3]),
                                         **({"target_height": key[3] if rows[0]["height_command_active"] else None}
                                            if len(key) == 4 else {}), **metrics(rows, dt))
                                     for key, rows in sorted(groups.items())],
        episodes=episode_reports,
    )


def write_flat_csv(samples, output):
    rows = []
    for sample in samples:
        row = {key: value for key, value in sample.items() if key not in ("target", "applied", "actual")}
        for i, axis in enumerate(axes_for(samples)):
            for name in ("target", "applied", "actual"):
                row[name + "_" + axis] = float(sample[name][i])
            row["error_" + axis] = float(sample["actual"][i] - sample["applied"][i]) if sample["student"] else ""
            if axis == "height" and not sample["height_command_active"]:
                row["target_height"] = row["applied_height"] = row["error_height"] = ""
        row["actual_planar_speed"] = float(np.linalg.norm(sample["actual"][:2]))
        row["applied_planar_speed"] = float(np.linalg.norm(sample["applied"][:2]))
        rows.append(row)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_figures(samples, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False,
                         "svg.fonttype": "none"})
    for env_id in sorted({s["env_id"] for s in samples}):
        rows = [s for s in samples if s["env_id"] == env_id]
        names = axes_for(samples)
        fig, axes = plt.subplots(len(names), 1, figsize=(10, 2.3 * len(names)), sharex=True)
        first = True
        for episode_id in sorted({s["episode_id"] for s in rows}):
            part = [s for s in rows if s["episode_id"] == episode_id and s["student"]]
            if not part:
                continue
            time = [s["time_s"] for s in part]
            for i, ax in enumerate(axes):
                for field, label, color, style in (
                    ("target", "Requested target", "#888888", ":"),
                    ("applied", "Applied command", "#0077BB", "--"),
                    ("actual", "Measured", "#EE7733", "-"),
                ):
                    ax.plot(time, [s[field][i] if names[i] != "height" or field == "actual" or s["height_command_active"]
                                   else np.nan for s in part], color=color, linestyle=style,
                            linewidth=1.15, label=label if first else None)
                # axvspan leaves the physical y-axis limits unchanged.
                start = None
                for j, sample in enumerate(part):
                    if sample["constant_window"] and start is None:
                        start = sample["time_s"]
                    if start is not None and (not sample["constant_window"] or j == len(part) - 1):
                        end = sample["time_s"] if sample["constant_window"] else part[j - 1]["time_s"]
                        ax.axvspan(start, end, color="#009988", alpha=.08)
                        start = None
            first = False
        for i, ax in enumerate(axes):
            ax.set_ylabel(names[i] + " (" + unit_for(names[i]) + ")")
            ax.grid(alpha=.2)
            for row in rows:
                if row["reset"]:
                    ax.axvline(row["time_s"], color="#CC3311", alpha=.6, linewidth=.8)
        if first:
            axes[0].text(.5, .5, "No Student-controlled samples", ha="center", transform=axes[0].transAxes)
        else:
            axes[0].legend(loc="upper right", ncol=3, fontsize=8)
        axes[0].set_title("Command tracking | env {} | Student samples only".format(env_id))
        axes[-1].set_xlim(0, max(rows[-1]["time_s"], .02))
        axes[-1].set_xlabel("Simulation time (s)")
        fig.text(.5, .012, "Green shade: command-stable window. Red lines: resets. Gaps: Teacher control.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0, .035, 1, 1))
        for suffix in ("png", "svg"):
            fig.savefig(output / ("tracking_env_{}.".format(env_id) + suffix), dpi=450)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--settle-seconds", type=float, default=2.0,
                        help="Delay after command ramp completes, before the constant-command window")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.settle_seconds) or args.settle_seconds < 0:
        parser.error("--settle-seconds must be finite and nonnegative")
    output = args.output_dir or args.csv.parent / (args.csv.stem + "_report")
    samples, dt = read_samples(args.csv, args.settle_seconds)
    report = summarize(samples, dt, args.settle_seconds)
    report["source_csv"] = str(args.csv.resolve())
    report["source_sha256"] = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    metadata = args.csv.with_suffix(".metadata.json")
    report["run_metadata"] = json.loads(metadata.read_text()) if metadata.exists() else None
    if report["run_metadata"] is None:
        report["warnings"].append("No metadata sidecar: checkpoint and seed provenance are unknown.")
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_flat_csv(samples, output / "tracking.csv")
    if not args.no_plots:
        write_figures(samples, output / "figures")
    for name in ("all_student", "constant_command_window"):
        values = report[name]
        print("\n{}: {} samples, {:.2f} s".format(name, values["samples"], values["duration_s"]))
        if values["axes"] is not None:
            print("axis  command_mean  measured_mean     MAE    RMSE   unit")
            for axis, m in values["axes"].items():
                print("{:>4}  {:12.4f}  {:13.4f}  {:6.4f}  {:6.4f}  {}".format(
                    axis, m["command_mean"], m["measured_mean"], m["mae"], m["rmse"], m["unit"]))
    print("\nEpisodes: {} observed, {} reached Student, {} Teacher failures, {} Student failures, {} timeout-only, {} incomplete".format(
        report["observed_episodes"], report["episodes_reaching_student"], report["teacher_failure_episodes"],
        report["student_failure_episodes"], report["timeout_only_episodes"], report["incomplete_episodes"]))
    for warning in report["warnings"]:
        print("NOTE: " + warning)
    print("Report: " + str(output.resolve()))


if __name__ == "__main__":
    main()
