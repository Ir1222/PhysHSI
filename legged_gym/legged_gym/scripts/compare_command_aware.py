"""Compare like-for-like fixed, mixed and sequence sweep outputs, including early failures."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def collect(directory):
    manifests, reports = {}, {}
    for mode in ("fixed", "mixed", "sequence"):
        run = directory / mode
        manifest = read(run / "manifest.json")
        if not manifest.get("command_aware_cases"):
            raise ValueError(f"{run} needs --command_aware_cases")
        if manifests and manifest["student_checkpoint_sha256"] != manifests["fixed"]["student_checkpoint_sha256"]:
            raise ValueError(f"Student checkpoint differs across evaluation modes in {directory}")
        manifests[mode] = manifest
        trials = []
        for seed in manifest["seeds"]:
            folder = run / f"seed_{seed}"
            if read(folder / "complete.json")["cases"] != len(manifest["cases"]):
                raise ValueError(f"Incomplete {folder}")
            for case in manifest["cases"]:
                trial = read(folder / (case["name"] + ".summary.json"))
                if trial["incomplete_episodes"] or trial["observed_episodes"] != 1 or trial["case"] != case:
                    raise ValueError(f"Incomplete or mismatched first episode in {folder}")
                episode = trial["episodes"][0]
                trials.append(
                    dict(
                        seed=seed,
                        case=case["name"],
                        reached_student=episode["reached_student"],
                        outcome=episode["outcome"],
                        terminal_phase=episode["terminal_phase"],
                        student_duration_s=episode["observed_student_duration_s"],
                        reasons=episode["student_termination_reasons"],
                        all_student=trial["all_student"],
                        steady=trial["constant_command_window"],
                        trajectory=trial["trajectory"],
                    )
                )
        reports[mode] = dict(
            trials=len(trials),
            handoffs=sum(t["reached_student"] for t in trials),
            teacher_failures=sum(
                t["outcome"] == "failure" and t["terminal_phase"] == "teacher" for t in trials
            ),
            student_failures=sum(
                t["outcome"] == "failure" and t["terminal_phase"] == "student" for t in trials
            ),
            horizon_with_student=sum(t["reached_student"] and t["outcome"] == "timeout" for t in trials),
            steady_trials=sum(t["steady"]["samples"] > 0 for t in trials),
            results=trials,
        )
        if mode == "sequence":
            reports[mode]["completed"] = sum(
                read(run / f"seed_{s}" / "sequence_completion.json")["completed"] for s in manifest["seeds"]
            )
    return manifests, reports


def compare(baseline, candidate, output):
    a, prior = collect(baseline)
    b, after = collect(candidate)
    for mode in a:
        for key in ("teacher_checkpoint_sha256", "seeds", "cases", "episode_length_s", "settle_seconds"):
            if a[mode][key] != b[mode][key]:
                raise ValueError(f"Cannot pair {mode} runs with different {key}")
    output.mkdir(parents=True, exist_ok=True)
    data = dict(
        baseline_sha256=a["fixed"]["student_checkpoint_sha256"],
        candidate_sha256=b["fixed"]["student_checkpoint_sha256"],
        baseline=prior,
        candidate=after,
    )
    (output / "comparison.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    rows = []
    for label, report in (("baseline", prior), ("candidate", after)):
        for r in report["fixed"]["results"]:
            axes = r["steady"]["axes"] or {}
            rows.append(
                dict(
                    policy=label,
                    seed=r["seed"],
                    case=r["case"],
                    handoff=r["reached_student"],
                    outcome=r["outcome"],
                    terminal_phase=r["terminal_phase"],
                    student_duration_s=r["student_duration_s"],
                    steady_samples=r["steady"]["samples"],
                    yaw_bias=(axes.get("wz") or {}).get("bias"),
                    yaw_rmse=(axes.get("wz") or {}).get("rmse"),
                    height_rmse=(axes.get("height") or {}).get("rmse"),
                    bilateral_contact=r["all_student"].get("bilateral_contact_fraction"),
                    heading_drift_deg=r["trajectory"].get("absolute_heading_drift_deg"),
                    lateral_deviation_m=r["trajectory"].get("max_lateral_deviation_m"),
                )
            )
    with (output / "fixed_comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [c for c in a["fixed"]["cases"] if c["command"][0] and not c["command"][2]]
    fig, axes = plt.subplots(
        len(cases), 2, figsize=(10, len(cases) * 2.3), squeeze=False, constrained_layout=True
    )
    for idx, c in enumerate(cases):
        for label, root in (("baseline", baseline), ("candidate", candidate)):
            for s in a["fixed"]["seeds"]:
                with (root / "fixed" / f"seed_{s}" / (c["name"] + ".csv")).open() as stream:
                    owned = [r for r in csv.DictReader(stream) if r["executed_phase"] == "1"]
                if not owned:
                    continue
                angle = np.unwrap([float(r["pelvis_heading"]) for r in owned])
                xy = np.array([json.loads(r["pelvis_xy"]) for r in owned])
                t = [float(r["student_time"]) for r in owned]
                axes[idx, 0].plot(t, np.rad2deg(angle - angle[0]), label=f"{label} seed {s}")
                axes[idx, 1].plot(
                    t, (xy - xy[0]) @ [-np.sin(angle[0]), np.cos(angle[0])], label=f"{label} seed {s}"
                )
        for ax, y in zip(axes[idx], ("heading change (degrees)", "lateral offset (m)")):
            ax.set(xlabel="Student time (s)", ylabel=y, title=c["name"])
            if ax.lines:
                ax.legend(fontsize=7)
    fig.savefig(output / "straight_trajectories.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "candidate", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    compare(args.baseline, args.candidate, args.output)
