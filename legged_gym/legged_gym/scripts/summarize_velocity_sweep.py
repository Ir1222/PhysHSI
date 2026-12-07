"""Aggregate complete velocity-sweep trials with equal weight per seed."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

AXES = ("vx", "vy", "wz")


def aggregate_metrics(reports, key):
    valid = [r[key] for r in reports if r[key]["samples"]]
    result = dict(trials=len(valid), duration_s_total=sum(m["duration_s"] for m in valid), axes={})
    axes = AXES + (("height",) if any("height" in r.get("measurement_axes", [])
                                    or "height" in (r[key]["axes"] or {}) for r in reports) else ())
    for axis in axes:
        values = [m["axes"][axis] for m in valid if m["axes"].get(axis)]
        if not values:
            result["axes"][axis] = None
            continue
        means = [m["measured_mean"] for m in values]
        result["axes"][axis] = dict(
            measured_mean=float(np.mean(means)),
            measured_mean_seed_sd=float(np.std(means, ddof=1)) if len(means) > 1 else None,
            measured_mean_per_seed=means,
            bias=float(np.mean([m["bias"] for m in values])),
            mae=float(np.mean([m["mae"] for m in values])),
            rmse=float(np.sqrt(np.mean([m["rmse"] ** 2 for m in values]))),
        )
        for name in ("target_mean", "command_mean"):
            if all(name in m for m in values):
                result["axes"][axis][name] = float(np.mean([m[name] for m in values]))
    return result


def aggregate_case(case, reports):
    outcomes = [r["episodes"][0] for r in reports]
    return dict(
        case=case, seeds=[r["seed"] for r in reports], trials=len(reports),
        reached_student=sum(e["reached_student"] for e in outcomes),
        horizon_with_student=sum(e["reached_student"] and e["outcome"] == "timeout" for e in outcomes),
        teacher_failures=sum(r["teacher_failure_episodes"] for r in reports),
        teacher_timeouts=sum(not e["reached_student"] and e["outcome"] == "timeout" for e in outcomes),
        student_failures=sum(r["student_failure_episodes"] for r in reports),
        minimum_student_duration_s=min(e["observed_student_duration_s"] for e in outcomes),
        mean_student_duration_s=float(np.mean([e["observed_student_duration_s"] for e in outcomes])),
        failure_reasons=[dict(seed=r["seed"], reasons=r["episodes"][0]["student_termination_reasons"])
                         for r in reports if r["student_failure_episodes"]],
        all_student=aggregate_metrics(reports, "all_student"),
        constant_command_window=aggregate_metrics(reports, "constant_command_window"),
    )


def flat_row(result):
    row = dict(case=result["case"]["name"], axis=result["case"]["axis"], command=result["case"]["value"])
    if "command_distribution" in result["case"]:
        row["command_distribution"] = result["case"]["command_distribution"]
    command = result["case"].get("command")
    row.update({"command_" + a: command[i] if command is not None else None for i, a in enumerate(AXES)})
    if "height" in result["case"]:
        row["command_height"] = result["case"]["height"]
    for key in ("trials", "reached_student", "horizon_with_student", "teacher_failures", "teacher_timeouts", "student_failures",
                "minimum_student_duration_s", "mean_student_duration_s"):
        row[key] = result[key]
    for window in ("all_student", "constant_command_window"):
        value = result[window]
        row[window + "_trials"] = value["trials"]
        row[window + "_duration_s_total"] = value["duration_s_total"]
        for axis in value["axes"]:
            for name in ("target_mean", "command_mean", "measured_mean", "measured_mean_seed_sd", "bias", "mae", "rmse"):
                row[window + "_" + axis + "_" + name] = value["axes"][axis].get(name) if value["axes"][axis] else None
    return row


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(results, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "svg.fonttype": "none"})
    zero = next(r for r in results if r["case"]["axis"] == "stand")
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    drift_fig, drift_axes = plt.subplots(2, 3, figsize=(12, 7))
    for col, axis in enumerate(AXES):
        rows = sorted([zero] + [r for r in results if r["case"]["axis"] == axis], key=lambda r: r["case"]["value"])
        x = np.array([r["case"]["value"] for r in rows])
        m = [r["constant_command_window"]["axes"][axis] for r in rows]
        mean = [v["measured_mean"] if v else np.nan for v in m]
        sd = [(v["measured_mean_seed_sd"] or 0) if v else np.nan for v in m]
        unit = "rad/s" if axis == "wz" else "m/s"
        axes[0, col].plot(x, x, "--", color="#888888", label="Ideal tracking")
        axes[0, col].errorbar(x, mean, yerr=sd, fmt="o-", capsize=3, color="#0077BB", label="Mean +/- seed SD")
        for xi, value in zip(x, m):
            if value:
                axes[0, col].scatter([xi] * len(value["measured_mean_per_seed"]), value["measured_mean_per_seed"],
                                     color="#EE7733", s=12, zorder=4, alpha=.7)
        axes[0, col].set_title(axis + " sweep")
        axes[0, col].set_ylabel("Measured " + axis + " (" + unit + ")")
        axes[0, col].legend(fontsize=8)
        axes[1, col].plot(x, [v["rmse"] if v else np.nan for v in m], "o-", color="#EE7733")
        axes[1, col].set_ylabel("Tracking RMSE (" + unit + ")")
        axes[2, col].plot(x, [r["reached_student"] for r in rows], ":o", color="#888888", label="Reached Student")
        axes[2, col].plot(x, [r["horizon_with_student"] for r in rows], "o-", color="#009988", label="Reached horizon")
        axes[2, col].set_ylim(-.1, max(r["trials"] for r in rows) + .25)
        axes[2, col].set_yticks(range(max(r["trials"] for r in rows) + 1))
        axes[2, col].set_ylabel("Number of trials")
        axes[2, col].legend(fontsize=8)
        for a in axes[:, col]:
            a.set_xlabel("Command " + axis + " (" + unit + ")")
            a.grid(alpha=.2)
        for i, other in enumerate(a for a in AXES if a != axis):
            values = [r["constant_command_window"]["axes"][other] for r in rows]
            a = drift_axes[i, col]
            a.axhline(0, color="#888888", linestyle="--")
            a.errorbar(x, [v["measured_mean"] if v else np.nan for v in values],
                       yerr=[(v["measured_mean_seed_sd"] or 0) if v else np.nan for v in values],
                       fmt="o-", capsize=3, color="#0077BB")
            a.set_title(axis + " command: uncommanded " + other)
            a.set_ylabel("Mean " + other + (" (rad/s)" if other == "wz" else " (m/s)"))
            a.set_xlabel("Command " + axis + " (" + unit + ")")
            a.grid(alpha=.2)
    fig.suptitle("Velocity tracking across the command range | equal weight per seed", fontsize=14)
    fig.text(.5, .008, "Error bars: SD of per-seed means, not within-trial oscillation. RMSE uses unfiltered velocities.\n"
             "Constant-command window only; failure counts include trials ending before that window.", ha="center", fontsize=9)
    drift_fig.suptitle("Uncommanded-axis drift | command-stable window | mean +/- seed SD", fontsize=13)
    for figure, name, rect in ((fig, "response_curves", (0, .04, 1, .96)),
                              (drift_fig, "cross_axis_drift", (0, 0, 1, .94))):
        figure.tight_layout(rect=rect)
        for extension in ("png", "svg"):
            figure.savefig(directory / (name + "." + extension), dpi=450)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    directory = args.directory.resolve()
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    for seed in manifest["seeds"]:
        complete = json.loads((directory / ("seed_" + str(seed)) / "complete.json").read_text())
        if complete["manifest_sha256"] != manifest_hash or complete["cases"] != len(manifest["cases"]):
            raise ValueError("Incomplete or mismatched sweep seed: " + str(seed))
    results, trial_rows, all_reports = [], [], []
    for case in manifest["cases"]:
        reports = []
        for seed in manifest["seeds"]:
            report = json.loads((directory / ("seed_" + str(seed)) / (case["name"] + ".summary.json")).read_text())
            if report["seed"] != seed or report["case"] != case or report["incomplete_episodes"]:
                raise ValueError("Mismatched or incomplete trial")
            reports.append(report)
            all_reports.append(report)
            one = aggregate_case(case, [report])
            trial_rows.append(dict(seed=seed, **flat_row(one)))
        results.append(aggregate_case(case, reports))
    summary = dict(manifest=manifest, aggregation="Equal weight per seed with available measurements; RMSE=sqrt(mean(seed MSE)).",
                   caveat="Failed trials retained. Missing constant-command windows have null metrics; inspect window trial counts and survival.",
                   cases=results)
    if manifest.get("temporal_pose_amp"):
        distributions = []
        for name in sorted({c["command_distribution"] for c in manifest["cases"]}):
            case = dict(name=name, axis="distribution", value=0., command=None, command_distribution=name)
            result = aggregate_case(case, [r for r in all_reports if r["case"]["command_distribution"] == name])
            distributions.append(result)
        summary["command_distributions"] = distributions
        write_csv(directory / "command_distribution_summary.csv", [flat_row(r) for r in distributions])
    if manifest.get("decoupled_grasp") and manifest.get("mode") == "fixed":
        primary = {}
        moving_label = "velocity_only_locomotion" if manifest.get("stationary_height_only") else "nominal_height_locomotion"
        for stationary, label in ((True, "stationary_height"), (False, moving_label)):
            cohort = [r for r in all_reports if r["case"]["command_distribution"] == "in_distribution"
                      and (not any(r["case"]["command"])) == stationary]
            if cohort:
                if manifest.get("stationary_height_only") and not stationary:
                    # A full-Approach trial can end during the initial forced hold.
                    cohort = [dict(r, all_student=r["velocity_only_student"]) for r in cohort]
                primary[label] = aggregate_case(dict(name=label, axis="distribution", value=0., command=None), cohort)
        summary["primary_id"] = primary
    (directory / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_csv(directory / "sweep_summary.csv", [flat_row(r) for r in results])
    write_csv(directory / "individual_trials.csv", trial_rows)
    if manifest.get("height_command") or manifest.get("mode") == "mixed":
        overview = aggregate_case(dict(name="all", axis="all", value=0., command=None), all_reports)
        overview["aggregation_note"] = "Equal weight per available trial, not training-distribution weighted; failure and missing-window counts retained."
        (directory / "overview.json").write_text(json.dumps(overview, indent=2, allow_nan=False) + "\n")
        grouped = []
        if manifest.get("mode") in ("mixed", "sequence"):
            for seed in manifest["seeds"]:
                grouped.append(aggregate_case(dict(name="seed_" + str(seed), axis="seed", value=seed, command=None),
                                               [r for r in all_reports if r["seed"] == seed]))
            write_csv(directory / (manifest["mode"] + "_by_seed.csv"), [flat_row(r) for r in grouped])
        else:
            for height in sorted({c["height"] for c in manifest["cases"] if c["height"] is not None}):
                grouped.append(aggregate_case(dict(name="h_{:.6f}".format(height), axis="height", value=height,
                                                   command=None, height=height),
                                               [r for r in all_reports if r["case"]["height"] == height]))
            if grouped:
                write_csv(directory / "height_summary.csv", [flat_row(r) for r in grouped])
        print("Trials: {}; reached Student: {}; horizon: {}; Teacher failures/timeouts: {}/{}; Student failures: {}".format(
            overview["trials"], overview["reached_student"], overview["horizon_with_student"],
            overview["teacher_failures"], overview["teacher_timeouts"], overview["student_failures"]))
        for window in ("all_student", "constant_command_window"):
            print(window, "available trials:", overview[window]["trials"],
                  "RMSE:", {a: m["rmse"] if m else None for a, m in overview[window]["axes"].items()})
        if not args.no_plots:
            from height_sweep_figures import plot_sweep, plot_traces
            plot_sweep(results, grouped, manifest, directory / "figures")
            plot_traces(manifest, directory)
        print("Sweep report:", directory)
        return
    zero = next(r for r in results if r["case"]["axis"] == "stand")
    for axis in AXES:
        rows = sorted([zero] + [r for r in results if r["case"]["axis"] == axis], key=lambda r: r["case"]["value"])
        write_csv(directory / (axis + ".csv"), [flat_row(r) for r in rows])
        print("\n{}: command  measured_mean  RMSE  window_trials  reached_horizon".format(axis))
        for r in rows:
            m = r["constant_command_window"]["axes"][axis]
            print("{:+.2f}  {}  {}  {}/{}  {}/{}".format(
                r["case"]["value"], "{:+.4f}".format(m["measured_mean"]) if m else "NA",
                "{:.4f}".format(m["rmse"]) if m else "NA", r["constant_command_window"]["trials"],
                r["trials"], r["horizon_with_student"], r["trials"]))
    if not args.no_plots:
        plot_results(results, directory / "figures")
    print("\nSweep report:", directory)


if __name__ == "__main__":
    main()
