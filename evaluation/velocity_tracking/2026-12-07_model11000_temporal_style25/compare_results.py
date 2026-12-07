"""Reproduce comparisons from archived individual_trials.csv; no simulator needed.

Run from any directory: python compare_results.py
Uses the identical legacy fixed grid and preserves failures / missing windows.
Mixed results use each policy's own training distribution and are not paired.
"""
import csv
import hashlib
import json
import math
from archive_results import normalize_generated_text
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "2026-12-05_model20000_height"
WINDOWS = ("all_student", "constant_command_window")
AXES = ("vx", "vy", "wz", "height")
COUNTS = ("reached_student", "horizon_with_student", "teacher_failures",
          "teacher_timeouts", "student_failures")


def load(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def group(row):
    vx, vy, yaw = (float(row["command_" + a]) for a in AXES[:3])
    assert vy == 0
    if yaw == 0:
        return "stand" if vx == 0 else "forward" if vx > 0 else "backward"
    if vx == 0:
        return "turn_in_place"
    if vx < 0:
        return "backward_turn"
    return "forward_turn_id" if .4 <= vx <= 1. else "forward_turn_ood"


def aggregate(rows, window):
    available = [r for r in rows if int(r[window + "_trials"]) == 1]
    out = dict(trials=len(rows), available_trials=len(available),
               **{k: sum(int(r[k]) for r in rows) for k in COUNTS})
    for axis in AXES:
        for metric in ("rmse", "mae", "bias", "measured_mean"):
            values = [float(r[window + "_" + axis + "_" + metric]) for r in available]
            out[axis + "_" + metric] = (None if not values else
                math.sqrt(sum(v * v for v in values) / len(values)) if metric == "rmse"
                else sum(values) / len(values))
    return out


def key(row):
    return (int(row["seed"]), row["case"])


def main():
    rows = []
    provenance = {}
    groups = {"all": lambda r: True,
              "in_distribution": lambda r: group(r) in ("stand", "forward", "backward", "forward_turn_id"),
              "ood": lambda r: group(r) in ("turn_in_place", "backward_turn", "forward_turn_ood")}
    for name in ("stand", "forward", "backward", "forward_turn_id", "turn_in_place", "backward_turn", "forward_turn_ood"):
        groups[name] = lambda r, name=name: group(r) == name
    data = {}
    for mode in ("fixed", "mixed"):
        data[mode] = {}
        for label, directory in (("old_model20000", BASELINE), ("temporal_style25_model11000", HERE)):
            source = directory / mode / "individual_trials.csv"
            provenance[str(source.relative_to(HERE.parent))] = hashlib.sha256(source.read_bytes()).hexdigest()
            values = load(source)
            data[mode][label] = values
            # Independent aggregation of the CSV must reproduce the framework JSON.
            overview = json.loads((directory / mode / "overview.json").read_text())
            for window in WINDOWS:
                all_metrics = aggregate(values, window)
                for count in COUNTS:
                    assert all_metrics[count] == overview[count]
                assert all_metrics["available_trials"] == overview[window]["trials"]
                for axis in AXES:
                    assert math.isclose(all_metrics[axis + "_rmse"],
                        overview[window]["axes"][axis]["rmse"], abs_tol=1e-12)
                for name, select in (groups.items() if mode == "fixed" else [("own_training_distribution", lambda r: True)]):
                    selected = [r for r in values if select(r)]
                    rows.append(dict(mode=mode, population="all_available", group=name,
                                     model=label, window=window, **aggregate(selected, window)))
    fixed = data["fixed"]
    old, new = fixed["old_model20000"], fixed["temporal_style25_model11000"]
    old_map, new_map = ({key(r): r for r in values} for values in (old, new))
    assert len(old_map) == len(old) and len(new_map) == len(new) and old_map.keys() == new_map.keys()
    for k in old_map:
        for axis in AXES:
            assert float(old_map[k]["command_" + axis]) == float(new_map[k]["command_" + axis])
        expected = "in_distribution" if groups["in_distribution"](new_map[k]) else "ood"
        assert new_map[k]["command_distribution"] == expected
    for window in WINDOWS:
        common = {k for k in old_map if int(old_map[k][window + "_trials"]) and int(new_map[k][window + "_trials"])}
        for name, select in groups.items():
            for label, values in fixed.items():
                selected = [r for r in values if key(r) in common and select(r)]
                rows.append(dict(mode="fixed", population="common_available_case_seed", group=name,
                                 model=label, window=window, **aggregate(selected, window)))
    with (HERE / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "comparison.json").write_text(json.dumps(dict(
        baseline=str(BASELINE.relative_to(HERE.parent)),
        source_sha256=provenance,
        fixed_case_seed_targets_identical=True,
        independent_aggregation_matches_both_overviews=True,
        fixed_trials_per_model=len(old),
        aggregation="Equal weight per available case/seed; RMSE=sqrt(mean(trial RMSE^2)).",
        limitations=["Missing windows retained in all_available counts and excluded from metric averages.",
                     "Common-available comparisons condition on both policies yielding a window; they do not remove survival bias.",
                     "Same fixed grid/seeds does not guarantee identical Teacher or physics trajectories.",
                     "Mixed command distributions differ; mixed results are not controlled paired comparisons.",
                     "Training iteration, command distribution, AMP history and style weights differ; this is not an AMP ablation."],
        results=rows), indent=2, allow_nan=False) + "\n")
    plot(rows)
    print("Matched fixed grid:", len(old), "trials/model; both overview aggregations verified")


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
    categories = ("all", "in_distribution", "ood")
    labels = ("Full grid", "In distribution", "OOD")
    for row_index, population in enumerate(("all_available", "common_available_case_seed")):
        for col, (metric, unit, scale) in enumerate((("vx_rmse", "m/s", 1), ("wz_rmse", "rad/s", 1), ("height_rmse", "cm", 100))):
            ax = axes[row_index, col]
            for offset, model, color, label in ((-.19, "old_model20000", "#999999", "Pose v1 / 20000"),
                                                (.19, "temporal_style25_model11000", "#0077BB", "Temporal style2.5 / 11000")):
                records = [next(r for r in rows if r["mode"] == "fixed" and r["population"] == population
                    and r["window"] == "constant_command_window" and r["model"] == model
                    and r["group"] == category) for category in categories]
                bars = ax.bar([i + offset for i in range(3)], [r[metric] * scale for r in records], .36,
                              color=color, label=label)
                for bar, record in zip(bars, records):
                    ax.annotate("n=" + str(record["available_trials"]),
                        (bar.get_x() + bar.get_width()/2, bar.get_height()), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8)
            ax.set_xticks(range(3), labels)
            ax.set_ylabel(metric + " (" + unit + ")")
            ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
            ax.set_title("All available windows" if row_index == 0 else "Both models have a window")
            if row_index == 0 and col == 0:
                ax.legend(fontsize=8, loc="upper left")
    figure.suptitle("Same fixed command grid, seeds 1/2/3, 60 s; joint stable windows\n"
                    "Failure and missing-window counts are reported separately")
    directory = HERE / "figures"
    directory.mkdir(exist_ok=True)
    figure.savefig(directory / "fixed_comparison.png", dpi=250)
    figure.savefig(directory / "fixed_comparison.svg")
    normalize_generated_text(directory / "fixed_comparison.svg")
    plt.close(figure)


if __name__ == "__main__":
    main()
