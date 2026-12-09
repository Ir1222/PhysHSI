"""Build comparison figures and grouped tables from the verified, compact trial measurements."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze_v4_refined_evaluation import write_csv


COLORS = {"V3": "#825190", "V4": "#007c83"}
SUITES = ("fixed", "mixed", "sequence", "grid", "cycles")


def value(s):
    if not s:
        return None
    if s in ("True", "False"):
        return s == "True"
    try:
        return float(s)
    except ValueError:
        return s


def table(path):
    with path.open() as f:
        return [{k: value(v) for k, v in row.items()} for row in csv.DictReader(f)]


def vals(rows, key):
    return np.asarray([x[key] for x in rows if x[key] is not None])


def mean(rows, key):
    v = vals(rows, key)
    return v.mean() if len(v) else None


def rms(rows, key):
    v = vals(rows, key)
    return float(np.sqrt(np.mean(v * v))) if len(v) else None


def subset(rows, **fields):
    return [r for r in rows if all(r[k] == v for k, v in fields.items())]


def summarize_fixed(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r["suite"], r["case"], r["policy"]), []).append(r)
    result = []
    for (suite, case, policy), group in groups.items():
        t = group[0]
        row = dict(
            suite=suite,
            case=case,
            policy=policy,
            vx=t["vx"],
            yaw=t["yaw"],
            height=t["height"],
            attempts=len(group),
            handoffs=sum(r["student"] for r in group),
            horizon=sum(r["outcome"] == "student_timeout" for r in group),
            steady_n=len(vals(group, "steady_wz_rmse")),
            drift_n=len(vals(group, "heading_deg")),
            drift_mean_deg=mean(group, "heading_deg"),
            lateral_mean_m=mean(group, "lateral_m"),
            steady_bilateral=mean(group, "steady_contact"),
        )
        for axis in ("vx", "vy", "wz", "height"):
            for metric in ("measured_mean", "mae", "rmse"):
                key = "steady_" + axis + "_" + metric
                row[key] = (rms if metric == "rmse" else mean)(group, key)
        result.append(row)
    return result


def save(fig, dest, name):
    fig.savefig(dest / name, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overview(dest, summary):
    outcomes = (
        ("student_timeout", "Reached 60 s", "#007c83"),
        ("student_failure", "Student failure", "#cb694d"),
        ("teacher_failure", "Teacher failure", "#55586b"),
        ("teacher_timeout", "Teacher timeout", "#c2c3cc"),
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.6, 1]}, constrained_layout=True
    )
    for i, suite in enumerate(SUITES):
        for j, p in enumerate(COLORS):
            s = summary[suite][p]
            y = 3 * i + j
            start = 0
            for key, label, color in outcomes:
                n = s["outcomes"].get(key, 0)
                width = n / s["n"]
                left.barh(y, width, left=start, height=0.8, color=color, label=label if y == 0 else None)
                if width > 0.07:
                    left.text(
                        start + width / 2,
                        y,
                        str(n),
                        ha="center",
                        va="center",
                        color="white" if key != "teacher_timeout" else "#222",
                        fontsize=8,
                    )
                start += width
    ticks = [i * 3 + j for i in range(len(SUITES)) for j in range(2)]
    left.set(
        yticks=ticks,
        yticklabels=[s + "  " + p for s in SUITES for p in COLORS],
        xlabel="Fraction of all first episodes",
        title="A   End of episode",
        xlim=(0, 1),
    )
    left.invert_yaxis()
    left.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8)
    for j, (p, color) in enumerate(COLORS.items()):
        y = np.arange(len(SUITES)) + (j - 0.5) * 0.25
        exposure = [summary[s][p]["steady_wz_rmse_n"] / summary[s][p]["n"] for s in SUITES]
        right.barh(y, exposure, height=0.23, color=color, label=p)
        for yy, s, x in zip(y, SUITES, exposure):
            g = summary[s][p]
            right.text(x + 0.013, yy, f'{g["steady_wz_rmse_n"]}/{g["n"]}', va="center", fontsize=8)
    right.set(
        yticks=range(len(SUITES)),
        yticklabels=SUITES,
        xlim=(0, 1.25),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        xlabel="Fraction with a constant-command window",
        title="B   Available tracking measurements",
    )
    right.invert_yaxis()
    right.legend(loc="lower right")
    save(fig, dest, "outcomes.png")


def errors(dest, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, axis, label in zip(
        axes.flat,
        ("vx", "vy", "wz", "height"),
        ("Forward (m/s)", "Lateral (m/s)", "Yaw (rad/s)", "Active height (cm)"),
    ):
        scale = 100 if axis == "height" else 1
        for j, (p, color) in enumerate(COLORS.items()):
            x = np.arange(len(SUITES)) + (j - 0.5) * 0.18
            for window, marker in (("all", "o"), ("steady", "s")):
                y = [summary[s][p][f"{window}_{axis}_rmse"] for s in SUITES]
                ax.scatter(
                    x,
                    np.asarray(y, dtype=float) * scale,
                    marker=marker,
                    edgecolor=color,
                    facecolor=color if window == "all" else "white",
                    s=40,
                    label=f"{p} {window}",
                    zorder=3,
                )
            for xx, s in zip(x, SUITES):
                y = (
                    np.asarray([summary[s][p][f"{w}_{axis}_rmse"] for w in ("all", "steady")], dtype=float)
                    * scale
                )
                ax.plot([xx, xx], y, color=color, lw=1)
        ax.set(xticks=range(len(SUITES)), xticklabels=SUITES, ylabel="RMSE", title=label, ylim=(0, None))
        ax.grid(axis="y", alpha=0.18)
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Tracking error   |   All Student frames and constant-command windows")
    save(fig, dest, "tracking.png")


def heatmaps(dest, grid):
    xs = sorted({r["vx"] for r in grid if r["yaw"]})
    ys = sorted({r["yaw"] for r in grid if r["yaw"]})
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.2), constrained_layout=True, sharex=True)
    for ax, p in zip(axes, COLORS):
        data = np.full((len(xs), len(ys)), np.nan)
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                (r,) = subset(grid, policy=p, vx=x, yaw=y)
                obs = r["steady_wz_measured_mean"]
                if obs is not None:
                    data[i, j] = obs - y
                label = f"{obs:+.2f}\n{r['steady_n']}/3" if obs is not None else "–\n0/3"
                ax.text(
                    j,
                    i,
                    label,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if obs is not None and abs(obs - y) > 0.65 else "#191d22",
                )
        cmap = plt.get_cmap("RdBu_r").copy()
        cmap.set_bad("#dedede")
        im = ax.imshow(data, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        ax.set(
            yticks=range(len(xs)),
            yticklabels=xs,
            ylabel="Forward command (m/s)",
            title=p,
            xticks=range(len(ys)),
            xticklabels=ys,
        )
    axes[-1].set_xlabel("Signed yaw command (rad/s)")
    fig.colorbar(im, ax=axes, label="Measured yaw minus command (rad/s)", shrink=0.8, extend="both")
    fig.suptitle("Turning response   |   Cell = mean measured yaw (rad/s) and steady trials / attempts")
    save(fig, dest, "turning.png")


def response(dest, rows):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.2), constrained_layout=True)
    panels = (
        ("steady_vx_measured_mean", "Measured forward velocity (m/s)"),
        ("steady_wz_measured_mean", "Signed yaw at zero command (rad/s)"),
        ("heading_deg", "Absolute heading change in 5 s (deg)"),
        ("lateral_m", "Max. lateral deviation in 5 s (m)"),
    )
    for ax, (key, label) in zip(axes.flat, panels):
        for j, (p, color) in enumerate(COLORS.items()):
            group = subset(rows, suite="grid", policy=p, yaw=0.0)
            xs = sorted({r["vx"] for r in group if r["vx"]})
            ys = []
            for x in xs:
                v = vals(subset(group, vx=x), key)
                ax.scatter(np.full(len(v), x + (j - 0.5) * 0.025), v, s=13, color=color, alpha=0.45)
                ys.append(v.mean() if len(v) else np.nan)
            ax.plot(xs, ys, "o-", ms=4, color=color, label=p)
        if key == "steady_vx_measured_mean":
            ax.plot(xs, xs, ls="--", color=".35", lw=1, label="Command")
        elif key == "steady_wz_measured_mean":
            ax.axhspan(-0.05, 0.05, color=".5", alpha=0.12)
            ax.axhline(0, c=".4", lw=0.8)
        elif key == "heading_deg":
            ax.axhline(10, ls="--", color=".35", lw=1, label="10° target")
        ax.set(xlabel="Straight-line velocity command (m/s)", ylabel=label)
        ax.grid(alpha=0.16)
        ax.legend(fontsize=8)
    fig.suptitle("Straight-line commands   |   Dots show available trials; lines show their means")
    save(fig, dest, "straight.png")


def heights(dest, rows, grid, segments):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.4), constrained_layout=True)
    a, b, c, d = axes.flat
    hs = sorted({r["height"] for r in grid if r["height"]})
    a.plot(hs, hs, "--", color=".4", label="Command")
    b.axhline(2, color=".4", ls="--", lw=1, label="2 cm target")
    mix = []
    for j, (p, color) in enumerate(COLORS.items()):
        fixed = sorted([r for r in grid if r["height"] and r["policy"] == p], key=lambda r: r["height"])
        a.plot(hs, [r["steady_height_measured_mean"] for r in fixed], "o-", label=p, color=color)
        b.plot(
            hs,
            [
                100 * r["steady_height_rmse"] if r["steady_height_rmse"] is not None else np.nan
                for r in fixed
            ],
            "o-",
            color=color,
            label=p,
        )
        for h in hs:
            v = vals(subset(rows, suite="grid", policy=p, height=h), "steady_height_measured_mean")
            a.scatter([h] * len(v), v, color=color, alpha=0.45, s=12)
        pos = np.arange(len(hs)) + (j - 0.5) * 0.32
        c.bar(pos, [r["horizon"] for r in fixed], width=0.31, color=color, label=p)
        bins = [[], [], []]
        for r in subset(segments, suite="mixed", policy=p, mode="height"):
            bins[int(r["height"] >= hs[0] + 0.025) + int(r["height"] >= hs[-1] - 0.025)].append(r)
        for idx, g in enumerate(bins):
            n = sum(x["steady_steps"] for x in g)
            mix.append(
                dict(
                    policy=p,
                    band=("LOW", "MID", "HIGH")[idx],
                    requests=len(g),
                    reached=sum(x["reached"] for x in g),
                    steady_segments=sum(x["steady_steps"] > 0 for x in g),
                    steps=int(n),
                    steady_rmse_cm=(
                        100 * np.sqrt(sum(x["steady_squared_height_error_m2"] for x in g) / n)
                        if n
                        else None
                    ),
                )
            )
        d.bar(np.arange(3) + (j - 0.5) * 0.32, [len(g) for g in bins], width=0.31, color=color, label=p)
    write_csv(dest / "mixed_height.csv", mix)
    a.set(
        ylabel="Measured pelvis height (m)",
        xlabel="Stationary target (m)",
        title="A   Static height response",
    )
    b.set(
        ylabel="Steady height RMSE (cm)",
        xlabel="Stationary target (m)",
        title="B   Applied-height tracking",
    )
    c.set(
        ylabel="First episodes reaching 60 s",
        xlabel="Stationary target (m)",
        yticks=range(4),
        xticks=np.arange(len(hs)),
        xticklabels=[f"{x:.3f}" for x in hs],
        title="C   Survival at each target (3 attempts)",
    )
    d.set(
        ylabel="Number of requested HEIGHT segments",
        xticks=range(3),
        xticklabels=("Low", "Mid", "High"),
        title="D   Actual height coverage in random mixed mode",
    )
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.15)
    save(fig, dest, "height.png")


def cycles(dest, traces, rows):
    fig, axes = plt.subplots(4, 2, figsize=(11, 8), sharex=True, sharey=True, constrained_layout=True)
    for i, program in enumerate(("L-H-L", "H-L-H", "F-H-L-H-F", "F-L-H-L-F")):
        for j, (p, color) in enumerate(COLORS.items()):
            ax = axes[i, j]
            ref = next((t for t in traces if t["program"] == program), None)
            if ref is None:
                ax.set_title(f"{p} · {program} · no Student trace")
                continue
            (r,) = subset(rows, suite="cycles", policy=p, seed=ref["seed"], env=ref["env"])
            trace = subset(traces, policy=p, program=program)
            if trace:
                t, h, cmd = np.array(trace[0]["samples"], dtype=float).T
                ax.plot(t, h, c=color, lw=1, label="Pelvis")
                ax.plot(t, cmd, c="black", lw=0.9, ls="--", label="Applied (active)")
            ax.set(
                xlim=(0, 60),
                ylabel="Pelvis height (m)",
                title=f"{p}  ·  {program}  ·  seed {ref['seed']}, env {ref['env']}  ·  {r['outcome'].replace('_',' ')}",
            )
            ax.axhspan(0.68577286, 0.78577286, color=".6", alpha=0.10)
            if i == 0 and trace:
                ax.legend(fontsize=8, loc="lower right")
    for ax in axes[-1]:
        ax.set_xlabel("Time since Student handoff (s)")
    fig.suptitle("Full-range height cycles   |   One matched pair per program, selected by shared exposure")
    save(fig, dest, "cycles.png")


def grid_groups(rows):
    groups = {
        "forward": lambda t: t["vx"] > 0 and t["yaw"] == 0,
        "backward": lambda t: t["vx"] < 0,
        "left": lambda t: t["yaw"] > 0,
        "right": lambda t: t["yaw"] < 0,
        "gentle": lambda t: abs(t["yaw"]) == 0.1,
        "height": lambda t: t["height"] is not None,
    }
    result = []
    for name, select in groups.items():
        g = [r for r in rows if r["suite"] == "grid" and select(r)]
        for p in COLORS:
            own = subset(g, policy=p)
            other = {(r["seed"], r["case"]): r for r in g if r["policy"] != p}
            steady = [r for r in own if r["steady_steps"]]
            paired = [r for r in steady if other[r["seed"], r["case"]]["steady_steps"]]
            drifts = vals(own, "heading_deg")
            result.append(
                dict(
                    group=name,
                    policy=p,
                    n=len(own),
                    horizon=sum(r["outcome"] == "student_timeout" for r in own),
                    steady_n=len(steady),
                    common_n=len(paired),
                    vx_rmse=rms(steady, "steady_vx_rmse"),
                    yaw_bias=mean(steady, "steady_wz_bias"),
                    yaw_mae=mean(steady, "steady_wz_mae"),
                    yaw_rmse=rms(steady, "steady_wz_rmse"),
                    common_yaw_rmse=rms(paired, "steady_wz_rmse"),
                    correct_turns=(
                        sum(r["yaw"] * r["steady_wz_measured_mean"] > 0 for r in steady)
                        if name in ("left", "right", "gentle")
                        else None
                    ),
                    drift_n=len(drifts),
                    drift_under_10=int((drifts < 10).sum()),
                    drift_deg=mean(own, "heading_deg"),
                    lateral_m=mean(own, "lateral_m"),
                    height_rmse_m=rms(steady, "steady_height_rmse"),
                )
            )
    return result


def programs_table(rows):
    data = []
    for suite in ("sequence", "cycles"):
        suite_rows = subset(rows, suite=suite)
        for program in sorted({r["program"] for r in suite_rows}):
            for p in COLORS:
                group = subset(suite_rows, policy=p, program=program)
                r = dict(
                    suite=suite,
                    program=program,
                    policy=p,
                    n=len(group),
                    handoffs=sum(t["student"] for t in group),
                    final_applied=sum(t["last_target_applied"] for t in group),
                    horizon=sum(t["outcome"] == "student_timeout" for t in group),
                    all_height_stages_tracked=(
                        sum(bool(t["height_stages_tracked"]) for t in group) if suite == "cycles" else None
                    ),
                )
                for direction in ("lower", "raise"):
                    r[direction + "_n"] = len(vals(group, direction + "_rmse_m"))
                    r[direction + "_rmse_m"] = rms(group, direction + "_rmse_m")
                    r[direction + "_contact"] = mean(group, direction + "_contact")
                data.append(r)
    return data


def program_results(dest, programs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, suite in zip(axes, ("sequence", "cycles")):
        rows = subset(programs, suite=suite)
        names = sorted({r["program"] for r in rows})
        for j, (p, color) in enumerate(COLORS.items()):
            for k, (metric, marker) in enumerate(
                (("final_applied", "o"), ("horizon", "s"), ("all_height_stages_tracked", "^"))
            ):
                if suite != "cycles" and metric == "all_height_stages_tracked":
                    continue
                data = [subset(rows, policy=p, program=prog)[0] for prog in names]
                x = np.arange(len(names)) + (j - 0.5) * 0.32 + (k - 1) * 0.07
                ax.scatter(
                    x,
                    [r[metric] for r in data],
                    marker=marker,
                    label=p + " " + metric.replace("_", " "),
                    color=color,
                    facecolor="white" if k == 1 else color,
                    s=48,
                )
        ax.set(
            xticks=range(len(names)),
            xticklabels=names,
            yticks=range(0, 10, 3),
            ylim=(-0.5, 9.7),
            ylabel="Trials out of 9 attempts",
            title="Standard sequences" if suite == "sequence" else "Full-range height cycles",
        )
        ax.grid(axis="y", alpha=0.18)
        ax.legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, dest, "transitions.png")


def turn_reversals(dest):
    traces = json.loads((dest / "turn_traces.json").read_text())
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for i, program in enumerate(("F-Lt-Rt", "F-Rt-Lt")):
        for j, (p, color) in enumerate(COLORS.items()):
            (t,) = subset(traces, policy=p, program=program)
            ax = axes[i, j]
            if t["samples"]:
                time, applied, measured = np.array(t["samples"]).T
                ax.plot(time, measured, color=color, label="Measured")
                ax.plot(time, applied, color="black", ls="--", label="Applied")
            ax.axhline(0, color=".6", lw=0.6)
            ax.set(
                xlim=(0, 60),
                xlabel="Student time (s)",
                ylabel="Signed yaw (rad/s)",
                title=f"{p}  ·  {program}  ·  seed {t['seed']}, env {t['env']}",
            )
            if t["samples"]:
                ax.legend(fontsize=8)
    fig.suptitle("Reversing turn direction   |   Mean over each 0.4 s of the recorded episode")
    save(fig, dest, "turn_reversals.png")


def command_response_lines(dest, grid):
    straight = [r for r in grid if r["yaw"] == 0 and r["vx"] != 0]
    turns = subset(grid, vx=0.6)
    standing = [r for r in grid if r["height"] is not None]
    panels = (
        (straight, "vx", "steady_vx_measured_mean", 1, "前后速度", "直行，负值为后退", "速度（m/s）",
         [-0.6, -0.3, 0, 0.3, 0.6, 0.9, 1.2]),
        (turns, "yaw", "steady_wz_measured_mean", 1, "左右转速", "前进命令固定为 0.6 m/s，负值为右转",
         "转速（rad/s）", [-0.7, -0.3, 0, 0.3, 0.7]),
        (standing, "height", "steady_height_measured_mean", 100, "骨盆高度", "原地站立", "高度（cm）",
         [69, 71, 73, 75, 77, 79]),
    )
    with plt.rc_context({"font.family": "sans-serif",
                         "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "Droid Sans Fallback",
                                             "DejaVu Sans"], "font.size": 11}):
        fig, axes = plt.subplots(1, 3, figsize=(13.6, 5.2))
        for ax, (rows, target, measured, scale, title, condition, unit, ticks) in zip(axes, panels):
            commands = [r[target] * scale for r in rows]
            ax.plot([min(commands), max(commands)], [min(commands), max(commands)],
                    "--", color="#747980", lw=1.8, label="理想跟踪")
            for policy, marker in (("V3", "o"), ("V4", "s")):
                points = sorted(subset(rows, policy=policy), key=lambda r: r[target])
                x = [r[target] * scale for r in points]
                y = [r[measured] * scale if r[measured] is not None else np.nan for r in points]
                ax.plot(x, y, color=COLORS[policy], marker=marker, lw=2.3, ms=5.5, label=policy)
            ax.set(xticks=ticks, yticks=ticks, xlabel="指令" + unit, ylabel="实测" + unit)
            low = min(ax.get_xlim()[0], ax.get_ylim()[0])
            high = max(ax.get_xlim()[1], ax.get_ylim()[1])
            ax.set(xlim=(low, high), ylim=(low, high), aspect="equal")
            ax.set_title(title, fontsize=17, pad=30)
            ax.text(0.5, 1.028, condition, transform=ax.transAxes, ha="center", fontsize=10, color="#4c5054")
            ax.grid(alpha=0.16)
            ax.spines[["top", "right"]].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=3, frameon=False)
        fig.subplots_adjust(left=0.062, right=0.99, top=0.84, bottom=0.22, wspace=0.30)
        save(fig, dest, "command_response.png")


def render(dest):
    rows = table(dest / "trials.csv")
    segments = table(dest / "command_segments.csv")
    summary = json.loads((dest / "comparison.json").read_text())["suites"]
    fixed = summarize_fixed([r for r in rows if r["suite"] in ("fixed", "grid")])
    write_csv(dest / "fixed_commands.csv", fixed)
    programs = programs_table(rows)
    write_csv(dest / "programs.csv", programs)
    program_results(dest, programs)
    write_csv(dest / "grid_groups.csv", grid_groups(rows))
    grid = subset(fixed, suite="grid")
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "legend.frameon": False}
    )
    command_response_lines(dest, grid)
    overview(dest, summary)
    errors(dest, summary)
    heatmaps(dest, grid)
    response(dest, rows)
    turn_reversals(dest)
    heights(dest, rows, grid, segments)
    cycles(dest, json.loads((dest / "cycle_traces.json").read_text()), rows)
