"""Validate paired command/state identities and summarize all first trials, including failures."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.ndimage import median_filter

from frozen_carry_benchmark import (
    CASES,
    COLUMNS,
    DT,
    MODELS,
    ROOT,
    SLOTS,
    TEACHER_HASH,
    commands,
    digest,
)

OUTPUT = ROOT / "evaluation/four_frozen_students"
SEEDS = (1, 2, 3)
INDEX = {name: i for i, name in enumerate(COLUMNS)}


def table(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mean(x):
    return float(np.mean(x)) if len(x) else None


def cycles(stance):
    # Whole same-foot touchdown-to-touchdown periods, with observed swing on both ends.
    filt = median_filter(stance.astype(np.int8), size=5, mode="nearest")
    on = np.flatnonzero(np.diff(filt) == 1) + 1
    return np.diff(on) * DT


def common_plateau(applied, final_target, min_length, columns):
    """Use only the same post-settling ticks available in every supported policy."""
    on = np.isclose(applied[:min_length, columns], final_target[columns], atol=1e-6, rtol=0).all(axis=1)
    start = (np.flatnonzero(~on)[-1] + 1 if (~on).any() else 0) + 50
    return slice(min(start, min_length), min_length)


def measure(data, goal, axis):
    a = {key: data[:, j].astype(np.float64) for j, key in enumerate(COLUMNS)}
    n = len(data)
    result = dict(
        frames=n,
        seconds=n * DT,
        drop=int(a["reason"][-1]) & 1,
        reason=int(a["reason"][-1]),
        bilateral=mean(a["contact"]),
        tilt_mean_deg=mean(np.rad2deg(a["tilt"])),
        tilt_sd_deg=float(np.std(np.rad2deg(a["tilt"]))),
        box_omega_rms=float(np.sqrt(np.mean(a["box_omega"] ** 2))),
    )
    for name, cmd in (("vx", "cmd_vx"), ("vy", None), ("yaw", "cmd_yaw"), ("height", "cmd_h")):
        if name == "height" and axis != "height":
            continue
        err = a[name] - (a[cmd] if cmd else 0.0)
        result[name + "_mse"] = mean(err**2)
        result[name + "_signed_error"] = mean(err)
        result[name + "_mean"] = mean(a[name])
    # The first action change is Teacher -> Student, and a phase boundary is not a within-phase pair.
    result["difference_frames"] = max(n - 1, 0)
    for key in ("acc", "action_rate"):
        result[key + "_mse"] = mean(a[key + "_mse"][1:])
    slips = data[1:, [INDEX["slip_l"], INDEX["slip_r"]]].ravel()
    slips = slips[np.isfinite(slips)]
    result.update(foot_samples=len(slips), slip_ms=mean(slips))
    cmd = data[:, [INDEX["cmd_vx"], INDEX["cmd_yaw"], INDEX["cmd_h"]]]
    moving = goal[:, 0] != 0.0
    gait = []
    # Compute intervals only inside one moving target segment; never bridge a stop/reversal.
    splits = np.flatnonzero(np.any(goal[1:, :2] != goal[:-1, :2], axis=1)) + 1
    for ids in np.split(np.arange(n), splits):
        if len(ids) and moving[ids[0]]:
            for foot in ("stance_l", "stance_r"):
                gait.extend(cycles(a[foot][ids]))
    result.update(gait_cycles=len(gait), gait_s=mean(gait))
    if axis in ("speed", "turn", "height"):
        # Earliest uninterrupted final-target plateau, then discard the first second.
        columns = [0, 1, 2] if axis == "height" else [0, 1]
        on = np.all(np.isclose(cmd[:, columns], goal[-1:, columns], rtol=0, atol=1e-6), axis=1)
        # Compare to the actual CASE target later (an early death during warmup has no steady window).
        start = (np.flatnonzero(~on)[-1] + 1 if (~on).any() else 0) + 50
        if start < n:
            result["steady_frames"] = n - start
            for key in ("vx", "vy", "yaw", "height") if axis == "height" else ("vx", "vy", "yaw"):
                result["steady_" + key] = mean(a[key][start:])
            if axis == "speed" and start + 250 < n:
                angle = np.unwrap(a["heading"][start : start + 251])
                result["drift5_deg"] = float(np.rad2deg(angle[-1] - angle[0]))
    return result


def aggregate(rows):
    started = [r for r in rows if r.get("frames", 0) > 0]

    def weighted(key, weight="frames", root=False):
        pairs = [(r[key], r[weight]) for r in started if r.get(key) is not None and r[weight]]
        if not pairs:
            return None
        v, w = zip(*pairs)
        res = np.average(v, weights=w)
        return float(np.sqrt(res) if root else res)

    def equal(key):
        return mean([r[key] for r in started if r.get(key) is not None])

    failed = sum(r["outcome"] == "student_failure" for r in rows)
    d = dict(
        scheduled_n=len(rows),
        unsupported_n=sum(r["outcome"] == "unsupported" for r in rows),
        teacher_fail_n=sum(r["outcome"] == "teacher_failure" for r in rows),
        teacher_timeout_n=sum(r["outcome"] == "teacher_timeout" for r in rows),
        student_n=len(started),
        fail_n=failed,
        survive_n=len(started) - failed,
        survival=(len(started) - failed) / len(started) if started else None,
        mean_observed_s=equal("seconds"),
        student_frames=sum(r["frames"] for r in started),
        steady_n=sum(bool(r.get("steady_frames")) for r in started),
        steady_frames=sum(r.get("steady_frames", 0) for r in started),
    )
    for name in ("vx", "vy", "yaw", "height"):
        d[name + "_rmse"] = weighted(name + "_mse", root=True)
        d[name + "_mean"] = weighted(name + "_mean")
        d["steady_" + name] = equal("steady_" + name)
    d.update(
        signed_yaw_error=weighted("yaw_signed_error"),
        drift5_n=sum("drift5_deg" in r for r in started),
        drift5_signed_deg=equal("drift5_deg"),
        drift5_abs_deg=mean([abs(r["drift5_deg"]) for r in started if "drift5_deg" in r]),
        bilateral=weighted("bilateral"),
        drop_n=sum(r["drop"] for r in started),
        drop_rate=equal("drop"),
        tilt_mean_deg=weighted("tilt_mean_deg"),
        mean_trial_tilt_sd_deg=equal("tilt_sd_deg"),
        box_omega_rms=weighted("box_omega_mse", root=True),
        diff_frames=sum(r["difference_frames"] for r in started),
        joint_acc_rms=weighted("acc_mse", "difference_frames", True),
        action_rate_rms=weighted("action_rate_mse", "difference_frames", True),
        stance_foot_pairs=sum(r["foot_samples"] for r in started),
        foot_slip_ms=weighted("slip_ms", "foot_samples"),
        gait_n=sum(r["gait_cycles"] for r in started),
        gait_trial_n=sum(r["gait_cycles"] > 0 for r in started),
        gait_period_s=weighted("gait_s", "gait_cycles"),
    )
    for key in ("vx", "vy", "yaw", "height"):
        d[key + "_frames"] = sum(r["frames"] for r in started if key + "_mse" in r)
    return d


def analyze(work, out, banks):
    out.mkdir(parents=True, exist_ok=True)
    archive = out / "handoffs"
    archive.mkdir(exist_ok=True)
    manifest = dict(
        teacher_sha256=TEACHER_HASH,
        dt_s=DT,
        seeds=SEEDS,
        checkpoints={
            model: dict(path=name, training_commit=commit, actor_obs=dim, sha256=sha)
            for model, (name, commit, dim, sha) in MODELS.items()
        },
        evaluation_base_commit="0d474738f4cd52701a57c1f0686b4bb3363df679",
        teacher_budget_s=20,
        fixed_student_horizon_s=10,
        sequence_student_horizon_s=15,
        handoffs={},
        raw_traces={},
        pairs_validated=True,
    )
    trials, stages = [], []
    indexed_trials = {}
    matched = {(axis, value, model): [] for axis, value in CASES for model in MODELS}
    for seed in SEEDS:
        path = banks / ("handoffs_%d.npz" % seed)
        if path.resolve() != (archive / path.name).resolve():
            shutil.copyfile(path, archive / path.name)
        bank = np.load(path, allow_pickle=False)
        bank_hash = digest(path)
        assert int(bank["seed"]) == seed and str(bank["teacher"]) == TEACHER_HASH
        manifest["handoffs"][seed] = dict(
            sha256=bank_hash,
            scene_hash=str(bank["scene"]),
            scheduled=len(SLOTS),
            gated=int(sum(bank["result"] == 1)),
            teacher_failure=int(sum(bank["result"] == -1)),
            teacher_timeout=int(sum(bank["result"] == 0)),
        )
        reference = commands(bank["pelvis_h"], "V1H")[1]
        traces = {}
        for model in MODELS:
            source = work / ("%s_%d.npz" % (model, seed))
            saved = np.load(source, allow_pickle=False)
            assert (
                str(saved["bank_hash"]) == bank_hash
                and str(saved["checkpoint_hash"]) == MODELS[model][3]
            )
            assert (
                str(saved["model"]) == model
                and int(saved["seed"]) == seed
                and list(saved["columns"]) == COLUMNS
            )
            manifest["raw_traces"][source.name] = digest(source)
            goal, tape = commands(bank["pelvis_h"], model)
            data, length = saved["data"], saved["length"]
            traces[model] = (data, length)
            assert np.array_equal(tape[:, :, :2], reference[:, :, :2])
            if model != "V1":
                enabled = tape[:, :, 2] != 0.0
                assert np.array_equal(tape[:, :, 2][enabled], reference[:, :, 2][enabled])
            for slot, (axis, value) in enumerate(SLOTS):
                row = dict(
                    policy=model,
                    seed=seed,
                    slot=slot,
                    case=axis,
                    value=value,
                    gate_step=int(bank["gate_step"][slot]),
                    horizon_s=15 if axis == "sequence" else 10,
                )
                trials.append(row)
                indexed_trials[model, seed, slot] = row
                n = int(length[slot])
                if axis == "height" and model == "V1":
                    assert n == 0
                    row["outcome"] = "unsupported"
                    continue
                if bank["result"][slot] != 1:
                    assert n == 0
                    row["outcome"] = (
                        "teacher_failure" if bank["result"][slot] == -1 else "teacher_timeout"
                    )
                    continue
                assert 0 < n <= round(row["horizon_s"] / DT)
                a = data[:n, slot]
                assert np.isfinite(a[:, :12]).all() and np.isfinite(a[:, 14:]).all()
                loaded = a[:, 10:12].astype(bool)
                valid_pairs = np.zeros_like(loaded)
                valid_pairs[1:] = loaded[1:] & loaded[:-1]
                assert np.array_equal(np.isfinite(a[:, 12:14]), valid_pairs)
                assert np.array_equal(a[:, 14:17], tape[:n, slot])
                assert not a[:-1, INDEX["done"]].any()
                failed = bool(a[-1, INDEX["done"]])
                assert failed or n == round(row["horizon_s"] / DT)
                assert not int(a[-1, INDEX["reason"]]) & 32
                row["outcome"] = "student_failure" if failed else "student_horizon"
                row.update(measure(a, goal[:n, slot], axis))
                row["box_omega_mse"] = row["box_omega_rms"] ** 2
                if axis != "sequence" and not np.array_equal(goal[n - 1, slot], goal[-1, slot]):
                    for key in list(row):
                        if key.startswith("steady_") or key == "drift5_deg":
                            del row[key]
                if axis == "sequence":
                    for stage in range(5):
                        start, end = stage * 150, (stage + 1) * 150
                        sub = dict(
                            policy=model,
                            seed=seed,
                            slot=slot,
                            value=value,
                            stage=stage + 1,
                            entered=n > start,
                            completed=n >= end and not (failed and n == end),
                        )
                        if n > start:
                            sub.update(
                                measure(a[start:end], goal[start : min(n, end), slot], "sequence")
                            )
                        stages.append(sub)
        for slot, (axis, value) in enumerate(SLOTS):
            if axis == "sequence":
                continue
            supported = [model for model in MODELS if axis != "height" or model != "V1"]
            n = min(traces[model][1][slot] for model in supported)
            columns = [0, 1, 2] if axis == "height" else [0, 1]
            selection = common_plateau(reference[:, slot], reference[-1, slot], n, columns)
            if selection.start == selection.stop:
                continue
            for model in supported:
                a = traces[model][0][selection, slot]
                key = {"speed": "vx", "turn": "yaw", "height": "height"}[axis]
                response = float(a[:, INDEX[key]].mean(dtype=np.float64))
                indexed_trials[model, seed, slot].update(
                    paired_steady_frames=len(a), paired_response=response
                )
                matched[axis, value, model].append((len(a), response))
    per_case = []
    groups = []
    for model in MODELS:
        own = [r for r in trials if r["policy"] == model]
        for axis, value in CASES:
            case_rows = [r for r in own if r["case"] == axis and r["value"] == value]
            pairs = matched[axis, value, model]
            per_case.append(
                dict(
                    policy=model,
                    case=axis,
                    value=value,
                    **aggregate(case_rows),
                    paired_steady_n=len(pairs),
                    paired_steady_frames=sum(n for n, _ in pairs),
                    paired_response=mean([v for _, v in pairs]),
                )
            )
        for group in ("common", "speed", "turn", "height", "sequence"):
            selected = [
                r for r in own if (r["case"] != "height" if group == "common" else r["case"] == group)
            ]
            groups.append(dict(policy=model, group=group, **aggregate(selected)))
    table(out / "trials.csv", trials)
    table(out / "command_metrics.csv", per_case)
    table(out / "group_metrics.csv", groups)
    table(out / "sequence_stages.csv", stages)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return per_case, groups


def plot(out, rows):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager

    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    # CJK TTC index 0 also covers the simplified Chinese labels used here.
    if not font.exists():
        raise RuntimeError("Install fonts-noto-cjk to render the Chinese figures")
    fontManager.addfont(str(font))
    plt.rcParams.update(
        {"font.family": FontProperties(fname=str(font)).get_name(), "axes.unicode_minus": False}
    )
    colors = ["#465a7e", "#ad6724", "#8155a2", "#007a70"]
    legends = ["V1", "V1 + 高度", "V3", "V4"]
    for axis, name, key, unit, title in [
        ("speed", "speed", "vx", "m/s", "前进与后退速度"),
        ("turn", "turning", "yaw", "rad/s", "前进时的左右转向  ·  vx = 0.6 m/s"),
        ("height", "height", "height", "cm", "静止时的骨盆高度"),
    ]:
        scale = 100 if axis == "height" else 1
        xs = np.array([v * scale for a, v in CASES if a == axis])
        fig, ax = plt.subplots(figsize=(8, 5.2))
        fig.subplots_adjust(bottom=0.24, top=0.88, left=0.13, right=0.97)
        ax.plot(xs, xs, "--", color="#53565a", lw=1.6, label="理想跟踪", zorder=0)
        for i, (model, label) in enumerate(zip(MODELS, legends)):
            if axis == "height" and model == "V1":
                continue
            subset = [r for r in rows if r["policy"] == model and r["case"] == axis]
            ys = [
                r["paired_response"] * scale if r["paired_response"] is not None else np.nan
                for r in subset
            ]
            ax.plot(
                xs,
                ys,
                marker=["o", "s", "^", "D"][i],
                ls="-",
                linewidth=2.0,
                ms=5.5,
                color=colors[i],
                label=label,
            )
        if axis == "height":
            ax.set_xticks(xs)
            ax.set_xticklabels(["%.1f" % x for x in xs])
        else:
            ax.set_xticks(xs)
            ax.axhline(0, color="#d5d8db", lw=0.9, zorder=0)
        ax.set(xlabel=f"目标（{unit}）", ylabel=f"实测（{unit}）", title=title)
        ax.grid(axis="y", alpha=0.22)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="best", ncol=2, frameon=True, fontsize=9)
        fig.text(
            0.13,
            0.08,
            "同一起点、同一时间段。指令到位 1 秒后，取各策略均有记录的区间；每次试验等权。",
            fontsize=9,
        )
        note = (
            "原版 V1 无高度输入。"
            if axis == "height"
            else ("负值为右转，正值为左转。" if axis == "turn" else "负值为后退，正值为前进。")
        )
        counts = [str(r["paired_steady_n"]) for r in rows if r["policy"] == "V4" and r["case"] == axis]
        fig.text(
            0.13,
            0.035,
            note + "横轴从左至右的配对试次数：" + " / ".join(counts) + "。",
            fontsize=9,
            color="#46505a",
        )
        fig.savefig(out / (name + ".png"), dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "experiments/four_frozen_carry")
    parser.add_argument("--banks", type=Path)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--plots-only", action="store_true", help="Redraw from the committed per-command CSV")
    args = parser.parse_args()
    if args.plots_only:
        with (args.out / "command_metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row["paired_response"] = float(row["paired_response"]) if row["paired_response"] else None
    else:
        rows, _ = analyze(args.work, args.out, args.banks or args.work)
    plot(args.out, rows)
