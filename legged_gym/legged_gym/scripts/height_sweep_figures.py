"""Plots for fixed vx/yaw/height factorial grids and native mixed trials."""
import numpy as np


COLORS = ("#0077BB", "#EE7733", "#009988", "#CC3311", "#AA4499")


def metric(result, axis, name="rmse", window="constant_command_window"):
    value = result[window]["axes"].get(axis)
    return value[name] if value else np.nan


def save(figure, directory, name):
    import matplotlib.pyplot as plt
    figure.tight_layout()
    for suffix in ("png", "svg"):
        figure.savefig(directory / (name + "." + suffix), dpi=450, bbox_inches="tight")
    plt.close(figure)


def plot_sweep(results, grouped, manifest, directory):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "svg.fonttype": "none"})
    if manifest.get("mode") in ("mixed", "sequence"):
        names = list(grouped[0]["all_student"]["axes"])
        fig, axes = plt.subplots(1, len(names), figsize=(3 * len(names), 3.5), squeeze=False)
        for ax, name in zip(axes[0], names):
            ax.bar([str(r["case"]["value"]) for r in grouped],
                   [metric(r, name, window="all_student") for r in grouped], color=COLORS[0])
            ax.set(xlabel="Seed", ylabel="RMSE (" + ("m" if name == "height" else "rad/s" if name == "wz" else "m/s") + ")",
                   title=name + " | all Student steps")
        save(fig, directory, manifest["mode"] + "_tracking")
        return

    heights = sorted({r["case"]["height"] for r in results}, key=lambda h: -1. if h is None else h)
    vx_values = sorted({r["case"]["command"][0] for r in results})
    wz_values = sorted({r["case"]["command"][2] for r in results})
    lookup = {(r["case"]["height"], *r["case"]["command"][::2]): r for r in results}
    specs = [("vx", "vx RMSE (m/s)"), ("wz", "Yaw RMSE (rad/s)"),
             ("height", "Height RMSE (m)"), ("survival", "Horizon / all trials")]
    fig, axes = plt.subplots(len(heights), 4, figsize=(15, 3 * len(heights)), squeeze=False)
    for col, (name, label) in enumerate(specs):
        values = [metric(r, name) for r in results] if name != "survival" else [1.]
        vmax = max([v for v in values if np.isfinite(v)] or [1.])
        for row, height in enumerate(heights):
            matrix = np.full((len(wz_values), len(vx_values)), np.nan)
            for y, wz in enumerate(wz_values):
                for x, vx in enumerate(vx_values):
                    r = lookup.get((height, vx, wz))
                    if r is None:
                        continue  # A temporal ID/OOD subset need not be Cartesian.
                    matrix[y, x] = (r["horizon_with_student"] / r["trials"] if name == "survival" else metric(r, name))
            ax = axes[row, col]
            im = ax.imshow(np.ma.masked_invalid(matrix), origin="lower", aspect="auto", cmap="viridis",
                           vmin=0, vmax=vmax)
            ax.set_xticks(range(len(vx_values)))
            ax.set_xticklabels(["{:g}".format(x) for x in vx_values], rotation=45)
            ax.set_yticks(range(len(wz_values)))
            ax.set_yticklabels(["{:g}".format(x) for x in wz_values])
            ax.set(xlabel="vx command (m/s)", ylabel="Yaw command (rad/s)",
                   title=("Velocity only" if height is None else "h={:.4f} m".format(height)) + " | " + label)
            fig.colorbar(im, ax=ax, shrink=.8)
    fig.suptitle("Fixed-command grid | joint command-stable window | blank = no usable window\n"
                 "Failure trials retained; horizon fraction also includes Teacher failures", y=1.015)
    save(fig, directory, "height_velocity_heatmaps")

    if (None in heights or 0. not in vx_values or 0. not in wz_values or
            any((h, vx, 0.) not in lookup for h in heights for vx in vx_values) or
            any((h, 0., wz) not in lookup for h in heights for wz in wz_values)):
        return  # A custom grid need not contain pure-axis slices.

    fig, axes = plt.subplots(3, 2, figsize=(12, 10), squeeze=False)
    for col, (name, index) in enumerate((("vx", 0), ("wz", 2))):
        values = vx_values if index == 0 else wz_values
        axes[0, col].plot(values, values, "--", color="#888888", label="Ideal")
        for j, height in enumerate(heights):
            rows = [lookup[height, x if index == 0 else 0., x if index == 2 else 0.] for x in values]
            color = COLORS[j % len(COLORS)]
            axes[0, col].errorbar(values, [metric(r, name, "measured_mean") for r in rows],
                                  yerr=[metric(r, name, "measured_mean_seed_sd") or 0 for r in rows],
                                  fmt="o-", capsize=2, color=color, label="h={:.4f}".format(height))
            axes[1, col].plot(values, [metric(r, name) for r in rows], "o-", color=color)
            axes[2, col].plot(values, [r["horizon_with_student"] / r["trials"] for r in rows], "o-", color=color)
        unit = "m/s" if index == 0 else "rad/s"
        axes[0, col].set_ylabel("Measured mean +/- seed SD (" + unit + ")")
        axes[0, col].legend(fontsize=7)
        axes[1, col].set_ylabel("RMSE (" + unit + ")")
        axes[2, col].set_ylabel("Horizon / all trials")
        axes[2, col].set_ylim(-.05, 1.05)
        for ax in axes[:, col]:
            ax.set_xlabel(name + " command (" + unit + ")")
            ax.grid(alpha=.2)
    fig.suptitle("Single velocity-axis slices at each height | other velocity commands = 0", y=1.01)
    save(fig, directory, "response_by_height")

    stand = [lookup[h, 0., 0.] for h in heights] if 0. in vx_values and 0. in wz_values else []
    if stand:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
        axes[0].plot(heights, heights, "--", color="#888888", label="Ideal")
        axes[0].errorbar(heights, [metric(r, "height", "measured_mean") for r in stand],
                         yerr=[metric(r, "height", "measured_mean_seed_sd") or 0 for r in stand],
                         fmt="o-", color=COLORS[0], capsize=3, label="Mean +/- seed SD")
        axes[0].set_ylabel("Measured pelvis height (m)")
        axes[0].legend(fontsize=8)
        axes[1].plot(heights, [metric(r, "height") for r in stand], "o-", color=COLORS[1])
        axes[1].set_ylabel("Height RMSE (m)")
        axes[2].plot(heights, [r["horizon_with_student"] / r["trials"] for r in stand], "o-", color=COLORS[2])
        axes[2].set(ylabel="Horizon / all trials", ylim=(-.05, 1.05))
        for ax in axes:
            ax.set_xlabel("Height command (m)")
            ax.grid(alpha=.2)
        fig.suptitle("Stand height response | vx=vy=yaw=0", y=1.03)
        save(fig, directory, "stand_height_response")


def plot_traces(manifest, directory):
    """Predetermined examples, independent of observed tracking or survival."""
    from analyze_velocity_tracking import read_samples, write_figures
    cases = manifest["cases"]
    if manifest.get("mode") in ("mixed", "sequence"):
        chosen = cases[:3]
    else:
        low, high = manifest["height_command"]["range_m"]
        mid = (low + high) / 2
        requested = [(0., 0., low), (0., 0., mid), (0., 0., high), (.3, 0., mid), (0., .3, mid)]
        chosen = [min(cases, key=lambda c: abs(c["command"][0] - vx) + abs(c["command"][2] - wz)
                      + (abs(c["height"] - h) if c["height"] is not None else 0.)) for vx, wz, h in requested]
    for name in dict.fromkeys(c["name"] for c in chosen):
        samples, _ = read_samples(directory / ("seed_" + str(manifest["seeds"][0])) / (name + ".csv"),
                                  manifest["settle_seconds"])
        write_figures(samples, directory / "figures" / "traces" / name)
