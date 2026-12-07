"""Independently audit recorded commands and recompute metrics from raw CSV.

Usage: python verify_raw.py PATH_TO_FIXED_OR_MIXED_DIRECTORY
Uses only NumPy and the standard library, not the evaluator or simulator.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def boolean(value):
    if value not in ("True", "False"):
        raise ValueError("Unexpected boolean: " + value)
    return value == "True"


def audit(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    low, high = manifest["height_command"]["range_m"]
    totals = dict(trials=0, rows=0, student_rows=0, constant_rows=0,
                  first_height_initializations=0, measured_axes=["vx", "vy", "wz", "height"],
                  maximum_applied_change_per_second=[0.] * 4,
                  minimum_target=[None] * 4, maximum_target=[None] * 4, temporal_mixed_target_rows=0)
    mins, maxs = np.full(4, np.inf), np.full(4, -np.inf)
    max_rates = np.zeros(4)
    # Classify steady targets only: applied commands legitimately pass through OOD ramps.
    def in_distribution(command):
        vx, vy, yaw = command
        return vy == 0 and ((vx == 0 and yaw == 0)
            or (yaw == 0 and (.1 - 1e-6 <= vx <= 1.2 + 1e-6
                             or -.6 - 1e-6 <= vx <= -.1 + 1e-6))
            or (.4 - 1e-6 <= vx <= 1. + 1e-6 and .1 - 1e-6 <= abs(yaw) <= .7 + 1e-6))

    if manifest.get("temporal_pose_amp") and manifest["mode"] == "fixed":
        for case in manifest["cases"]:
            expected = "in_distribution" if in_distribution(case["command"]) else "ood"
            assert case["command_distribution"] == expected, case
    for seed in manifest["seeds"]:
        seed_dir = directory / ("seed_" + str(seed))
        complete = json.loads((seed_dir / "complete.json").read_text())
        assert complete["manifest_sha256"] == hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest()
        for case in manifest["cases"]:
            path = seed_dir / (case["name"] + ".csv")
            report = json.loads(path.with_suffix(".summary.json").read_text())
            assert report["source_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest(), path
            with path.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            dt = float(rows[0]["control_dt"])
            target = np.array([json.loads(r["target_command"]) + [float(r["target_height"])] for r in rows])
            applied = np.array([json.loads(r["executed_command"]) + [float(r["executed_height"])] for r in rows])
            actual = np.array([json.loads(r["student/measured_velocity_yaw"]) +
                               [float(r["student/measured_yaw_rate_world"]), float(r["pelvis_ground_height"])] for r in rows])
            assert np.isfinite([target, applied, actual]).all(), path
            steps = np.array([int(r["step"]) for r in rows])
            assert np.array_equal(steps, np.arange(len(rows))), path
            student = np.array([int(r["executed_phase"]) == 1 for r in rows])
            resets = np.array([boolean(r["robot_reset"]) for r in rows])
            assert resets.sum() == 1 and resets[-1], path
            assert report["observed_episodes"] == 1 and report["incomplete_episodes"] == 0, path
            if student.any():
                commanded = target[student]
                assert np.all(commanded[:, 1] == 0) and np.all(applied[student, 1] == 0), path
                assert np.all(commanded >= np.array([-.6, 0., -.7, low]) - 1e-6), path
                assert np.all(commanded <= np.array([1.2, 0., .7, high]) + 1e-6), path
                for i in (0, 2):
                    assert np.all((commanded[:, i] == 0) | (np.abs(commanded[:, i]) >= .1 - 1e-6)), path
                if manifest.get("temporal_pose_amp") and manifest["mode"] == "mixed":
                    assert all(in_distribution(c[:3]) for c in commanded), path
                    totals["temporal_mixed_target_rows"] += len(commanded)
                mins, maxs = np.minimum(mins, commanded.min(0)), np.maximum(maxs, commanded.max(0))
                first = np.flatnonzero(student)[0]
                assert first > 0 and abs(applied[first, 3] - actual[first - 1, 3]) < 1e-6, path
                totals["first_height_initializations"] += 1
                adjacent = student[1:] & student[:-1]
                if adjacent.any():
                    rate = np.abs(np.diff(applied, axis=0)[adjacent]) / dt
                    max_rates = np.maximum(max_rates, rate.max(0))
                    assert np.all(rate <= np.array([.8, .6, 1.2, manifest["height_command"]["rate_m_s"]]) + 1e-4), path
                if manifest["mode"] == "fixed":
                    requested = np.array(case["command"] + [case["height"]])
                    np.testing.assert_allclose(commanded[:, 3], requested[3], atol=1e-6, rtol=0)
                    active = student & np.array([float(r["student_time"]) >
                                                float(r["student_initial_stand_duration"]) + dt + 1e-5 for r in rows])
                    assert np.all(np.abs(target[active] - requested) <= 1e-6), path

            # Compute the joint window independently using a consecutive-ready counter.
            ready = (student & np.array([float(r["student_time"]) >
                                        float(r["student_initial_stand_duration"]) + 1e-6 for r in rows])
                     & np.all(np.abs(applied - target) <= 1e-5, axis=1))
            changed = np.r_[True, np.any(np.abs(np.diff(target, axis=0)) > 1e-6, axis=1)]
            constant, streak = np.zeros(len(rows), dtype=bool), 0
            for i in range(len(rows)):
                if changed[i] or not ready[i]:
                    streak = 0
                if ready[i]:
                    streak += 1
                constant[i] = ready[i] and (streak - 1) * dt >= manifest["settle_seconds"] - 1e-6
            for mask, window in ((student, "all_student"), (constant, "constant_command_window")):
                metrics = report[window]
                assert int(mask.sum()) == metrics["samples"], (path, window)
                if not mask.any():
                    assert metrics["axes"] is None
                    continue
                error = actual[mask] - applied[mask]
                for i, axis in enumerate(totals["measured_axes"]):
                    expected = dict(target_mean=target[mask, i].mean(), command_mean=applied[mask, i].mean(),
                                    measured_mean=actual[mask, i].mean(), bias=error[:, i].mean(),
                                    mae=np.abs(error[:, i]).mean(), rmse=np.sqrt(np.mean(error[:, i] ** 2)))
                    for name, value in expected.items():
                        assert abs(value - metrics["axes"][axis][name]) < 1e-10, (path, window, axis, name)
            outcome = "failure" if boolean(rows[-1]["failure"]) else "timeout" if boolean(rows[-1]["timeout"]) else "reset"
            assert report["episodes"][0]["outcome"] == outcome, path
            totals["trials"] += 1
            totals["rows"] += len(rows)
            totals["student_rows"] += int(student.sum())
            totals["constant_rows"] += int(constant.sum())
        print("Verified seed", seed, flush=True)
    totals.update(maximum_applied_change_per_second=max_rates.tolist(),
                  minimum_target=[float(x) if np.isfinite(x) else None for x in mins],
                  maximum_target=[float(x) if np.isfinite(x) else None for x in maxs],
                  status="passed", manifest_sha256=hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest())
    (directory / "raw_validation.json").write_text(json.dumps(totals, indent=2, allow_nan=False) + "\n")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)
