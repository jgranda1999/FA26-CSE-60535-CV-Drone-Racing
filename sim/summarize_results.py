#!/usr/bin/env python3
"""Collect every closed-loop Gazebo run into one small CSV (the run folders stay out of git).

Reads data/gz_runs/<run>/result.json (skipping data/gz_runs/_superseded, runs flown with
code that was later changed) and writes data/gz_results/closed_loop_runs.csv with one row
per run: course, pilot mode, cruise speed, seed, gates passed, clean lap, lap time, splits,
and which experiment the run belongs to (inferred from the folder name).
"""

from __future__ import annotations

import glob
import json
import os
import re

import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def experiment(name: str) -> str:
    if name.startswith("show_"):
        return "showcase (final code)"
    if name.startswith("demo_"):
        return "live demo"
    if re.match(r"(\w+_)?gt_seed\d+$", name):
        return "memory recording lap"
    if name.startswith(("fast", "vec", "vech", "mem2", "cpu", "async")):
        return "speed sweep (6-gate course)"
    return "development"


def main() -> None:
    rows = []
    for rp in sorted(glob.glob(os.path.join(REPO, "data", "gz_runs", "*", "result.json"))):
        name = os.path.basename(os.path.dirname(rp))
        r = json.load(open(rp))
        n = r.get("n_gates") or 6
        clean = bool(r.get("finished")) and len(r.get("passed", [])) == n and not r.get("crashed")
        rows.append(dict(run=name, experiment=experiment(name), course=r.get("course", "aigp_course"),
                         mode=r["mode"], v_cruise=round(float(r["v_cruise"]), 2), seed=r["seed"],
                         gates_passed=len(r.get("passed", [])), n_gates=n, missed=len(r.get("missed", [])),
                         crashed=bool(r.get("crashed")), clean_lap=clean,
                         lap_time_s=r.get("lap_time") if clean else None,
                         splits_s=" ".join(f"{x:.2f}" for x in r.get("splits", [])),
                         guidance=json.dumps(r.get("guidance", {}), sort_keys=True)))
    df = pd.DataFrame(rows)
    out = os.path.join(REPO, "data", "gz_results")
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "closed_loop_runs.csv"), index=False)
    show = df[df.experiment.isin(["showcase (final code)", "live demo"])]
    print(f"{len(df)} runs -> data/gz_results/closed_loop_runs.csv")
    print(show.groupby(["course", "mode", "v_cruise"]).agg(
        runs=("run", "size"), clean=("clean_lap", "sum"), lap_mean=("lap_time_s", "mean")).to_string())


if __name__ == "__main__":
    main()
