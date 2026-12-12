#!/usr/bin/env python3
"""Aggregate timed closed-loop Gazebo trials: flight outcome + in-flight estimation error.

Runs are data/gz_runs/<tag>_<mode>_v<speed>_seed<k>/ (sim/sweep_speed.sh). For each:
  outcome    gates passed (of 6), clean lap (6/6, no crash), lap time and splits
             (simulation seconds, referee clock from leaving the pad)
  estimate   |next-gate bearing estimate - referee ground truth| per frame,
             overall (capped at 30 deg) and with the next gate off-screen.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODES = ["gt", "det", "recall", "fused"]


def run_rows(tag: str) -> pd.DataFrame:
    rows = []
    for d in sorted(glob.glob(os.path.join(REPO, "data", "gz_runs", f"{tag}_*_v*_seed*"))):
        m = re.match(rf"{tag}_([a-z]+)_v(\d+)_seed(\d+)$", os.path.basename(d))
        rp = os.path.join(d, "result.json")
        if not m or not os.path.exists(rp):
            continue
        r = json.load(open(rp))
        f = pd.read_csv(os.path.join(d, "frames.csv"))
        f = f[np.isfinite(f.gt_b)]
        e = (f.est_b - f.gt_b).abs()
        n_g = r.get("n_gates") or 6
        clean = bool(r["finished"]) and len(r["passed"]) == n_g and not r["crashed"]
        rows.append(dict(run=os.path.basename(d), mode=m.group(1), v_cruise=int(m.group(2)),
                         seed=int(m.group(3)), n_gates=n_g, gates_passed=len(r["passed"]), missed=len(r["missed"]),
                         clean=clean, crashed=bool(r["crashed"]),
                         lap_time=r.get("lap_time") if clean else np.nan,
                         splits=r.get("splits"),
                         err_capped_mean=e.clip(upper=30).mean(),
                         err_offscreen=e[f.gt_b.abs() > 43].clip(upper=30).mean(),
                         frames=r.get("frames"), dropped=r.get("dropped")))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", default="final")
    args = ap.parse_args()
    df = run_rows(args.tag)
    if df.empty:
        print("no runs")
        return
    df.to_csv(os.path.join(REPO, "data", "gz_runs", f"runs_{args.tag}.csv"), index=False)
    g = (df.groupby(["v_cruise", "mode"])
           .agg(runs=("run", "size"), gates_mean=("gates_passed", "mean"), clean_rate=("clean", "mean"),
                crash_rate=("crashed", "mean"), lap_mean=("lap_time", "mean"), lap_best=("lap_time", "min"),
                err_capped_mean=("err_capped_mean", "mean"), err_offscreen=("err_offscreen", "mean"))
           .reset_index())
    g["mode"] = pd.Categorical(g["mode"], MODES, ordered=True)
    g = g.sort_values(["v_cruise", "mode"])
    g.to_csv(os.path.join(REPO, "data", "gz_runs", f"summary_{args.tag}.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(df.sort_values(["v_cruise", "mode", "seed"])[
            ["run", "gates_passed", "missed", "clean", "crashed", "lap_time", "err_capped_mean"]].to_string(index=False))
        print("\n" + g.to_string(index=False))


if __name__ == "__main__":
    main()
