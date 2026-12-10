#!/usr/bin/env python3
"""Ablation of the Part 1 research question on the ground-truth course.

Does fusing live detection with recalled course memory localise the NEXT gate
better than either alone? Memory is built from the 16 training flights only;
each held-out flight is replayed frame by frame through:

  det_only     - Part 3-5 pipeline: top-ranked detection (hold last within a gate)
  recall_only  - course-memory recall alone
  ekf_vis_imu  - EKF with gyro prediction + gated detections, no memory
  ekf_fused    - EKF with gyro + gated detections + recall   (the Part 1 design)

Ground truth is the next gate's horizontal bearing / range from logged pose and
the gate map. Metrics are reported overall and on the frames that matter:
off-screen, the first second after a gate pass, and frames where the
detector's top-ranked gate is the wrong one.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dronevision.gate_ekf import Candidate, EKFParams, GateEKF, horizontal_bearing  # noqa: E402
from dronevision.memory import CourseMemory  # noqa: E402

METHODS = ["det_only", "recall_only", "ekf_vis_imu", "ekf_fused"]
CORRECT_DEG = 3.0


def load(split, memdir):
    df = pd.read_csv(f"{memdir}/frames_{split}.csv", low_memory=False)
    return df, np.load(f"{memdir}/emb_{split}.npy")


def candidates(row) -> list[Candidate]:
    """Detector candidates, with bearing from the tilt/attitude-aware camera model."""
    out = []
    for k in range(int(min(row.n_dets, 5))):
        b = row.get(f"c{k}_bearing")
        if b is None or not np.isfinite(b):
            continue
        u = 320.0 + 320.0 * np.tan(np.radians(b))
        bh = horizontal_bearing(u, float(row[f"c{k}_v"]), float(row.roll), float(row.pitch))
        out.append(Candidate(bh, float(row[f"c{k}_range"]), bool(row[f"c{k}_outer"]),
                             bool(row[f"c{k}_border"]), k))
    return out


def replay(df: pd.DataFrame, E: np.ndarray, mem: CourseMemory, params: EKFParams) -> pd.DataFrame:
    recs = []
    for (_, _), g in df[df.active_gate >= 0].groupby(["run_id", "attempt"], sort=False):
        filters = {"ekf_vis_imu": GateEKF(params, use_vision=True, use_recall=False),
                   "ekf_fused": GateEKF(params, use_vision=True, use_recall=True)}
        prev_t, prev_psi, hold, hold_gate, t_switch, cur_gate = None, None, None, None, None, None
        for i, row in g.iterrows():
            gate = int(row.active_gate)
            if gate != cur_gate:
                cur_gate, t_switch = gate, row.t
            dt = 0.0 if prev_t is None else float(np.clip(row.t - prev_t, 0.0, 0.5))
            dpsi = 0.0 if prev_psi is None else float(np.degrees(row.gyro_yaw_rad - prev_psi))
            prev_t, prev_psi = row.t, row.gyro_yaw_rad
            cands = candidates(row)
            rc = mem.query(E[i], gate)
            rec = dict(run_id=row.run_id, attempt=row.attempt, frame_id=row.frame_id, t=row.t,
                       active_gate=gate, since_switch=row.t - t_switch, gt_b=row.gt_bearing,
                       gt_r=row.gt_range, onscreen=bool(row.gt_onscreen), n_cands=len(cands),
                       recall_sim=rc.similarity if rc else np.nan)
            # which candidate (if any) is the true next gate
            ok = [c.index for c in cands if abs(c.bearing - row.gt_bearing) <= CORRECT_DEG]
            rec["correct_cand"] = ok[0] if ok else -1
            rec["top_wrong"] = bool(cands) and abs(cands[0].bearing - row.gt_bearing) > 5.0
            # det_only: top candidate, hold last within the same gate
            if cands:
                hold, hold_gate = (cands[0].bearing, cands[0].range), gate
                rec.update(det_only_b=cands[0].bearing, det_only_r=cands[0].range, det_only_used=0)
            elif hold is not None and hold_gate == gate:
                rec.update(det_only_b=hold[0], det_only_r=hold[1], det_only_used=-1)
            else:
                rec.update(det_only_b=0.0, det_only_r=np.nan, det_only_used=-1)
            rec.update(recall_only_b=rc.bearing_deg if rc else 0.0, recall_only_r=rc.range_m if rc else np.nan,
                       recall_only_used=-1, recall_sigma=rc.sigma_bearing_deg if rc else np.nan)
            for name, f in filters.items():
                o = f.step(gate, dt, dpsi, cands, rc)
                rec.update({f"{name}_b": o["bearing"], f"{name}_r": o["range"],
                            f"{name}_used": o["used_cand"], f"{name}_sigma": o["sigma_bearing"]})
            recs.append(rec)
    out = pd.DataFrame(recs)
    # re-acquisition: first on-screen frame after >= 5 consecutive off-screen frames
    out["reacq"] = False
    for _, g in out.groupby(["run_id", "attempt", "active_gate"]):
        off = (~g.onscreen).astype(int).to_numpy()
        run = 0
        for j, idx in enumerate(g.index):
            if off[j]:
                run += 1
            else:
                if run >= 5:
                    out.loc[idx, "reacq"] = True
                run = 0
    return out


def summarise(out: pd.DataFrame) -> pd.DataFrame:
    strata = {
        "all in-race frames": out.index == out.index,
        "next gate off-screen": ~out.onscreen,
        "first 1 s after a gate pass": out.since_switch < 1.0,
        "detector top pick is wrong gate": out.onscreen & out.top_wrong,
        "re-acquisition (gate reappears)": out.reacq,
    }
    rows = []
    for sname, m in strata.items():
        s = out[m]
        for meth in METHODS:
            e = (s[f"{meth}_b"] - s.gt_b).abs()
            re = ((s[f"{meth}_r"] - s.gt_r).abs() / s.gt_r)
            rows.append(dict(stratum=sname, n=len(s), method=meth, capped_mean=e.clip(upper=30).mean(),
                             bearing_med=e.median(),
                             bearing_p90=e.quantile(0.9), frac_gt10deg=(e > 10).mean(),
                             range_err_med_pct=100 * re.median()))
    return pd.DataFrame(rows)


def selection_stats(out: pd.DataFrame) -> pd.DataFrame:
    rows = []
    has = out[out.correct_cand >= 0]
    offs = out[~out.onscreen & (out.n_cands > 0)]
    for meth in ("det_only", "ekf_vis_imu", "ekf_fused"):
        rows.append(dict(method=meth,
                         correct_gate_chosen=(has[f"{meth}_used"] == has.correct_cand).mean(),
                         false_alarm_offscreen=(offs[f"{meth}_used"] >= 0).mean(),
                         n_correct_available=len(has), n_offscreen_with_dets=len(offs)))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--memdir", default="data/memory")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--params", default="data/memory/ekf_params_val.json",
                    help="EKF noise parameters tuned on val (memory_tune.py)")
    args = ap.parse_args()
    import json
    kw = json.load(open(args.params)) if os.path.exists(args.params) else {}
    print("EKF params:", kw or "defaults")

    tr, Etr = load("train", args.memdir)
    m = (tr.active_gate >= 0).to_numpy()
    mem = CourseMemory(k=args.k).fit(Etr[m], tr.active_gate.to_numpy()[m],
                                     tr.gt_bearing.to_numpy()[m], tr.gt_range.to_numpy()[m])
    df, E = load(args.split, args.memdir)
    print(f"memory: {len(mem)} frames from {tr.run_id.nunique()} training flights; "
          f"evaluating {args.split}: {df.run_id.nunique()} flights")
    out = replay(df, E, mem, EKFParams(**kw))
    out.to_csv(f"{args.memdir}/replay_{args.split}.csv", index=False)
    summ = summarise(out)
    summ.to_csv(f"{args.memdir}/ablation_{args.split}.csv", index=False)
    sel = selection_stats(out)
    sel.to_csv(f"{args.memdir}/selection_{args.split}.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        for s, g in summ.groupby("stratum", sort=False):
            print(f"\n[{s}]  n={g.n.iloc[0]}")
            print(g.drop(columns=["stratum", "n"]).to_string(index=False))
        print("\n[next-gate selection]\n" + sel.to_string(index=False))


if __name__ == "__main__":
    main()
