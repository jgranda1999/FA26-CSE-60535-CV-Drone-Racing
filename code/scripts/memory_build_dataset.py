#!/usr/bin/env python3
"""Per-frame dataset for course memory + EKF on the ground-truth course (Part 5 extension).

26 of the 231 usable runs (16 train / 5 val / 5 test, June recording period)
were flown on a simulator build that also logged the drone pose and the gate
map (`gates.json`, 6 gates). For those runs this script writes one row per
frame with:

  * ground truth for the NEXT gate (active_gate_index): horizontal bearing in
    the camera (deg, + = right of image centre) and horizontal range (m),
    computed as atan2(dy, dx) - yaw from logged pose and gate map. The
    convention was validated against detected gate centres: 0.24 deg median
    error on 4,021 test frames.
  * up to 5 classical detector candidates per frame (bearing from the quad
    centre, PnP range, score, source), so a tracker can choose among them,
  * the gyro yaw-rate integral since the previous frame (IMU z axis; corr
    0.98 with logged yaw speed), for EKF prediction.

Only the frozen split assignment from Part 4 is used; test runs are written
to their own file and are not read by any training/tuning script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from dronevision import CameraModel, detect_gates, estimate_gate_pose  # noqa: E402
from export_multi_run_labels import assign_attempts  # noqa: E402

FX, CX = 320.0, 320.0
HALF_HFOV_DEG = np.degrees(np.arctan(CX / FX))  # 45 deg
MAX_CANDS = 5


def wrap_deg(x):
    return (np.asarray(x) + 180.0) % 360.0 - 180.0


def gt_runs(splits_dir: Path, rec: Path) -> list[tuple[str, str]]:
    out = []
    for split in ("train", "val", "test"):
        for r in (splits_dir / f"{split}.txt").read_text().split():
            f = rec / r / "frames.csv"
            if (rec / r / "gates.json").exists() and "x,y,z" in f.open().readline():
                out.append((r, split))
    return out


def process(args: tuple[str, str, str]) -> pd.DataFrame:
    run_id, split, rec = args
    cv2.setNumThreads(1)
    d = Path(rec) / run_id
    gates = np.array([[g["x"], g["y"], g["z"]] for g in json.load(open(d / "gates.json"))["gates"]])
    fr = pd.read_csv(d / "frames.csv").sort_values("sim_time_ns").reset_index(drop=True)
    fr["gate_index"] = pd.to_numeric(fr.gate_index, errors="coerce").fillna(-1).astype(int)
    fr["attempt"] = assign_attempts(fr.gate_index)
    imu = pd.read_csv(d / "imu.csv").drop_duplicates("time_usec").sort_values("rx_wall")
    # cumulative yaw angle from gyro (trapezoid), sampled at frame receive times
    t = imu.rx_wall.to_numpy()
    wz = imu.zgyro.to_numpy()
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (wz[1:] + wz[:-1]) * np.diff(t))])
    gyro_yaw = np.interp(fr.rx_wall.to_numpy(), t, cum)
    cam = CameraModel()

    rows = []
    for i, s in fr.iterrows():
        g = int(s.gate_index)
        rec_ = dict(run_id=run_id, split=split, frame_id=int(s.frame_id), file=s.file,
                    t=float(s.rx_wall), attempt=int(s.attempt), active_gate=g,
                    gyro_yaw_rad=float(gyro_yaw[i]), roll=float(s.roll), pitch=float(s.pitch))
        if 0 <= g < len(gates):
            dv = gates[g] - np.array([s.x, s.y, s.z])
            b = float(wrap_deg(np.degrees(np.arctan2(dv[1], dv[0]) - s.yaw)))
            rec_.update(gt_bearing=b, gt_range=float(np.hypot(dv[0], dv[1])), gt_dz=float(dv[2]),
                        gt_onscreen=bool(abs(b) < HALF_HFOV_DEG - 2))
        bgr = cv2.imread(str(d / "frames" / s.file), cv2.IMREAD_COLOR)
        dets = detect_gates(bgr, allow_outer_fallback=True)[0] if bgr is not None else []
        rec_["n_dets"] = len(dets)
        for k, dt in enumerate(dets[:MAX_CANDS]):
            u = float(dt.corners[:, 0].mean())
            pose = estimate_gate_pose(dt.corners, cam)
            rec_.update({f"c{k}_bearing": float(np.degrees(np.arctan((u - CX) / FX))),
                         f"c{k}_v": float(dt.corners[:, 1].mean()),
                         f"c{k}_range": float(np.hypot(pose.tvec[0, 0], pose.tvec[2, 0])) if pose else np.nan,
                         f"c{k}_score": float(dt.score), f"c{k}_outer": dt.source == "outer_fallback",
                         f"c{k}_border": bool(dt.touches_border),
                         **{f"c{k}_q{j}": float(v) for j, v in enumerate(dt.corners.reshape(-1))}})
        rows.append(rec_)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--outdir", default="data/memory")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    runs = gt_runs(Path(args.splits_dir), Path(args.recordings))
    print({s: sum(1 for _, x in runs if x == s) for s in ("train", "val", "test")})
    os.makedirs(args.outdir, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as ex:
        dfs = list(ex.map(process, [(r, s, args.recordings) for r, s in runs]))
    df = pd.concat(dfs, ignore_index=True)
    for split, sub in df.groupby("split"):
        sub.to_csv(Path(args.outdir) / f"frames_{split}.csv", index=False)
        on = sub[sub.active_gate >= 0]
        print(f"{split}: runs={sub.run_id.nunique()} frames={len(sub)} in-race={len(on)} "
              f"next-gate off-screen={(~on.gt_onscreen.astype(bool)).mean():.1%} "
              f"detected={(on.n_dets > 0).mean():.1%}")


if __name__ == "__main__":
    main()
