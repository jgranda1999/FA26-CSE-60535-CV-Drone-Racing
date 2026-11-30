#!/usr/bin/env python3
"""Evaluate classical vs CNN-refined corners on train/val pseudo-label splits."""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dronevision import CameraModel, detect_gates, estimate_gate_pose, load_run
from dronevision.corner_cnn import load_corner_cnn, predict_corners


def assign_attempts(gate_index: pd.Series) -> np.ndarray:
    g = gate_index.to_numpy()
    attempt = np.zeros(len(g), dtype=int)
    cur = 0
    for i in range(1, len(g)):
        if g[i] < g[i - 1]:
            cur += 1
        attempt[i] = cur
    return attempt


def corner_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.reshape(4, 2) - b.reshape(4, 2), axis=1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True)
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--weights", default="weights/corner_cnn.pt")
    ap.add_argument("--out", default="out/part4_metrics.csv")
    args = ap.parse_args()

    run = load_run(args.input)
    frames = run.frames.copy()
    frames["attempt"] = assign_attempts(frames["gate_index"])
    labels = pd.read_csv(args.labels)
    label_ids = set(int(x) for x in labels["frame_id"])
    split_of = {int(r.frame_id): r.split for _, r in labels.iterrows()}
    gt_of = {
        int(r.frame_id): np.array(
            [[r.x0, r.y0], [r.x1, r.y1], [r.x2, r.y2], [r.x3, r.y3]], dtype=np.float32
        )
        for _, r in labels.iterrows()
    }

    model, device = load_corner_cnn(args.weights)
    camera = CameraModel()
    records = []

    for i, row in frames.iterrows():
        bgr = run.read_frame(row)
        dets, _ = detect_gates(bgr, allow_outer_fallback=True)
        fid = int(row["frame_id"])
        split = split_of.get(fid, "unlabeled")

        classic_corners = dets[0].corners if dets else None
        classic_pose = estimate_gate_pose(classic_corners, camera) if classic_corners is not None else None
        cnn_corners = None
        cnn_pose = None
        if classic_corners is not None:
            cnn_corners = predict_corners(model, bgr, classic_corners, device=device)
            cnn_pose = estimate_gate_pose(cnn_corners, camera)

        gt = gt_of.get(fid)
        rec = dict(
            frame_id=fid,
            split=split,
            attempt=int(row["attempt"]),
            active_gate=int(row["gate_index"]),
            detected=classic_corners is not None,
            source=(dets[0].source if dets else ""),
            classic_reproj=(classic_pose.reproj_error_px if classic_pose else np.nan),
            cnn_reproj=(cnn_pose.reproj_error_px if cnn_pose else np.nan),
            classic_vs_gt_px=(corner_l2(classic_corners, gt) if (classic_corners is not None and gt is not None) else np.nan),
            cnn_vs_gt_px=(corner_l2(cnn_corners, gt) if (cnn_corners is not None and gt is not None) else np.nan),
            cnn_vs_classic_px=(corner_l2(cnn_corners, classic_corners) if cnn_corners is not None else np.nan),
        )
        records.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  eval {i + 1}/{len(frames)}")

    df = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n================ Part 4 eval summary ================")
    for split in ("train", "val"):
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        det_rate = 100.0 * sub["detected"].mean()
        print(f"\n[{split}] n={len(sub)}  detection_rate={det_rate:.1f}%")
        for col, name in (
            ("classic_vs_gt_px", "classic vs pseudo-GT L2"),
            ("cnn_vs_gt_px", "CNN vs pseudo-GT L2"),
            ("cnn_vs_classic_px", "CNN vs classic L2"),
            ("classic_reproj", "classic PnP reproj"),
            ("cnn_reproj", "CNN PnP reproj"),
        ):
            vals = sub[col].dropna()
            if len(vals):
                print(f"  {name:28s}  mean={vals.mean():.3f}  med={vals.median():.3f} px")

    # Full-run detection rate (includes unlabeled / no-gate frames).
    all_det = 100.0 * df["detected"].mean()
    print(f"\n[all frames] detection_rate={all_det:.1f}%  n={len(df)}")
    print(f"Wrote {args.out}")
    print("====================================================")


if __name__ == "__main__":
    main()
