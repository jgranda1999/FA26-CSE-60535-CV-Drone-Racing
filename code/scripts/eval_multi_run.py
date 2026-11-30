#!/usr/bin/env python3
"""Evaluate classical vs CNN on multi-run pseudo-labels (held-out runs)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dronevision import CameraModel, detect_gates, estimate_gate_pose, load_run
from dronevision.corner_cnn import load_corner_cnn, predict_corners


def corner_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.reshape(4, 2) - b.reshape(4, 2), axis=1).mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--labels", default="data/labels_multi.csv")
    ap.add_argument("--weights", default="code/weights/corner_cnn.pt")
    ap.add_argument("--out", default="data/part4_multi_metrics.csv")
    ap.add_argument("--max-per-split", type=int, default=0,
                    help="optional cap on labeled rows per split (0=all)")
    args = ap.parse_args()

    labels = pd.read_csv(args.labels)
    if args.max_per_split > 0:
        labels = (
            labels.groupby("split", group_keys=False)
            .apply(lambda s: s.sample(n=min(len(s), args.max_per_split), random_state=0))
            .reset_index(drop=True)
        )

    model, device = load_corner_cnn(args.weights)
    camera = CameraModel()
    root = Path(args.recordings)
    run_cache: dict = {}
    records = []

    for i, row in labels.iterrows():
        run_id = str(row["run_id"])
        if run_id not in run_cache:
            run_cache[run_id] = load_run(str(root / run_id))
            if len(run_cache) > 6:
                run_cache.pop(next(iter(run_cache)))
        run = run_cache[run_id]
        fr = run.frames[run.frames["frame_id"] == int(row["frame_id"])].iloc[0]
        bgr = run.read_frame(fr)
        dets, _ = detect_gates(bgr, allow_outer_fallback=True)
        gt = np.array([[row.x0, row.y0], [row.x1, row.y1], [row.x2, row.y2], [row.x3, row.y3]],
                      dtype=np.float32)

        classic_corners = dets[0].corners if dets else None
        classic_pose = estimate_gate_pose(classic_corners, camera) if classic_corners is not None else None
        cnn_corners = None
        cnn_pose = None
        if classic_corners is not None:
            cnn_corners = predict_corners(model, bgr, classic_corners, device=device)
            cnn_pose = estimate_gate_pose(cnn_corners, camera)

        records.append(dict(
            run_id=run_id,
            split=row["split"],
            frame_id=int(row["frame_id"]),
            active_gate=int(row["active_gate"]),
            detected=classic_corners is not None,
            source=(dets[0].source if dets else ""),
            classic_reproj=(classic_pose.reproj_error_px if classic_pose else np.nan),
            cnn_reproj=(cnn_pose.reproj_error_px if cnn_pose else np.nan),
            classic_vs_gt_px=(corner_l2(classic_corners, gt) if classic_corners is not None else np.nan),
            cnn_vs_gt_px=(corner_l2(cnn_corners, gt) if cnn_corners is not None else np.nan),
            cnn_vs_classic_px=(corner_l2(cnn_corners, classic_corners) if cnn_corners is not None else np.nan),
        ))
        if (len(records)) % 500 == 0:
            print(f"  eval {len(records)}/{len(labels)}")

    df = pd.DataFrame.from_records(records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n================ Multi-run Part 4 eval ================")
    for split in ("train", "val"):
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        print(f"\n[{split}] n={len(sub)} runs={sub['run_id'].nunique()}")
        for col, name in (
            ("cnn_vs_classic_px", "CNN vs classic L2"),
            ("classic_reproj", "classic PnP reproj"),
            ("cnn_reproj", "CNN PnP reproj"),
        ):
            vals = sub[col].dropna()
            if len(vals):
                print(f"  {name:24s} mean={vals.mean():.3f} med={vals.median():.3f}")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
