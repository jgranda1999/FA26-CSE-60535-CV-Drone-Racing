#!/usr/bin/env python3
"""Part 5 evaluation: Part 4 metrics on val and the sequestered test split.

Methods compared on identical frames / crops:
  classic   - Part 3/4 classical corners (outer-frame fallback on)
  cnn       - Part 4 direct-regression corner CNN
  hm        - Part 5 heatmap head, always accepted
  hm_gated  - Part 5 heatmap head, accepted only if sigma_max <= tau (else classic)

Metrics (same as Part 4): frame-level detection rate, PnP reprojection error
(mean / median px), and corner L2 to the classical pseudo-label. Sampling:
val uses exactly the 4,700 Part 4 rows (100 per run); test draws 100 detected
frames per run with the same rule (random_state=0).
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dronevision import CameraModel, estimate_gate_pose  # noqa: E402
from dronevision.corner_cnn import load_corner_cnn, predict_corners  # noqa: E402
from dronevision.corner_heatmap import (  # noqa: E402
    gated_corners, load_corner_heatmap, predict_heatmap_corners,
)

CORNER_COLS = ["x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"]
METHODS = ["classic", "cnn", "hm", "hm_gated"]


def quad(row) -> np.ndarray:
    return np.array([[row.x0, row.y0], [row.x1, row.y1], [row.x2, row.y2], [row.x3, row.y3]], np.float32)


def l2(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a).reshape(4, 2) - np.asarray(b).reshape(4, 2), axis=1).mean())


def gate_bin(g: int) -> str:
    return "pre-start" if g < 0 else ("g0" if g == 0 else ("g1" if g == 1 else "g2+"))


def sample_rows(split: str, det_csv: str, part4_labels: str, per_run: int) -> pd.DataFrame:
    if split == "val" and os.path.exists(part4_labels):
        df = pd.read_csv(part4_labels)
        return df[df.split == "val"].reset_index(drop=True)
    det = pd.read_csv(det_csv)
    det = det[det.detected]
    return (det.sample(frac=1.0, random_state=0)
               .groupby("run_id").head(per_run)
               .sort_values(["run_id", "frame_id"])
               .reset_index(drop=True))


def run_models(rows: pd.DataFrame, recordings: str, cnn, hm, tau: float) -> pd.DataFrame:
    cam = CameraModel()
    (cnn_m, cnn_dev), (hm_m, hm_dev) = cnn, hm
    recs = []
    for i, r in rows.iterrows():
        bgr = cv2.imread(os.path.join(recordings, r.run_id, "frames", r.file), cv2.IMREAD_COLOR)
        c_cl = quad(r)
        c_cnn = predict_corners(cnn_m, bgr, c_cl, device=cnn_dev)
        p = predict_heatmap_corners(hm_m, bgr, c_cl, device=hm_dev)
        c_g, accepted = gated_corners(p, c_cl, tau)
        rec = dict(run_id=r.run_id, split=r.split, frame_id=int(r.frame_id), file=r.file,
                   active_gate=int(r.active_gate), source=r.source,
                   touches_border=bool(r.touches_border), sigma_max=p.sigma_max,
                   hm_accepted=accepted)
        for name, c in zip(METHODS, (c_cl, c_cnn, p.corners, c_g)):
            pose = estimate_gate_pose(c, cam)
            rec[f"{name}_reproj"] = pose.reproj_error_px if pose else np.nan
            rec[f"{name}_range_m"] = pose.range_m if pose else np.nan
            rec[f"{name}_vs_classic_px"] = l2(c, c_cl)
            for k, v in zip(CORNER_COLS, c.reshape(-1)):
                rec[f"{name}_{k}"] = float(v)
        recs.append(rec)
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(rows)}")
    return pd.DataFrame(recs)


def summarise(df: pd.DataFrame, det: pd.DataFrame | None) -> pd.DataFrame:
    out = []
    for split, s in df.groupby("split", sort=False):
        row = dict(split=split, runs=s.run_id.nunique(), frames=len(s))
        if det is not None:
            d = det[(det.split == split) & det.readable]
            row["det_rate_all_frames"] = d.detected.mean()
            for gb, dd in d.groupby(d.active_gate.map(gate_bin)):
                row[f"det_rate_{gb}"] = dd.detected.mean()
            row["outer_fallback_frac"] = (d[d.detected].source == "outer_fallback").mean()
        for m in METHODS:
            row[f"{m}_reproj_mean"] = s[f"{m}_reproj"].mean()
            row[f"{m}_reproj_med"] = s[f"{m}_reproj"].median()
            if m != "classic":
                row[f"{m}_vs_classic_med"] = s[f"{m}_vs_classic_px"].median()
        row["hm_accept_rate"] = s.hm_accepted.mean()
        row["sigma_max_med"] = s.sigma_max.median()
        out.append(row)
    return pd.DataFrame(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--part4-labels", default="data/labels_multi_train.csv")
    ap.add_argument("--cnn-weights", default="code/weights/corner_cnn.pt")
    ap.add_argument("--hm-weights", default="code/weights/corner_heatmap.pt")
    ap.add_argument("--per-run", type=int, default=100)
    ap.add_argument("--out", default="data/part5_metrics.csv")
    ap.add_argument("--summary", default="data/part5_summary.csv")
    args = ap.parse_args()

    cnn = load_corner_cnn(args.cnn_weights)
    hm_m, hm_dev, tau = load_corner_heatmap(args.hm_weights)
    print(f"tau = {tau:.2f} px (fixed on val)")

    frames, dets = [], []
    for split in args.splits.split(","):
        det_csv = f"data/part5_detections_{split}.csv"
        if os.path.exists(det_csv):
            dets.append(pd.read_csv(det_csv))
        rows = sample_rows(split, det_csv, args.part4_labels, args.per_run)
        print(f"[{split}] evaluating {len(rows)} frames from {rows.run_id.nunique()} runs")
        frames.append(run_models(rows, args.recordings, cnn, (hm_m, hm_dev), tau))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(args.out, index=False)
    summ = summarise(df, pd.concat(dets, ignore_index=True) if dets else None)
    summ.to_csv(args.summary, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(summ.T.to_string())
    print(f"wrote {args.out}, {args.summary}")


if __name__ == "__main__":
    main()
