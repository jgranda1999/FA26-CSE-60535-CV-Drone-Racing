#!/usr/bin/env python3
"""Score every method against hand-annotated test corners (Part 5).

The pseudo-label metrics in `eval_part5.py` compare the CNNs to their own
classical teacher. This script uses the blind, hand-clicked inner corners of
the *next* gate (`make_annotation_set.py`) to measure what pseudo-labels cannot:

  * outcome per frame: correct gate / wrong gate / miss / false alarm / true negative
  * corner error vs. ground truth (mean L2 over the 4 corners, px) on correct-gate frames
  * pose error vs. PnP on the hand corners: range (%) and bearing (deg)
  * whether the heatmap spread sigma_max predicts corner error (Spearman rho, AUROC)

A detection counts as the correct gate when its centre lies within half of the
ground-truth inner-square side from the ground-truth centre.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dronevision import CameraModel, detect_gates, estimate_gate_pose  # noqa: E402
from dronevision.corner_cnn import load_corner_cnn, predict_corners  # noqa: E402
from dronevision.corner_heatmap import (  # noqa: E402
    gated_corners, load_corner_heatmap, predict_heatmap_corners,
)
from dronevision.detector import order_quad  # noqa: E402

METHODS = ["classic", "cnn", "hm", "hm_gated"]
BAD_PX = 5.0   # corner error above which a refinement is called "bad" for AUROC


def corner_err(a, b) -> float:
    return float(np.linalg.norm(order_quad(a) - order_quad(b), axis=1).mean())


def side_px(q) -> float:
    q = order_quad(q)
    return float(np.mean([np.linalg.norm(q[k] - q[(k + 1) % 4]) for k in range(4)]))


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--annotations", default="data/part5_gt/annotations.json")
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--cnn-weights", default="code/weights/corner_cnn.pt")
    ap.add_argument("--hm-weights", default="code/weights/corner_heatmap.pt")
    ap.add_argument("--out", default="data/part5_gt/gt_metrics.csv")
    args = ap.parse_args()

    ann = pd.DataFrame(json.load(open(args.annotations)))
    ann = ann[ann.status.isin(["done", "not_visible"])].reset_index(drop=True)
    cnn_m, cnn_dev = load_corner_cnn(args.cnn_weights)
    hm_m, hm_dev, tau = load_corner_heatmap(args.hm_weights)
    cam = CameraModel()

    recs = []
    for r in ann.itertuples():
        bgr = cv2.imread(os.path.join(args.recordings, r.run_id, "frames", r.file), cv2.IMREAD_COLOR)
        dets, _ = detect_gates(bgr, allow_outer_fallback=True)
        rec = dict(run_id=r.run_id, frame_id=r.frame_id, file=r.file, active_gate=r.active_gate,
                   gt_visible=r.status == "done", detected=bool(dets), n_dets=len(dets))
        gt = np.array(r.pts, np.float32) if r.status == "done" else None
        if gt is not None:
            rec["gt_side_px"] = side_px(gt)
            rec["gt_clipped"] = bool((gt[:, 0] < 0).any() or (gt[:, 0] > 640).any()
                                     or (gt[:, 1] < 0).any() or (gt[:, 1] > 360).any())
            gp = estimate_gate_pose(order_quad(gt), cam)
            rec["gt_range_m"] = gp.range_m if gp else np.nan
            rec["gt_bearing_deg"] = np.degrees(gp.bearing_rad) if gp else np.nan
            for k, v in enumerate(order_quad(gt).reshape(-1)):
                rec[f"gt_{k}"] = float(v)
        if dets:
            cl = dets[0].corners
            rec["source"] = dets[0].source
            preds = {"classic": cl, "cnn": predict_corners(cnn_m, bgr, cl, device=cnn_dev)}
            p = predict_heatmap_corners(hm_m, bgr, cl, device=hm_dev)
            preds["hm"] = p.corners
            preds["hm_gated"], rec["hm_accepted"] = gated_corners(p, cl, tau)
            rec["sigma_max"] = p.sigma_max
            if gt is not None:
                ctr = lambda q: order_quad(q).mean(0)  # noqa: E731
                rec["correct_gate"] = bool(np.linalg.norm(ctr(cl) - ctr(gt)) < 0.5 * rec["gt_side_px"])
                rec["any_det_matches"] = any(
                    np.linalg.norm(ctr(d.corners) - ctr(gt)) < 0.5 * rec["gt_side_px"] for d in dets)
                for m, c in preds.items():
                    rec[f"{m}_err_px"] = corner_err(c, gt)
                    pose = estimate_gate_pose(order_quad(c), cam)
                    if pose and np.isfinite(rec["gt_range_m"]):
                        rec[f"{m}_range_err_pct"] = 100 * abs(pose.range_m - rec["gt_range_m"]) / rec["gt_range_m"]
                        rec[f"{m}_bearing_err_deg"] = abs(np.degrees(pose.bearing_rad) - rec["gt_bearing_deg"])
            for m, c in preds.items():
                for k, v in enumerate(np.asarray(c).reshape(-1)):
                    rec[f"{m}_{k}"] = float(v)
        if gt is None:
            rec["outcome"] = "false_alarm" if dets else "true_negative"
        elif not dets:
            rec["outcome"] = "miss"
        else:
            rec["outcome"] = "correct_gate" if rec["correct_gate"] else "wrong_gate"
        recs.append(rec)

    df = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"annotated frames used: {len(df)} (next gate visible: {int(df.gt_visible.sum())})")
    print("\noutcomes:\n" + df.outcome.value_counts().to_string())
    vis = df[df.gt_visible]
    print(f"\nnext-gate detection recall (correct gate ranked first): {(vis.outcome == 'correct_gate').mean():.3f}")
    print(f"correct gate anywhere in detections: {vis.get('any_det_matches', pd.Series(dtype=bool)).fillna(False).mean():.3f}")

    ok = df[df.outcome == "correct_gate"]
    print(f"\n[correct-gate frames n={len(ok)}]  tau={tau:.2f}px  hm accept rate={ok.hm_accepted.mean():.3f}")
    rows = []
    for m in METHODS:
        rows.append(dict(method=m, err_mean=ok[f"{m}_err_px"].mean(), err_med=ok[f"{m}_err_px"].median(),
                         err_p90=ok[f"{m}_err_px"].quantile(0.9),
                         range_err_pct_med=ok[f"{m}_range_err_pct"].median(),
                         bearing_err_deg_med=ok[f"{m}_bearing_err_deg"].median()))
    print(pd.DataFrame(rows).to_string(index=False, float_format="{:.2f}".format))
    for name, sub in (("inner", ok[ok.source == "inner"]), ("outer_fallback", ok[ok.source == "outer_fallback"]),
                      ("gt clipped by border", ok[ok.gt_clipped])):
        if len(sub):
            print(f"  {name:22s} n={len(sub):3d} " + "  ".join(
                f"{m}={sub[f'{m}_err_px'].median():.2f}" for m in METHODS))

    rho = ok[["sigma_max", "hm_err_px"]].corr(method="spearman").iloc[0, 1]
    print(f"\nconfidence: Spearman(sigma_max, hm err)={rho:.3f}  "
          f"AUROC(sigma_max -> hm err>{BAD_PX:g}px)={auroc(ok.sigma_max.to_numpy(), (ok.hm_err_px > BAD_PX).to_numpy()):.3f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
