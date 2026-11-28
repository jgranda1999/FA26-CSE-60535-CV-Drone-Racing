#!/usr/bin/env python3
"""
run_part4.py - offline Part 4 demo for Adam.

Runs the classical gate detector and the learned corner CNN on the shipped
validation sample, prints train/val-style metrics, and writes a side-by-side
comparison figure. No code edits required.

Example
-------
    cd code
    pip install -r requirements.txt
    python run_part4.py

If `weights/corner_cnn.pt` is missing, the script trains a quick model on the
sample run (or downloads from CORNER_CNN_DRIVE_URL when that env var / constant
is set).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd

from dronevision import (
    CameraModel,
    detect_gates,
    estimate_gate_pose,
    estimate_raceline,
    load_run,
)
from dronevision.visualize import _put, annotate_frame, contact_sheet

# Public Google Drive link for trained weights (EyePreserve-style). Leave empty
# until the checkpoint is uploaded; Adam's run still works via auto-train.
CORNER_CNN_DRIVE_URL = os.environ.get("CORNER_CNN_DRIVE_URL", "")

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_INPUT = os.path.join(HERE, "..", "sample-data", "run_20260731_004531.zip")
DEFAULT_WEIGHTS = os.path.join(HERE, "weights", "corner_cnn.pt")
DEFAULT_LABELS = os.path.join(HERE, "data", "labels.csv")


def assign_attempts(gate_index: pd.Series) -> np.ndarray:
    g = gate_index.to_numpy()
    attempt = np.zeros(len(g), dtype=int)
    cur = 0
    for i in range(1, len(g)):
        if g[i] < g[i - 1]:
            cur += 1
        attempt[i] = cur
    return attempt


def _ensure_labels(input_path: str, labels_path: str) -> None:
    if os.path.isfile(labels_path):
        return
    print(f"Labels missing — exporting pseudo-labels to {labels_path}")
    subprocess.check_call(
        [sys.executable, os.path.join(HERE, "scripts", "export_corner_labels.py"),
         "--input", input_path, "--out", labels_path],
        cwd=HERE,
    )


def _ensure_weights(input_path: str, weights_path: str, labels_path: str,
                    epochs: int) -> None:
    if os.path.isfile(weights_path):
        print(f"Using weights: {weights_path}")
        return
    if CORNER_CNN_DRIVE_URL:
        print(f"Downloading weights from Drive …")
        from dronevision.corner_cnn import ensure_weights
        ensure_weights(weights_path, CORNER_CNN_DRIVE_URL)
        return
    print(f"Weights missing at {weights_path}; training for {epochs} epochs …")
    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
    subprocess.check_call(
        [sys.executable, os.path.join(HERE, "scripts", "train_corner_cnn.py"),
         "--input", input_path, "--labels", labels_path,
         "--outdir", os.path.dirname(weights_path),
         "--epochs", str(epochs)],
        cwd=HERE,
    )


def _side_by_side(bgr, classic_dets, classic_poses, cnn_corners, cnn_pose, raceline):
    left = annotate_frame(bgr, classic_dets, classic_poses, raceline)
    _put(left, "classical", (8, 44), 0.6, (0, 255, 0))
    right = bgr.copy()
    if cnn_corners is not None:
        from dronevision.detector import GateDetection
        det = GateDetection(
            corners=cnn_corners,
            center=(float(cnn_corners[:, 0].mean()), float(cnn_corners[:, 1].mean())),
            inner_area=0.0, frame_area=0.0, aspect_ratio=1.0, rectangularity=1.0,
            score=1.0, touches_border=False, source="cnn",
        )
        right = annotate_frame(bgr, [det], [cnn_pose], raceline)
    _put(right, "corner CNN", (8, 44), 0.6, (255, 128, 0))
    return np.hstack([left, right])


def process(args) -> None:
    os.makedirs(args.outdir, exist_ok=True)
    input_path = os.path.abspath(args.input)
    weights_path = os.path.abspath(args.weights)
    labels_path = os.path.abspath(args.labels)

    _ensure_labels(input_path, labels_path)
    _ensure_weights(input_path, weights_path, labels_path, epochs=args.train_epochs)

    from dronevision.corner_cnn import load_corner_cnn, predict_corners

    model, device = load_corner_cnn(weights_path)
    camera = CameraModel()
    run = load_run(input_path)
    frames = run.frames.copy()
    frames["attempt"] = assign_attempts(frames["gate_index"])
    labels = pd.read_csv(labels_path)
    split_of = {int(r.frame_id): r.split for _, r in labels.iterrows()}
    n = len(frames)
    print(f"Loaded run with {n} frames from {run.root}")

    records = []
    gallery = []
    gallery_idxs = set(np.linspace(0, n - 1, args.gallery, dtype=int).tolist())
    display_frame = None
    best_panel = -1.0

    for i, row in frames.iterrows():
        bgr = run.read_frame(row)
        dets, _ = detect_gates(bgr, allow_outer_fallback=True)
        raceline, _ = estimate_raceline(bgr)
        classic_poses = [estimate_gate_pose(d.corners, camera) for d in dets]
        sel = dets[0] if dets else None
        sel_pose = classic_poses[0] if classic_poses else None

        cnn_corners = None
        cnn_pose = None
        if sel is not None:
            cnn_corners = predict_corners(model, bgr, sel.corners, device=device)
            cnn_pose = estimate_gate_pose(cnn_corners, camera)

        fid = int(row["frame_id"])
        records.append(dict(
            frame_id=fid,
            t_rel=float(row["t_rel"]),
            attempt=int(row["attempt"]),
            active_gate=int(row["gate_index"]),
            split=split_of.get(fid, "unlabeled"),
            n_gates=len(dets),
            source=(sel.source if sel else ""),
            classic_range_m=(sel_pose.range_m if sel_pose else np.nan),
            classic_reproj=(sel_pose.reproj_error_px if sel_pose else np.nan),
            cnn_range_m=(cnn_pose.range_m if cnn_pose else np.nan),
            cnn_reproj=(cnn_pose.reproj_error_px if cnn_pose else np.nan),
        ))

        if i in gallery_idxs and sel is not None:
            gallery.append(_side_by_side(bgr, dets, classic_poses, cnn_corners, cnn_pose, raceline))

        if sel is not None and sel_pose is not None and not sel.touches_border:
            score = sel.rectangularity - 0.05 * sel_pose.reproj_error_px
            if 1500 < sel.inner_area < 8000 and score > best_panel:
                best_panel = score
                display_frame = _side_by_side(bgr, dets, classic_poses, cnn_corners, cnn_pose, raceline)

        if (i + 1) % 100 == 0:
            print(f"  processed {i + 1}/{n}")

    df = pd.DataFrame.from_records(records)
    csv_path = os.path.join(args.outdir, "part4_results.csv")
    df.to_csv(csv_path, index=False)

    if display_frame is not None:
        out_cmp = os.path.join(args.outdir, "fig_classical_vs_cnn.jpg")
        cv2.imwrite(out_cmp, display_frame)
        print(f"Wrote comparison frame -> {out_cmp}")
        if args.show:
            cv2.imshow("Part 4: classical | corner CNN", display_frame)
            print("Press any key in the image window to close …")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    if gallery:
        sheet = contact_sheet(gallery, cols=2, scale=0.45)
        cv2.imwrite(os.path.join(args.outdir, "fig_part4_gallery.jpg"), sheet)

    _print_summary(df)
    print(f"\nWrote results to {os.path.abspath(args.outdir)}/")


def _print_summary(df: pd.DataFrame) -> None:
    print("\n================ Part 4 pipeline summary ================")
    n = len(df)
    det = int((df["n_gates"] > 0).sum())
    print(f"frames processed ............. {n}")
    print(f"frames with >=1 gate ......... {det} ({100 * det / max(n, 1):.1f}%)")
    for split in ("train", "val"):
        sub = df[df["split"] == split]
        if sub.empty:
            continue
        c = sub["classic_reproj"].dropna()
        n_ = sub["cnn_reproj"].dropna()
        print(f"[{split}] n_labeled={len(sub)}")
        if len(c):
            print(f"  classical median reproj .... {c.median():.3f} px")
        if len(n_):
            print(f"  CNN median reproj .......... {n_.median():.3f} px")
    fb = int((df["source"] == "outer_fallback").sum())
    print(f"outer-fallback detections .... {fb}")
    print("=========================================================")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--input", default=DEFAULT_INPUT,
                    help="run .zip or directory (default: shipped sample)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "out"),
                    help="output directory")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--gallery", type=int, default=8)
    ap.add_argument("--train-epochs", type=int, default=12,
                    help="epochs used only when weights are missing")
    ap.add_argument("--show", action="store_true",
                    help="open an OpenCV window with the comparison frame")
    process(ap.parse_args())


if __name__ == "__main__":
    main()
