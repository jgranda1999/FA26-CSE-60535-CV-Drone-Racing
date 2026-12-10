#!/usr/bin/env python3
"""Run the classical detector on *every* frame of a split (Part 5).

Writes one row per frame (detected or not), which gives:
  * the frame-level detection rate (overall and per active gate), and
  * the pool of classical pseudo-labels from which the 100-frames-per-run
    evaluation sample is drawn, mirroring the Part 4 validation protocol.

Test runs are processed only when `--split test --i-understand-this-is-test`
is passed, so the sequestered split cannot be touched by accident.
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from dronevision import detect_gates, load_run  # noqa: E402
from export_multi_run_labels import assign_attempts  # noqa: E402


def process_run(args: tuple[str, str]) -> list[dict]:
    run_dir, split = args
    cv2.setNumThreads(1)
    run = load_run(run_dir)
    fr = run.frames.copy()
    fr["gate_index"] = pd.to_numeric(fr.get("gate_index", -1), errors="coerce").fillna(-1).astype(int)
    fr["attempt"] = assign_attempts(fr["gate_index"])
    out = []
    for _, row in fr.iterrows():
        bgr = cv2.imread(run.frame_path(row), cv2.IMREAD_COLOR)
        rec = dict(run_id=Path(run_dir).name, split=split, frame_id=int(row.frame_id),
                   file=row.file, t_rel=float(row.t_rel), attempt=int(row.attempt),
                   active_gate=int(row.gate_index), readable=bgr is not None,
                   detected=False, n_dets=0, source="", score=np.nan, touches_border=False)
        if bgr is not None:
            dets, _ = detect_gates(bgr, allow_outer_fallback=True)
            rec["n_dets"] = len(dets)
            if dets:
                d = dets[0]
                c = d.corners.reshape(-1)
                rec.update(detected=True, source=d.source, score=float(d.score),
                           touches_border=bool(d.touches_border),
                           **{f"{a}{i}": float(c[2 * i + (a == 'y')]) for i in range(4) for a in "xy"})
        out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--i-understand-this-is-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.i_understand_this_is_test:
        raise SystemExit("Refusing to touch the sequestered test split without the explicit flag.")

    ids = [s.strip() for s in (Path(args.splits_dir) / f"{args.split}.txt").read_text().split() if s.strip()]
    jobs = [(str(Path(args.recordings) / r), args.split) for r in ids if (Path(args.recordings) / r).exists()]
    print(f"{args.split}: {len(jobs)}/{len(ids)} runs present, workers={args.workers}")
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for i, recs in enumerate(ex.map(process_run, jobs), 1):
            rows.extend(recs)
            if i % 5 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} runs, {len(rows)} frames")
    df = pd.DataFrame(rows)
    out = args.out or f"data/part5_detections_{args.split}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out}: frames={len(df)} detected={df.detected.mean():.3f}")


if __name__ == "__main__":
    main()
