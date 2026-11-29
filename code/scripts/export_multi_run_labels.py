#!/usr/bin/env python3
"""Export classical pseudo-labels across train/val runs under data/recordings/.

Test runs are never labeled here. Train frames may be subsampled with --train-stride.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dronevision import detect_gates, load_run


def assign_attempts(gate_index: pd.Series) -> np.ndarray:
    g = gate_index.to_numpy()
    attempt = np.zeros(len(g), dtype=int)
    cur = 0
    for i in range(1, len(g)):
        if g[i] < g[i - 1]:
            cur += 1
        attempt[i] = cur
    return attempt


def load_ids(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def label_run(run_dir: Path, split: str, stride: int) -> list[dict]:
    run = load_run(str(run_dir))
    frames = run.frames.copy()
    if "gate_index" not in frames.columns:
        frames["gate_index"] = -1
    frames["gate_index"] = pd.to_numeric(frames["gate_index"], errors="coerce").fillna(-1).astype(int)
    frames["attempt"] = assign_attempts(frames["gate_index"])
    records = []
    for i, (_, row) in enumerate(frames.iterrows()):
        if stride > 1 and (i % stride) != 0:
            continue
        try:
            bgr = run.read_frame(row)
        except FileNotFoundError:
            continue
        dets, _ = detect_gates(bgr, allow_outer_fallback=True)
        if not dets:
            continue
        det = dets[0]
        c = det.corners.reshape(-1)
        records.append(dict(
            run_id=run_dir.name,
            split=split,
            frame_id=int(row["frame_id"]),
            file=row["file"],
            t_rel=float(row["t_rel"]),
            attempt=int(row["attempt"]),
            active_gate=int(row["gate_index"]),
            source=det.source,
            score=float(det.score),
            touches_border=bool(det.touches_border),
            x0=float(c[0]), y0=float(c[1]),
            x1=float(c[2]), y1=float(c[3]),
            x2=float(c[4]), y2=float(c[5]),
            x3=float(c[6]), y3=float(c[7]),
        ))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--out", default="data/labels_multi.csv")
    ap.add_argument("--train-stride", type=int, default=3,
                    help="keep every Nth train frame (val always stride 1)")
    ap.add_argument("--max-train-runs", type=int, default=0,
                    help="optional cap on train runs (0 = all)")
    args = ap.parse_args()

    root = Path(args.recordings)
    splits_dir = Path(args.splits_dir)
    train_ids = load_ids(splits_dir / "train.txt")
    val_ids = load_ids(splits_dir / "val.txt")
    if args.max_train_runs > 0:
        train_ids = train_ids[: args.max_train_runs]

    all_records = []
    for split, ids, stride in (
        ("train", train_ids, args.train_stride),
        ("val", val_ids, 1),
    ):
        print(f"=== {split}: {len(ids)} runs, stride={stride} ===")
        for j, run_id in enumerate(ids):
            run_dir = root / run_id
            if not run_dir.exists():
                print(f"  SKIP missing {run_id}")
                continue
            recs = label_run(run_dir, split, stride)
            all_records.extend(recs)
            print(f"  [{j + 1}/{len(ids)}] {run_id}: {len(recs)} labels")

    df = pd.DataFrame.from_records(all_records)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} n={len(df)}")
    if len(df):
        print(df.groupby("split").size().to_string())
        print(df.groupby(["split", "source"]).size().to_string())


if __name__ == "__main__":
    main()
