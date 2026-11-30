#!/usr/bin/env python3
"""Export classical detector corners as CNN pseudo-labels from a logged run.

Train/val split is by attempt: attempts 0..N-2 -> train, last attempt -> val
(when only one attempt exists, an 80/20 frame split is used instead).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

# Allow `python scripts/...` from the code/ directory.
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="run .zip or directory")
    ap.add_argument("--out", default="data/labels.csv", help="output CSV path")
    args = ap.parse_args()

    run = load_run(args.input)
    frames = run.frames.copy()
    frames["attempt"] = assign_attempts(frames["gate_index"])
    n_attempts = int(frames["attempt"].max()) + 1

    records = []
    for i, row in frames.iterrows():
        bgr = run.read_frame(row)
        dets, _ = detect_gates(bgr, allow_outer_fallback=True)
        if not dets:
            continue
        det = dets[0]
        c = det.corners.reshape(-1)
        records.append(dict(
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
        if (i + 1) % 100 == 0:
            print(f"  labeled {i + 1}/{len(frames)}")

    df = pd.DataFrame.from_records(records)
    if n_attempts >= 2:
        last = n_attempts - 1
        df["split"] = np.where(df["attempt"] == last, "val", "train")
    else:
        # Single-attempt fallback: last 20% of labeled frames -> val.
        cut = int(len(df) * 0.8)
        df["split"] = ["train"] * cut + ["val"] * (len(df) - cut)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} labeled frames -> {args.out}")
    print(df["split"].value_counts().to_string())
    print(df["source"].value_counts().to_string())


if __name__ == "__main__":
    main()
