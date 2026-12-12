#!/usr/bin/env python3
"""Build the Gazebo course memory from ground-truth-guided training laps.

Each saved frame of data/gz_runs/gt_seed*/ is embedded (ResNet-18, same as P5.5)
and labelled with the referee's ground truth for the next gate: bearing (deg,
+ right), horizontal range (m) and height above the drone (m), keyed by the
active gate. The gyro heading (deg, integrated from the start, where every lap
faces the same way) is stored too, so the pilot can recall the gate's direction
relative to the course (heading + bearing) instead of relative to the nose. Only GT laps are used; evaluation laps never enter the memory.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "code"))
from dronevision.memory import FrameEmbedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    course = os.environ.get("AIGP_COURSE", "aigp_course")
    pref = "" if course == "aigp_course" else f"{course}_"
    ap.add_argument("--runs", default=os.path.join(REPO, "data", "gz_runs", f"{pref}gt_seed*"))
    ap.add_argument("--out", default=os.path.join(REPO, "data", "gz_memory", f"{course}.npz"))
    args = ap.parse_args()
    emb = FrameEmbedder()
    E, G, B, R, Z, H, src = [], [], [], [], [], [], []
    for d in sorted(glob.glob(args.runs)):
        f = pd.read_csv(os.path.join(d, "frames.csv")).dropna(subset=["gt_b", "gt_r", "gt_dz"])
        paths = [os.path.join(d, "frames", f"{int(i):06d}.jpg") for i in f.frame_id]
        keep = [os.path.exists(p) for p in paths]
        f, paths = f[keep], [p for p, k in zip(paths, keep) if k]
        for i in range(0, len(paths), 128):
            E.append(emb([cv2.imread(p) for p in paths[i:i + 128]]))
        G.append(f.active_gate.to_numpy()); B.append(f.gt_b.to_numpy()); R.append(f.gt_r.to_numpy())
        Z.append(f.gt_dz.to_numpy()); H.append(f.gyro_yaw.to_numpy())
        src += [os.path.basename(d)] * len(f)
        print(f"{os.path.basename(d)}: {len(f)} frames")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, emb=np.concatenate(E), gate=np.concatenate(G), bearing=np.concatenate(B),
             range=np.concatenate(R), dz=np.concatenate(Z), heading=np.concatenate(H), source=np.array(src))
    print(f"memory: {sum(len(g) for g in G)} frames -> {args.out}")


if __name__ == "__main__":
    main()
