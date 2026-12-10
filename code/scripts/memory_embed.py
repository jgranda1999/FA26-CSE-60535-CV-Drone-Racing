#!/usr/bin/env python3
"""Embed every frame of the ground-truth-course runs (ResNet-18, ImageNet) for course memory.

Writes data/memory/emb_{split}.npy, row-aligned with data/memory/frames_{split}.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dronevision.memory import FrameEmbedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--memdir", default="data/memory")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    emb = FrameEmbedder()
    pool = ThreadPoolExecutor(8)
    for split in ("train", "val", "test"):
        df = pd.read_csv(f"{args.memdir}/frames_{split}.csv", usecols=["run_id", "file"])
        paths = [os.path.join(args.recordings, r, "frames", f) for r, f in zip(df.run_id, df.file)]
        out = []
        for i in range(0, len(paths), args.batch):
            imgs = list(pool.map(lambda p: cv2.imread(p, cv2.IMREAD_COLOR), paths[i:i + args.batch]))
            out.append(emb(imgs))
        E = np.concatenate(out)
        np.save(f"{args.memdir}/emb_{split}.npy", E)
        print(f"{split}: {E.shape}")


if __name__ == "__main__":
    main()
