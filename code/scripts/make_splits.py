#!/usr/bin/env python3
"""Create a seeded frozen train/val/test split from runs_manifest.csv.

Stratifies by era × depth_bin among usable runs. Default 60/20/20.
Test IDs are written once and must stay untouched until Part 5.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd


def stratified_split(df: pd.DataFrame, seed: int, ratios=(0.6, 0.2, 0.2)):
    rng = np.random.default_rng(seed)
    assign = {}
    for (era, depth), sub in df.groupby(["era", "depth_bin"]):
        ids = sub["run_id"].tolist()
        rng.shuffle(ids)
        n = len(ids)
        if n == 1:
            # Prefer train so rare strata still appear in training.
            buckets = ["train"]
        elif n == 2:
            buckets = ["train", "val"]
        else:
            n_train = max(1, int(round(n * ratios[0])))
            n_val = max(1, int(round(n * ratios[1])))
            if n_train + n_val >= n:
                n_val = max(1, n - n_train - 1) if n >= 3 else 1
                n_train = n - n_val - (1 if n >= 3 else 0)
                if n_train < 1:
                    n_train = 1
                    n_val = n - 2 if n >= 3 else 0
            n_test = n - n_train - n_val
            buckets = (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)
        for run_id, split in zip(ids, buckets):
            assign[run_id] = split
    return assign


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default="data/runs_manifest.csv")
    ap.add_argument("--outdir", default="data/splits")
    ap.add_argument("--seed", type=int, default=60535)
    args = ap.parse_args()

    df = pd.read_csv(args.manifest)
    usable = df[df["usable"]].copy()
    assign = stratified_split(usable, seed=args.seed)
    usable["split"] = usable["run_id"].map(assign)

    os.makedirs(args.outdir, exist_ok=True)
    for split in ("train", "val", "test"):
        ids = sorted(usable.loc[usable["split"] == split, "run_id"].tolist())
        path = os.path.join(args.outdir, f"{split}.txt")
        with open(path, "w") as f:
            f.write("\n".join(ids) + ("\n" if ids else ""))
        print(f"{split}: {len(ids)} -> {path}")

    meta = {
        "seed": args.seed,
        "ratios": {"train": 0.6, "val": 0.2, "test": 0.2},
        "n_usable": int(len(usable)),
        "n_excluded": int((~df["usable"]).sum()),
        "counts": usable["split"].value_counts().to_dict(),
        "by_era_depth": usable.groupby(["era", "depth_bin", "split"]).size().to_dict(),
    }
    # JSON-serialize tuple keys
    meta["by_era_depth"] = {
        f"{a}|{b}|{c}": int(v) for (a, b, c), v in usable.groupby(["era", "depth_bin", "split"]).size().items()
    }
    with open(os.path.join(args.outdir, "split_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    usable.to_csv(os.path.join(args.outdir, "usable_with_split.csv"), index=False)
    print(json.dumps(meta["counts"], indent=2))


if __name__ == "__main__":
    main()
