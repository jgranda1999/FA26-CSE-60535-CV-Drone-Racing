#!/usr/bin/env python3
"""Extract selected split runs from the multi-run zip into data/recordings/."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path


def load_ids(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", required=True)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--outdir", default="data/recordings")
    ap.add_argument("--splits", default="train,val",
                    help="comma-separated splits to extract (never extract test for Part 4)")
    args = ap.parse_args()

    wanted: set[str] = set()
    for split in args.splits.split(","):
        split = split.strip()
        ids = load_ids(Path(args.splits_dir) / f"{split}.txt")
        wanted.update(ids)
        print(f"{split}: {len(ids)} runs")
    print(f"extracting {len(wanted)} runs -> {args.outdir}")

    outdir = Path(args.outdir)
    # Zip members are recordings/<run>/...; extract into parent of outdir when
    # outdir ends with recordings so paths land at <parent>/recordings/<run>/.
    extract_root = outdir.parent if outdir.name == "recordings" else outdir
    extract_root.mkdir(parents=True, exist_ok=True)
    prefix = "recordings/"
    extracted_runs: set[str] = set()
    with zipfile.ZipFile(args.zip) as zf:
        selected = []
        for name in zf.namelist():
            if not name.startswith(prefix):
                continue
            run_id = name[len(prefix):].split("/", 1)[0]
            if run_id in wanted:
                selected.append(name)
                extracted_runs.add(run_id)
        print(f"members to extract: {len(selected)} into {extract_root}")
        for i, name in enumerate(selected):
            zf.extract(name, path=extract_root)
            if (i + 1) % 5000 == 0:
                print(f"  {i + 1}/{len(selected)}")
    missing = wanted - extracted_runs
    print(f"done. extracted_runs={len(extracted_runs)} missing={len(missing)}")
    if missing:
        print("missing sample:", sorted(missing)[:10])


if __name__ == "__main__":
    main()
