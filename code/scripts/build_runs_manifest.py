#!/usr/bin/env python3
"""Build runs_manifest.csv from a multi-run archive or recordings/ directory.

Accepts either:
  - a .zip whose members look like recordings/run_*/...
  - a directory containing run_*/ folders (or recordings/run_*/)

Computes per-run stats used for exclusion + stratified splitting.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


RUN_RE = re.compile(r"(?:^|/)(run_\d{8}_\d{6})(?:/|$)")


def list_runs_from_zip(zf: zipfile.ZipFile) -> list[str]:
    runs = sorted({m.group(1) for n in zf.namelist() if (m := RUN_RE.search(n))})
    return runs


def list_runs_from_dir(root: Path) -> list[str]:
    candidates = []
    for p in root.rglob("frames.csv"):
        run_dir = p.parent
        if RUN_RE.search(run_dir.name):
            candidates.append(run_dir.name)
    return sorted(set(candidates))


def _read_csv_zip(zf: zipfile.ZipFile, member: str) -> pd.DataFrame | None:
    try:
        with zf.open(member) as f:
            return pd.read_csv(io.BytesIO(f.read()))
    except KeyError:
        return None
    except Exception:
        return None


def _read_csv_path(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def _find_zip_member(zf: zipfile.ZipFile, run_id: str, rel: str) -> str | None:
    # Prefer recordings/<run>/rel
    cand = f"recordings/{run_id}/{rel}"
    names = set(zf.namelist())
    if cand in names:
        return cand
    # Fallback search
    suffix = f"{run_id}/{rel}"
    for n in names:
        if n.endswith(suffix) and not n.endswith("/"):
            return n
    return None


def _assign_attempts(gate_index: pd.Series) -> np.ndarray:
    g = gate_index.to_numpy()
    attempt = np.zeros(len(g), dtype=int)
    cur = 0
    for i in range(1, len(g)):
        if g[i] < g[i - 1]:
            cur += 1
        attempt[i] = cur
    return attempt


def profile_run_frames(frames: pd.DataFrame | None, race: pd.DataFrame | None,
                       imu: pd.DataFrame | None, n_jpeg: int) -> dict:
    out = {
        "n_frames_csv": 0,
        "n_jpeg": int(n_jpeg),
        "n_attempts": 0,
        "deepest_gate": -1,
        "gate0_frames": 0,
        "gate1_plus_frames": 0,
        "frame_id_span": 0,
        "frame_loss_frac": np.nan,
        "imu_rows": 0,
        "imu_unique_usec": 0,
        "imu_unique_frac": np.nan,
        "has_race_status": race is not None and len(race) > 0,
        "t_span_s": np.nan,
        "camera_stopped_early": False,
        "usable": True,
        "exclude_reason": "",
    }
    if frames is None or len(frames) == 0:
        out["usable"] = False
        out["exclude_reason"] = "no_frames_csv"
        return out
    out["n_frames_csv"] = int(len(frames))

    if "sim_time_ns" in frames.columns:
        frames = frames.sort_values("sim_time_ns")
        t = frames["sim_time_ns"].to_numpy(dtype=np.float64)
        out["t_span_s"] = float((t[-1] - t[0]) / 1e9) if len(t) > 1 else 0.0

    if "frame_id" in frames.columns:
        ids = frames["frame_id"].to_numpy()
        span = int(ids.max() - ids.min() + 1) if len(ids) else 0
        out["frame_id_span"] = span
        if span > 0:
            out["frame_loss_frac"] = float(1.0 - len(ids) / span)

    if "gate_index" in frames.columns:
        g = frames["gate_index"]
        out["deepest_gate"] = int(g.max())
        out["gate0_frames"] = int((g == 0).sum())
        out["gate1_plus_frames"] = int((g >= 1).sum())
        out["n_attempts"] = int(_assign_attempts(g).max() + 1)

    if imu is not None and len(imu):
        out["imu_rows"] = int(len(imu))
        col = "time_usec" if "time_usec" in imu.columns else None
        if col:
            out["imu_unique_usec"] = int(imu[col].nunique())
            out["imu_unique_frac"] = float(out["imu_unique_usec"] / max(len(imu), 1))

    # Heuristic: camera stopped early if race/imu continue well past last frame
    # (race_status length alone is weak); flag if very few frames.
    if out["n_frames_csv"] < 30:
        out["usable"] = False
        out["exclude_reason"] = "too_few_frames"
    elif out["n_jpeg"] > 0 and out["n_jpeg"] < 0.5 * out["n_frames_csv"]:
        out["usable"] = False
        out["exclude_reason"] = "missing_jpegs"
    elif not np.isnan(out["frame_loss_frac"]) and out["frame_loss_frac"] > 0.6:
        out["usable"] = False
        out["exclude_reason"] = "high_frame_loss"

    return out


def profile_from_zip(zip_path: Path) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        runs = list_runs_from_zip(zf)
        jpeg_counts: dict[str, int] = {r: 0 for r in runs}
        for n in names:
            m = RUN_RE.search(n)
            if m and n.lower().endswith((".jpg", ".jpeg")):
                jpeg_counts[m.group(1)] = jpeg_counts.get(m.group(1), 0) + 1

        for i, run_id in enumerate(runs):
            frames_m = _find_zip_member(zf, run_id, "frames.csv")
            imu_m = _find_zip_member(zf, run_id, "imu.csv")
            race_m = _find_zip_member(zf, run_id, "race_status.csv")
            frames = _read_csv_zip(zf, frames_m) if frames_m else None
            imu = _read_csv_zip(zf, imu_m) if imu_m else None
            race = _read_csv_zip(zf, race_m) if race_m else None
            stats = profile_run_frames(frames, race, imu, jpeg_counts.get(run_id, 0))
            stats["run_id"] = run_id
            stats["source"] = str(zip_path)
            rows.append(stats)
            if (i + 1) % 25 == 0:
                print(f"  profiled {i + 1}/{len(runs)}")
    return pd.DataFrame(rows)


def profile_from_dir(root: Path) -> pd.DataFrame:
    runs = list_runs_from_dir(root)
    rows = []
    for i, run_id in enumerate(runs):
        # locate run directory
        matches = list(root.rglob(run_id))
        run_dir = next((p for p in matches if p.is_dir()), None)
        if run_dir is None:
            continue
        frames = _read_csv_path(run_dir / "frames.csv")
        imu = _read_csv_path(run_dir / "imu.csv")
        race = _read_csv_path(run_dir / "race_status.csv")
        n_jpeg = len(list((run_dir / "frames").glob("*.jpg"))) if (run_dir / "frames").exists() else 0
        stats = profile_run_frames(frames, race, imu, n_jpeg)
        stats["run_id"] = run_id
        stats["source"] = str(run_dir)
        rows.append(stats)
        if (i + 1) % 25 == 0:
            print(f"  profiled {i + 1}/{len(runs)}")
    return pd.DataFrame(rows)


def add_era(df: pd.DataFrame) -> pd.DataFrame:
    """Coarse era from run timestamp YYYYMMDD in run_id."""
    def era(run_id: str) -> str:
        m = re.search(r"run_(\d{8})_", run_id)
        if not m:
            return "unknown"
        d = m.group(1)
        # Bucket by calendar day clusters visible in filenames.
        if d < "20260701":
            return "era_jun"
        if d < "20260715":
            return "era_early_jul"
        return "era_late_jul"

    out = df.copy()
    out["era"] = out["run_id"].map(era)
    out["depth_bin"] = np.where(out["deepest_gate"] <= 0, "g0",
                         np.where(out["deepest_gate"] == 1, "g1", "g2plus"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="multi-run .zip or recordings directory")
    ap.add_argument("--out", default="data/runs_manifest.csv")
    args = ap.parse_args()

    path = Path(args.input)
    print(f"Profiling {path} …")
    if path.is_file() and path.suffix.lower() == ".zip":
        df = profile_from_zip(path)
    else:
        df = profile_from_dir(path)
    df = add_era(df)
    df = df.sort_values("run_id").reset_index(drop=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out}  n={len(df)}  usable={int(df['usable'].sum())}")
    print(df.groupby(["era", "depth_bin"]).size().to_string())
    print("\nexclude reasons:")
    print(df.loc[~df["usable"], "exclude_reason"].value_counts().to_string())


if __name__ == "__main__":
    main()
