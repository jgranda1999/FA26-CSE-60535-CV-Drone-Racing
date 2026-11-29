#!/usr/bin/env python3
"""Train the Part 4 corner CNN on classical pseudo-labels (single- or multi-run)."""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dronevision.corner_cnn import (
    CROP_SIZE,
    CornerCNN,
    CropMeta,
    corners_bbox,
    crop_to_tensor,
)
from dronevision.preprocessing import load_run


class CornerDataset(Dataset):
    """Supports a single loaded Run or a recordings/ tree keyed by run_id."""

    def __init__(self, df: pd.DataFrame, run=None, recordings_root: str | None = None,
                 augment: bool = False):
        self.df = df.reset_index(drop=True)
        self.run = run
        self.recordings_root = recordings_root
        self.augment = augment
        self._by_id_single = None
        if run is not None:
            self._by_id_single = {int(r.frame_id): r for _, r in run.frames.iterrows()}

    def __len__(self) -> int:
        return len(self.df)

    def _read_bgr(self, row) -> np.ndarray:
        if self.run is not None:
            fr = self._by_id_single[int(row["frame_id"])]
            return self.run.read_frame(fr)
        # Fast path: read JPEG directly (no CSV parse / Run cache).
        path = os.path.join(self.recordings_root, str(row["run_id"]), "frames", str(row["file"]))
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(path)
        return bgr

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        bgr = self._read_bgr(row)

        h, w = bgr.shape[:2]
        corners = np.array(
            [[row.x0, row.y0], [row.x1, row.y1], [row.x2, row.y2], [row.x3, row.y3]],
            dtype=np.float32,
        )

        pad = 0.25
        if self.augment:
            pad = float(np.random.uniform(0.15, 0.40))
            corners = corners + np.random.normal(0, 1.5, corners.shape).astype(np.float32)

        x0, y0, x1, y1 = corners_bbox(corners, pad=pad, img_w=w, img_h=h)
        crop = bgr[y0:y1, x0:x1]
        if self.augment:
            if np.random.rand() < 0.5:
                crop = cv2.GaussianBlur(crop, (3, 3), 0)
            if np.random.rand() < 0.5:
                alpha = float(np.random.uniform(0.7, 1.3))
                beta = float(np.random.uniform(-20, 20))
                crop = np.clip(crop.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        crop_r = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_LINEAR)
        meta = CropMeta(x0=x0, y0=y0, x1=x1, y1=y1)
        target = meta.to_norm(corners).reshape(-1)
        x = crop_to_tensor(crop_r).squeeze(0)
        y = torch.from_numpy(target.astype(np.float32))
        return x, y


def run_epoch(model, loader, opt, loss_fn, device, train: bool) -> float:
    model.train(train)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        if train:
            opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        if train:
            loss.backward()
            opt.step()
        total += float(loss.item()) * len(x)
        n += len(x)
    return total / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="", help="optional single-run .zip/dir (legacy)")
    ap.add_argument("--recordings", default="", help="multi-run recordings/ root")
    ap.add_argument("--labels", default="data/labels.csv")
    ap.add_argument("--outdir", default="weights")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    labels = pd.read_csv(args.labels)
    train_df = labels[labels["split"] == "train"]
    val_df = labels[labels["split"] == "val"]
    print(f"train={len(train_df)}  val={len(val_df)}")

    multi = "run_id" in labels.columns and bool(args.recordings)
    if multi:
        print(f"multi-run mode from {args.recordings}")
        train_ds = CornerDataset(train_df, recordings_root=args.recordings, augment=True)
        val_ds = CornerDataset(val_df, recordings_root=args.recordings, augment=False)
    else:
        if not args.input:
            raise SystemExit("Provide --input for single-run or --recordings for multi-run")
        run = load_run(args.input)
        train_ds = CornerDataset(train_df, run=run, augment=True)
        val_ds = CornerDataset(val_df, run=run, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
    )

    model = CornerCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.SmoothL1Loss()

    best_val = float("inf")
    best_path = os.path.join(args.outdir, "corner_cnn.pt")
    history = []

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, opt, loss_fn, device, train=True)
        va = run_epoch(model, val_loader, opt, loss_fn, device, train=False)
        history.append((epoch, tr, va))
        print(f"epoch {epoch:02d}  train_loss={tr:.5f}  val_loss={va:.5f}")
        if va < best_val:
            best_val = va
            torch.save({"model": model.state_dict(), "val_loss": va, "epoch": epoch}, best_path)
            print(f"  saved {best_path}")

    hist_path = os.path.join(args.outdir, "train_history.csv")
    pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"]).to_csv(hist_path, index=False)
    print(f"best val_loss={best_val:.5f}  -> {best_path}")


if __name__ == "__main__":
    main()
