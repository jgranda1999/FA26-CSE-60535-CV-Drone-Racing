#!/usr/bin/env python3
"""Train the Part 4 corner CNN on classical pseudo-labels."""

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
    def __init__(self, run, df: pd.DataFrame, augment: bool = False):
        self.run = run
        self.df = df.reset_index(drop=True)
        self.augment = augment
        # Index frames by frame_id for fast lookup.
        self._by_id = {int(r.frame_id): r for _, r in run.frames.iterrows()}

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        fr = self._by_id[int(row["frame_id"])]
        bgr = self.run.read_frame(fr)
        h, w = bgr.shape[:2]
        corners = np.array(
            [[row.x0, row.y0], [row.x1, row.y1], [row.x2, row.y2], [row.x3, row.y3]],
            dtype=np.float32,
        )

        pad = 0.25
        if self.augment:
            pad = float(np.random.uniform(0.15, 0.40))
            # Small corner jitter before cropping (still within classical noise).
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
        target = meta.to_norm(corners).reshape(-1)  # (8,)
        x = crop_to_tensor(crop_r).squeeze(0)       # 3xHxW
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
    ap.add_argument("--input", required=True, help="run .zip or directory")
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

    run = load_run(args.input)
    labels = pd.read_csv(args.labels)
    train_df = labels[labels["split"] == "train"]
    val_df = labels[labels["split"] == "val"]
    print(f"train={len(train_df)}  val={len(val_df)}")

    train_loader = DataLoader(
        CornerDataset(run, train_df, augment=True),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
    )
    val_loader = DataLoader(
        CornerDataset(run, val_df, augment=False),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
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
