#!/usr/bin/env python3
"""Train the Part 5 heatmap corner head and fix its confidence gate on val.

Uses the *same* dataset class, crops, augmentation, pseudo-labels and train/val
rows as the Part 4 regressor (`train_corner_cnn.py`), so the two models differ
only in the head. After training, the gate threshold tau (image px of worst-
corner spread) is set to a percentile of the validation-run spreads and saved
in the checkpoint. The test split is never read here.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from train_corner_cnn import CornerDataset  # noqa: E402
from dronevision.corner_heatmap import (  # noqa: E402
    HEATMAP_SIZE, CornerHeatmapNet, heatmap_loss, soft_argmax,
)


def run_epoch(model, loader, opt, device, train: bool):
    model.train(train)
    tot, n, err, spreads = 0.0, 0, [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = heatmap_loss(logits, y)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        else:
            coords, spread, _ = soft_argmax(logits)
            e = (coords - y.reshape(-1, 4, 2)).norm(dim=-1).mean(-1) * 128  # crop px
            err.append(e.cpu())
            spreads.append(spread.max(-1).values.cpu())
        tot += float(loss.item()) * len(x)
        n += len(x)
    out = {"loss": tot / max(n, 1)}
    if err:
        out["crop_px_err_med"] = float(torch.cat(err).median())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--labels", default="data/labels_multi_train.csv")
    ap.add_argument("--outdir", default="code/weights")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--tau-percentile", type=float, default=95.0)
    ap.add_argument("--seed", type=int, default=60535)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.outdir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    labels = pd.read_csv(args.labels)
    assert not (labels["split"] == "test").any(), "test rows must never be used for training"
    tr_df, va_df = labels[labels.split == "train"], labels[labels.split == "val"]
    print(f"device={device} train={len(tr_df)} val={len(va_df)}")

    mk = lambda df, aug, sh: DataLoader(  # noqa: E731
        CornerDataset(df, recordings_root=args.recordings, augment=aug),
        batch_size=args.batch_size, shuffle=sh, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=args.num_workers > 0,
        worker_init_fn=lambda w: np.random.seed(args.seed + w),
    )
    tr_loader, va_loader = mk(tr_df, True, True), mk(va_df, False, False)

    model = CornerHeatmapNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best, best_path, hist = np.inf, os.path.join(args.outdir, "corner_heatmap.pt"), []

    for ep in range(1, args.epochs + 1):
        tr = run_epoch(model, tr_loader, opt, device, True)
        va = run_epoch(model, va_loader, opt, device, False)
        sched.step()
        hist.append(dict(epoch=ep, train_loss=tr["loss"], val_loss=va["loss"],
                         val_crop_px_err_med=va["crop_px_err_med"]))
        print(f"epoch {ep:02d} train={tr['loss']:.4f} val={va['loss']:.4f} "
              f"val_med_err={va['crop_px_err_med']:.2f} crop-px")
        if va["loss"] < best:
            best = va["loss"]
            torch.save({"model": model.state_dict(), "epoch": ep, "val_loss": best}, best_path)

    pd.DataFrame(hist).to_csv(os.path.join(args.outdir, "heatmap_train_history.csv"), index=False)

    # ---- fix tau on validation runs (image-pixel spread of the worst corner) ----
    from dronevision.corner_heatmap import load_corner_heatmap, predict_heatmap_corners
    import cv2

    model, device, _ = load_corner_heatmap(best_path)
    sig = []
    for _, r in va_df.iterrows():
        bgr = cv2.imread(os.path.join(args.recordings, r.run_id, "frames", r.file))
        seed = np.array([[r.x0, r.y0], [r.x1, r.y1], [r.x2, r.y2], [r.x3, r.y3]], np.float32)
        sig.append(predict_heatmap_corners(model, bgr, seed, device).sigma_max)
    tau = float(np.percentile(sig, args.tau_percentile))
    ck = torch.load(best_path, weights_only=False)
    ck.update(tau_px=tau, tau_percentile=args.tau_percentile, tau_source="val runs")
    torch.save(ck, best_path)
    print(f"best val_loss={best:.4f}  tau(p{args.tau_percentile:g} of val sigma_max)={tau:.2f} px"
          f"  val sigma_max median={np.median(sig):.2f} px  -> {best_path}")


if __name__ == "__main__":
    main()
