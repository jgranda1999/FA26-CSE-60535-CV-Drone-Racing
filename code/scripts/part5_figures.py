#!/usr/bin/env python3
"""Part 5 report figures (test split + hand annotations).

  figures/part5_failures.jpg       - gallery of the four failure types vs. hand GT
  figures/part5_corner_bias.jpg    - zoomed corners: classical/heatmap vs. GT (size bias)
  figures/part5_confidence.png     - heatmap sigma_max vs. true corner error, with tau
  figures/part5_error_cdf.png      - CDF of true corner error per method
  figures/part5_offscreen.gif      - short clip: next gate leaves view -> false alarm

Overlay colours: white = hand ground truth, blue = classical, aqua = heatmap head.
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from dronevision import detect_gates  # noqa: E402
from dronevision.corner_heatmap import load_corner_heatmap, predict_heatmap_corners  # noqa: E402
from dronevision.detector import order_quad  # noqa: E402

# reference categorical palette, slots 1-3 (validated all-pairs, light mode)
HEX = {"classic": "#2a78d6", "cnn": "#eb6834", "hm": "#1baf7a"}
NAMES = {"classic": "Classical (Part 3/4)", "cnn": "Corner CNN (Part 4)", "hm": "Heatmap head (Part 5)"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def bgr(hexc: str) -> tuple[int, int, int]:
    h = hexc.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


WHITE = (255, 255, 255)
C_CL, C_HM = bgr(HEX["classic"]), bgr(HEX["hm"])


def quad(r, p) -> np.ndarray:
    return np.array([[r[f"{p}_{2 * k}"], r[f"{p}_{2 * k + 1}"]] for k in range(4)], np.float32)


def text(img, s, org, scale=0.45, color=WHITE):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_quad(img, q, color, scale=1.0, off=(0, 0), thick=2):
    pts = ((np.asarray(q) - off) * scale).astype(np.int32)
    cv2.polylines(img, [pts], True, color, thick, cv2.LINE_AA)


def read(rec_root, r):
    return cv2.imread(os.path.join(rec_root, r.run_id, "frames", r.file), cv2.IMREAD_COLOR)


def tile(rec_root, r, title, sub):
    img = read(rec_root, r)
    if isinstance(r.get("gt_0"), float) and np.isfinite(r.get("gt_0")):
        draw_quad(img, quad(r, "gt"), WHITE, thick=3)
    if np.isfinite(r.get("classic_0", np.nan)):
        draw_quad(img, quad(r, "classic"), C_CL, thick=3)
    if np.isfinite(r.get("hm_0", np.nan)):
        draw_quad(img, quad(r, "hm"), C_HM, thick=2)
    cv2.rectangle(img, (0, 0), (640, 44), (0, 0, 0), -1)
    text(img, title, (8, 18), 0.55)
    text(img, sub, (8, 37), 0.42, (210, 210, 210))
    return img


def legend_strip(width):
    s = np.full((30, width, 3), 24, np.uint8)
    x = 10
    for name, col in (("hand ground truth", WHITE), ("classical", C_CL), ("heatmap head (Part 5)", C_HM)):
        cv2.line(s, (x, 15), (x + 28, 15), col, 3, cv2.LINE_AA)
        text(s, name, (x + 36, 20), 0.5)
        x += 60 + 11 * len(name)
    return s


def grid(tiles, cols, scale=1.0):
    tiles = [cv2.resize(t, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) for t in tiles]
    h, w = tiles[0].shape[:2]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack([np.pad(t, ((3, 3), (3, 3), (0, 0)), constant_values=255) for t in tiles[i:i + cols]])
            for i in range(0, len(tiles), cols)]
    g = np.vstack(rows)
    return np.vstack([legend_strip(g.shape[1]), g])


def fig_failures(d, rec_root, out):
    picks = []
    ok = d[d.outcome == "correct_gate"].sort_values("classic_err_px", ascending=False)
    cats = [
        ("wrong_gate", d[d.outcome == "wrong_gate"].head(2), "WRONG GATE ranked first"),
        ("false_alarm", d[(d.outcome == "false_alarm")].head(2), "FALSE ALARM: next gate off-screen"),
        ("miss", d[d.outcome == "miss"].head(1), "MISS: distant gate"),
        ("worst", ok.head(3), "LARGE CORNER ERROR (correct gate)"),
    ]
    for _, sub, title in cats:
        for _, r in sub.iterrows():
            if r.outcome == "correct_gate":
                s = f"{r.run_id} f{r.frame_id} | err classic {r.classic_err_px:.1f}px  heatmap {r.hm_err_px:.1f}px  ({r.source})"
            elif r.outcome == "miss":
                s = f"{r.run_id} f{r.frame_id} | gate side {r.gt_side_px:.0f}px, no detection"
            else:
                s = f"{r.run_id} f{r.frame_id} | active gate {r.active_gate}, {int(r.n_dets)} det(s), pick: {r.source}"
            picks.append(tile(rec_root, r, title, s))
    cv2.imwrite(out, grid(picks, 2), [cv2.IMWRITE_JPEG_QUALITY, 88])


def fig_corner_bias(d, rec_root, out, n=6):
    ok = d[(d.outcome == "correct_gate") & (d.source == "inner")]
    ok = ok.iloc[(ok.classic_err_px - ok.classic_err_px.median()).abs().argsort()[:n]]  # typical frames
    crops = []
    for _, r in ok.iterrows():
        img = read(rec_root, r)
        g = order_quad(quad(r, "gt"))
        x0, y0 = np.floor(g.min(0) - 0.35 * r.gt_side_px).astype(int)
        x1, y1 = np.ceil(g.max(0) + 0.35 * r.gt_side_px).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0)
        crop = img[y0:y1, x0:x1]
        S = 300 / max(crop.shape[:2])
        crop = cv2.resize(crop, None, fx=S, fy=S, interpolation=cv2.INTER_NEAREST)
        draw_quad(crop, g, WHITE, S, (x0, y0), 2)
        draw_quad(crop, quad(r, "classic"), C_CL, S, (x0, y0), 2)
        draw_quad(crop, quad(r, "hm"), C_HM, S, (x0, y0), 1)
        canvas = np.full((330, 300, 3), 0, np.uint8)
        canvas[30:30 + crop.shape[0], :crop.shape[1]] = crop
        text(canvas, f"side {r.gt_side_px:.0f}px  err {r.classic_err_px:.1f}px", (6, 20), 0.5)
        crops.append(canvas)
    row = np.hstack([np.pad(c, ((3, 3), (3, 3), (0, 0)), constant_values=255) for c in crops])
    cv2.imwrite(out, np.vstack([legend_strip(row.shape[1]), row]), [cv2.IMWRITE_JPEG_QUALITY, 90])


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_confidence(d, tau, out):
    ok = d[d.outcome == "correct_gate"]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160, facecolor=SURF)
    style(ax)
    for src, mk, col, lab in (("inner", "o", HEX["hm"], "inner-hole detection"),
                              ("outer_fallback", "^", INK2, "outer-frame fallback")):
        s = ok[ok.source == src]
        ax.scatter(s.sigma_max, s.hm_err_px, s=40, marker=mk, color=col,
                   edgecolor=SURF, linewidth=1.2, label=f"{lab} (n={len(s)})", zorder=3)
    ax.axvline(tau, color=INK2, lw=1.2, ls="--")
    ax.text(tau, ax.get_ylim()[1] * 0.97, f"  gate τ = {tau:.1f} px (fixed on val)", color=INK2, fontsize=8.5, va="top")
    ax.set_yscale("log")
    ax.set_xlabel("heatmap spread σ_max, worst corner (px)", color=INK, fontsize=10)
    ax.set_ylabel("true corner error vs hand GT (px, log)", color=INK, fontsize=10)
    rho = ok[["sigma_max", "hm_err_px"]].corr(method="spearman").iloc[0, 1]
    ax.set_title(f"Heatmap confidence tracks true error on test (Spearman ρ = {rho:.2f})",
                 color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_error_cdf(d, out):
    ok = d[d.outcome == "correct_gate"]
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=160, facecolor=SURF)
    style(ax)
    ls = {"classic": "-", "cnn": "--", "hm": "-"}
    for m in ("classic", "cnn", "hm"):
        x = np.sort(ok[f"{m}_err_px"].to_numpy())
        y = np.arange(1, len(x) + 1) / len(x)
        ax.step(x, y, where="post", color=HEX[m], lw=2, ls=ls[m], label=f"{NAMES[m]}  median {np.median(x):.2f} px")
    ax.set_xscale("log")
    ax.set_xlabel("mean corner error vs hand ground truth (px, log)", color=INK, fontsize=10)
    ax.set_ylabel("fraction of frames ≤ x", color=INK, fontsize=10)
    ax.set_title(f"True corner error on test, correct-gate frames (n={len(ok)})", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, facecolor=SURF)
    plt.close(fig)


def fig_offscreen_gif(d, rec_root, hm_weights, out, run_id, frame_id, before=40, after=16):
    """Clip around an annotated false alarm, with live detector + heatmap overlays."""
    from PIL import Image

    frames = pd.read_csv(os.path.join(rec_root, run_id, "frames.csv")).sort_values("sim_time_ns").reset_index(drop=True)
    i = int(frames.index[frames.frame_id == frame_id][0])
    seg = frames.iloc[max(0, i - before): i + after]
    model, dev, tau = load_corner_heatmap(hm_weights)
    imgs = []
    for _, r in seg.iterrows():
        img = cv2.imread(os.path.join(rec_root, run_id, "frames", r.file))
        dets, _ = detect_gates(img, allow_outer_fallback=True)
        for j, dt in enumerate(dets):
            draw_quad(img, dt.corners, C_CL if j == 0 else (150, 150, 150), thick=4 if j == 0 else 2)
        if dets:
            p = predict_heatmap_corners(model, img, dets[0].corners, dev)
            draw_quad(img, p.corners, C_HM, thick=2)
            text(img, f"sigma_max {p.sigma_max:.1f}px {'ACCEPT' if p.sigma_max <= tau else 'REJECT'}", (8, 345), 0.5)
        cv2.rectangle(img, (0, 0), (640, 26), (0, 0, 0), -1)
        text(img, f"{run_id}  frame {r.frame_id}  active gate {r.gate_index}  detections {len(dets)}", (8, 18), 0.5)
        if r.frame_id == frame_id:
            text(img, "hand label: next gate NOT visible -> detector reports another gate", (8, 50), 0.55, (80, 80, 255))
        small = cv2.resize(img, (400, 225), interpolation=cv2.INTER_AREA)
        imgs.append(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    imgs = [im.quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=80, loop=0, optimize=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gt", default="data/part5_gt/gt_metrics.csv")
    ap.add_argument("--recordings", default="data/recordings")
    ap.add_argument("--hm-weights", default="code/weights/corner_heatmap.pt")
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--gif-run", default="run_20260705_003801")
    ap.add_argument("--gif-frame", type=int, default=524)
    args = ap.parse_args()

    d = pd.read_csv(args.gt)
    _, _, tau = load_corner_heatmap(args.hm_weights)
    os.makedirs(args.outdir, exist_ok=True)
    fig_failures(d, args.recordings, os.path.join(args.outdir, "part5_failures.jpg"))
    fig_corner_bias(d, args.recordings, os.path.join(args.outdir, "part5_corner_bias.jpg"))
    fig_confidence(d, tau, os.path.join(args.outdir, "part5_confidence.png"))
    fig_error_cdf(d, os.path.join(args.outdir, "part5_error_cdf.png"))
    fig_offscreen_gif(d, args.recordings, args.hm_weights, os.path.join(args.outdir, "part5_offscreen.gif"),
                      args.gif_run, args.gif_frame)
    print("wrote figures to", args.outdir)


if __name__ == "__main__":
    main()
