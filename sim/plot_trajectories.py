#!/usr/bin/env python3
"""Top-view figure of the closed-loop flights (figures/gz_trajectories.png) from data/gz_runs/show_* runs."""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
C = {"gt": "#52514e", "det": "#eb6834", "vision": "#2a78d6", "fused": "#1baf7a"}
LBL = {"gt": "perfect perception", "det": "detection only", "vision": "vision, no memory", "fused": "vision + course memory"}
PANELS = [("tech20", "tech20 (compact, 9 sharp turns), 5 m/s", [("gt", 5, 1), ("det", 5, 1), ("vision", 5, 1), ("fused", 5, 1)]),
          ("map_a", "map_a (unseen), 7 m/s", [("gt", 7, 1), ("det", 7, 1), ("vision", 7, 1)]),
          ("course20", "course20, 7 m/s", [("gt", 7, 1), ("det", 7, 1), ("vision", 7, 2)])]

fig, axs = plt.subplots(1, 3, figsize=(16, 6.2), dpi=120, facecolor="#fcfcfb", gridspec_kw={"width_ratios": [1, 0.75, 1.35]})
for ax, (course, title, runs) in zip(axs, PANELS):
    for q in json.load(open(os.path.join(REPO, "sim", "gz", f"{course}.json")))["gates"]:
        s = 1.4 if course == "tech20" else 2.6
        dx, dy = s * math.cos(q["yaw"] + math.pi / 2), s * math.sin(q["yaw"] + math.pi / 2)
        ax.plot([q["x"] - dx, q["x"] + dx], [q["y"] - dy, q["y"] + dy], c="#0b0b0b", lw=2.6, zorder=4, solid_capstyle="butt")
        ax.annotate(str(q["id"]), (q["x"], q["y"]), xytext=(3, 3), textcoords="offset points", fontsize=7, color="#52514e")
    for mode, v, seed in runs:
        d = os.path.join(REPO, "data", "gz_runs", f"show_{course}_{mode}_v{v}_seed{seed}")
        f = pd.read_csv(os.path.join(d, "frames.csv")).dropna(subset=["x", "y"])
        r = json.load(open(os.path.join(d, "result.json")))
        ok = len(r["passed"]) == r["n_gates"] and not r["crashed"]
        lab = f"{LBL[mode]}: " + (f"{r['lap_time']:.1f} s" if ok else f"{len(r['passed'])}/20, crashed")
        ax.plot(f.x, f.y, c=C[mode], lw=2.0 if mode in ("vision", "fused") else 1.4, label=lab,
                ls="--" if mode == "gt" else "-", zorder=3 if mode in ("vision", "fused") else 2)
        if not ok:
            ax.plot(f.x.iloc[-1], f.y.iloc[-1], "x", c=C[mode], ms=9, mew=2.5, zorder=5)
    ax.plot(0, 0, "^", c="#0b0b0b", ms=8, zorder=5)
    ax.set_aspect("equal")
    ax.grid(alpha=.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8, colors="#52514e")
    ax.set_title(title, loc="left", fontsize=10.5, color="#0b0b0b")
    ax.legend(fontsize=8, frameon=False, loc="best", labelcolor="#52514e")
fig.suptitle("Closed-loop flights in Gazebo (top view). Black bars = gates, ▲ = start, × = crash.", x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(REPO, "figures", "gz_trajectories.png"), facecolor="#fcfcfb")
print("wrote figures/gz_trajectories.png")
