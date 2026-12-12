#!/usr/bin/env python3
"""Render a recorded closed-loop lap (run with --save-frames) as an MP4 + a short GIF highlight.

Each frame shows the pilot's view with the overlays it saw live: blue = the detection the
estimator accepted, gray = other gates, green cross = the pilot's 3-D next-gate estimate
projected into the image (an edge arrow when it is off-screen), plus gate count, speed
command and race clock. A top-down inset shows the course and the drone's position.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import cv2
import imageio.v2 as imageio
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pilot"))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
import pilot  # noqa: E402
from dronevision import CameraModel  # noqa: E402

GREEN, BLUE, GRAY, WHITE = (60, 220, 80), (255, 180, 40), (150, 150, 150), (255, 255, 255)


def text(img, s, org, scale=0.5, color=WHITE, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def inset(course, path_xy, cur, size=150):
    xs = [0] + [g["x"] for g in course] + [p[0] for p in path_xy]
    ys = [0] + [g["y"] for g in course] + [p[1] for p in path_xy]
    x0, x1, y0, y1 = min(xs) - 5, max(xs) + 5, min(ys) - 5, max(ys) + 5
    s = (size - 10) / max(x1 - x0, y1 - y0)
    to = lambda x, y: (int(5 + (x - x0) * s), int(size - 5 - (y - y0) * s))  # noqa: E731
    im = np.full((size, size, 3), 30, np.uint8)
    for g in course:
        dx, dy = 1.6 * math.cos(g["yaw"] + math.pi / 2), 1.6 * math.sin(g["yaw"] + math.pi / 2)
        cv2.line(im, to(g["x"] - dx, g["y"] - dy), to(g["x"] + dx, g["y"] + dy), (40, 110, 255), 2)
    if len(path_xy) > 1:
        cv2.polylines(im, [np.array([to(*p) for p in path_xy], np.int32)], False, (120, 175, 27), 1, cv2.LINE_AA)
    cv2.circle(im, to(*cur), 4, WHITE, -1)
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True, help="data/gz_runs/<run> recorded with --save-frames")
    ap.add_argument("--course", required=True)
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--gif", default=None, help="optional GIF highlight")
    ap.add_argument("--gif-gates", default="11,17", help="gate range for the GIF highlight")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    f = pd.read_csv(os.path.join(args.run, "frames.csv"))
    res = json.load(open(os.path.join(args.run, "result.json")))
    course = json.load(open(os.path.join(HERE, "gz", f"{args.course}.json")))["gates"]
    cam = CameraModel()
    fps = len(f) / max(f.t.max(), 1.0)
    w = imageio.get_writer(args.out, fps=round(fps), codec="libx264", quality=5, macro_block_size=8)
    g0, g1 = (int(x) for x in args.gif_gates.split(","))
    gif_frames, path = [], []
    for i, r in f.iterrows():
        p = os.path.join(args.run, "frames", f"{int(r.frame_id):06d}.jpg")
        img = cv2.imread(p)
        if img is None:
            continue
        cands = pilot.perceive(img, r.roll, r.pitch, cam)
        for c in cands:
            used = c["k"] == r.used
            cv2.polylines(img, [c["quad"]], True, BLUE if used else GRAY, 2 if used else 1, cv2.LINE_AA)
        if np.isfinite(r.est_r) and np.isfinite(r.est_dz):
            px = pilot.level_to_pixel(float(np.clip(r.est_b, -85, 85)), (r.est_dz - pilot.DZ_BIAS) / max(r.est_r, 0.5),
                                      r.roll, r.pitch)
            if px and 0 <= px[0] < 640 and 0 <= px[1] < 360:
                cv2.drawMarker(img, (int(px[0]), int(px[1])), GREEN, cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
            else:
                side = 630 if r.est_b > 0 else 10
                cv2.arrowedLine(img, (320 + (150 if r.est_b > 0 else -150), 180), (side, 180), GREEN, 3, tipLength=0.15)
        if np.isfinite(r.x):
            path.append((r.x, r.y))
        gate = int(r.active_gate)
        cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
        text(img, f"{args.title}   next gate {min(gate, len(course) - 1)}   passed {gate}/{len(course)}", (8, 20), 0.55)
        text(img, f"t {r.t:5.1f} s   cmd {r.cmd_v:.1f} m/s", (470, 350), 0.5)
        if path:
            im = inset(course, path, path[-1])
            img[36:36 + im.shape[0], 640 - im.shape[1] - 6:640 - 6] = im
        w.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        if args.gif and g0 <= gate <= g1 and i % 3 == 0:
            gif_frames.append(cv2.cvtColor(cv2.resize(img, (400, 225), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    w.close()
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, {fps:.0f} fps); lap {res.get('lap_time')} s")
    if args.gif and gif_frames:
        from PIL import Image
        ims = [Image.fromarray(a).quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
               for a in gif_frames]
        ims[0].save(args.gif, save_all=True, append_images=ims[1:], duration=int(3000 / fps), loop=0, optimize=True)
        print(f"wrote {args.gif} ({os.path.getsize(args.gif) / 1e6:.1f} MB, {len(ims)} frames)")


if __name__ == "__main__":
    main()
