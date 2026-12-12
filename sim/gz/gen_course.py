#!/usr/bin/env python3
"""Generate a seeded N-gate race course (Gazebo ENU) for closed-loop tests and demos.

The 6-gate AI-GP course is almost straight. This generator makes a longer course
closer to a full ~20-gate AI-GP track, with the features that stress a vision pilot:

  * gentle bends (next gate visible) and a few SHARP turns of 50-70 deg, where the
    next gate is outside the 90 deg camera view right after a pass -- the case
    course memory was designed for (Part 1, Part 5 P5.4c);
  * climbs and descents (gate centres between 0 and 12 m above the pad);
  * gates facing along the flight path, 16-28 m apart, path never crossing itself.

Output: sim/gz/<name>.json  {"frame": "gazebo ENU", "gates": [{id, x, y, z, yaw}]}
(z = centre of the 1.5 m opening, yaw = direction of travel through the gate).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random


def seg_dist(p, a, b) -> float:
    ax, ay, bx, by = a[0], a[1], b[0], b[1]
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / max(dx * dx + dy * dy, 1e-9)))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


PROFILES = {
    # default: long, mostly flowing course with a sharp turn every few gates (course20, map_a-c)
    "default": dict(first_L=22.0, gentle_L=(16, 26), gentle_turn=28, sharp_L=(20, 28), sharp_turn=(50, 70),
                    flip_p=0.6, clearance=14.0, dz=(-2.5, 3.5), z_max=12.0),
    # technical: compact and twisty -- short gaps, frequent near-hairpins, S-curves
    "technical": dict(first_L=15.0, gentle_L=(9, 14), gentle_turn=35, sharp_L=(10, 15), sharp_turn=(60, 95),
                      flip_p=0.7, clearance=9.0, dz=(-2.0, 2.5), z_max=8.0),
}


def generate(n: int, seed: int, sharp_every: int = 4, profile: str = "default"):
    P = PROFILES[profile]
    rnd = random.Random(seed)
    for _attempt in range(2000):
        pts = [(0.0, 0.0, 1.0)]              # start pad (drone spawns facing -x)
        heading = math.pi
        gates, ok = [], True
        turn_side = rnd.choice([-1, 1])
        for i in range(n):
            if i == 0:
                dh, L = 0.0, P["first_L"]
            elif i % sharp_every == 0:        # sharp turn: next gate off-screen after the pass
                turn_side = -turn_side if rnd.random() < P["flip_p"] else turn_side
                dh, L = turn_side * math.radians(rnd.uniform(*P["sharp_turn"])), rnd.uniform(*P["sharp_L"])
            else:
                dh, L = math.radians(rnd.uniform(-P["gentle_turn"], P["gentle_turn"])), rnd.uniform(*P["gentle_L"])
            heading += dh
            x0, y0, z0 = pts[-1]
            z = min(P["z_max"], max(0.0, z0 + rnd.uniform(*P["dz"])))
            p = (x0 + L * math.cos(heading), y0 + L * math.sin(heading), z)
            # no self-intersection: stay clear of all earlier path segments (except the last)
            if any(seg_dist(p, pts[k], pts[k + 1]) < P["clearance"] for k in range(len(pts) - 2)):
                ok = False
                break
            pts.append(p)
            gates.append(dict(id=i, x=round(p[0], 3), y=round(p[1], 3), z=round(p[2], 3),
                              yaw=round(math.atan2(math.sin(heading), math.cos(heading)), 4)))
        if ok:
            return gates
    raise RuntimeError("could not generate a non-crossing course; try another seed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=60535)
    ap.add_argument("--name", default="course20")
    ap.add_argument("--sharp-every", type=int, default=4, help="a sharp turn every N gates")
    ap.add_argument("--profile", default="default", choices=sorted(PROFILES))
    ap.add_argument("--outdir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()
    gates = generate(args.n, args.seed, args.sharp_every, args.profile)
    out = os.path.join(args.outdir, f"{args.name}.json")
    json.dump(dict(frame="gazebo ENU", generator=f"gen_course.py --n {args.n} --seed {args.seed} --sharp-every {args.sharp_every} --profile {args.profile}",
                   gates=gates), open(out, "w"), indent=1)
    turns = [abs(math.degrees((gates[i]["yaw"] - gates[i - 1]["yaw"] + math.pi) % (2 * math.pi) - math.pi))
             for i in range(1, len(gates))]
    length = sum(math.dist((a["x"], a["y"], a["z"]), (b["x"], b["y"], b["z"])) for a, b in zip(gates, gates[1:]))
    print(f"wrote {out}: {len(gates)} gates, path {length:.0f} m, "
          f"sharp turns (>45 deg) at gates {[i for i, t in enumerate(turns, 1) if t > 45]}, "
          f"height {min(g['z'] for g in gates):.1f}..{max(g['z'] for g in gates):.1f} m")


if __name__ == "__main__":
    main()
