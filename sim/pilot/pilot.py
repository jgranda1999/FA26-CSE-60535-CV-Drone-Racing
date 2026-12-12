#!/usr/bin/env python3
"""Closed-loop vision pilot for the AI-GP interface (Gazebo bridge or the AI-GP sim).

Perception -> next-gate estimate -> guidance -> PX4 velocity setpoints.

Modes (which next-gate estimate drives the guidance):
  gt      ground-truth bearing/range/height from the referee (recording memory laps;
          random aim offsets and speeds so laps differ)
  det     Part 3-5 pipeline: top-ranked detection, held within a gate
  recall  course-memory recall only
  fused   EKF: gyro prediction + gated detections + recall (Part 1 design)

The vision modes use only the camera, the gyro, attitude (roll/pitch, AHRS
equivalent), vertical speed and the race status (active gate). They never read
the ground-truth stream; it is logged next to each frame for scoring.

Guidance (adapted from the UAV-ND autopilot design: slow down by distance,
turn toward the gate, aim through its centre): yaw rate proportional to the
bearing, forward speed reduced when the gate is off-axis or close, climb rate
proportional to the gate's height. Commands are body-frame velocities.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np
from pymavlink import mavutil

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "code"))

from aigp_io import JsonRX, VisionRX  # noqa: E402
from mav import MavLink  # noqa: E402

from dronevision import CameraModel, detect_gates, estimate_gate_pose  # noqa: E402
from dronevision.gate_ekf import Candidate, EKFParams, GateEKF  # noqa: E402

F, CX, CY = 320.0, 320.0, 180.0
# camera model for PX4 attitude conventions (pitch + nose up, roll + right wing down)
CAM = dict(tilt_up_deg=20.0, roll_gain=-1.0, pitch_gain=1.0)
# Calibrated on ground-truth training lap gt_seed1 (Gazebo): PnP range reads 3.4% short
# (the minAreaRect size bias found in Part 5) and gate height 0.34 m low (camera mount).
RANGE_SCALE, DZ_BIAS = 1.0 / 0.966, 0.34
LEAD_M = 4.0          # max gate-axis approach-point distance in front of the gate (--align)


def ray_level(u, v, roll, pitch, cam=CAM):
    """Pixel -> (horizontal bearing deg (+ right), tan(elevation)) in a gravity-level frame."""
    x, y = (u - CX) / F, (v - CY) / F
    ro = cam["roll_gain"] * roll
    xr = math.cos(ro) * x - math.sin(ro) * y
    yr = math.sin(ro) * x + math.cos(ro) * y
    e = math.radians(cam["tilt_up_deg"]) + cam["pitch_gain"] * pitch
    fwd = math.cos(e) + yr * math.sin(e)
    up = math.sin(e) - yr * math.cos(e)
    return math.degrees(math.atan2(xr, fwd)), up / max(math.hypot(fwd, xr), 1e-6)


def level_to_pixel(bearing_deg, tan_el, roll, pitch, cam=CAM):
    """Inverse of ray_level: a level-frame direction -> pixel (u, v), or None if behind the camera."""
    rt = math.tan(math.radians(bearing_deg))              # right / forward
    up = tan_el * math.sqrt(1 + rt * rt)                  # up / forward
    e = math.radians(cam["tilt_up_deg"]) + cam["pitch_gain"] * pitch
    zc = math.cos(e) + up * math.sin(e)                   # along the optical axis
    if zc <= 0.05:
        return None
    xr, yr = rt / zc, (math.sin(e) - up * math.cos(e)) / zc
    ro = cam["roll_gain"] * roll
    x = math.cos(ro) * xr + math.sin(ro) * yr
    y = -math.sin(ro) * xr + math.cos(ro) * yr
    return CX + F * x, CY + F * y


def perceive(bgr, roll, pitch, cam_model):
    dets, _ = detect_gates(bgr, allow_outer_fallback=True)
    out = []
    for k, d in enumerate(dets[:5]):
        u, v = float(d.corners[:, 0].mean()), float(d.corners[:, 1].mean())
        b, tan_el = ray_level(u, v, roll, pitch)
        pose = estimate_gate_pose(d.corners, cam_model)
        rng = float(np.linalg.norm(pose.tvec.ravel())) if pose else float("nan")
        rh = RANGE_SCALE * rng / math.sqrt(1 + tan_el ** 2) if np.isfinite(rng) else float("nan")
        # gate-axis approach point: PnP also gives the gate's ORIENTATION. Aiming at a point on the
        # gate's axis IN FRONT of it (min(LEAD_M, range - 3 m) ahead of the opening) first pulls the
        # drone onto the axis, then slides into the gate, so the crossing is square-on. Only from
        # clean, close inner-hole detections.
        aim_delta = float("nan")
        if pose and d.source != "outer_fallback" and not d.touches_border and rng < 14.0:
            R = cv2.Rodrigues(pose.rvec)[0]
            t, n = pose.tvec.ravel(), R[:, 2]
            n = n if float(n @ t) > 0 else -n                 # normal pointing away from the camera
            p_lead = t - float(np.clip(rng - 3.0, 0.0, LEAD_M)) * n   # in front of the gate
            if p_lead[2] > 0.5:
                b_lead, _ = ray_level(CX + F * p_lead[0] / p_lead[2], CY + F * p_lead[1] / p_lead[2], roll, pitch)
                aim_delta = b_lead - b
        out.append(dict(k=k, bearing=b, range=rh, dz=rh * tan_el + DZ_BIAS if np.isfinite(rh) else float("nan"),
                        outer=d.source == "outer_fallback", border=bool(d.touches_border), score=d.score,
                        quad=d.corners.astype(np.int32), aim_delta=aim_delta))
    return out


class RecallWorker:
    """Course-memory recall in a background thread, so a slow embedding (GPU shared with
    the simulator's renderer under WSL: stalls up to ~1 s were measured) never blocks the
    control loop. The loop submits the newest frame and reads the newest finished result."""

    def __init__(self, mem, embedder):
        import threading
        self.mem, self.emb = mem, embedder
        self.cv = threading.Condition()
        self.job = None            # (bgr, gate, t_frame)
        self.result = None         # (Recall, gate, t_frame)
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, bgr, gate, t_frame):
        with self.cv:
            self.job = (bgr, gate, t_frame)
            self.cv.notify()

    def latest(self, gate, now, max_age=0.5):
        r = self.result
        if r is None or r[1] != gate or now - r[2] > max_age:
            return None, (now - r[2]) if r else float("nan")
        return r[0], now - r[2]

    def _loop(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.job is not None)
                bgr, gate, t_frame = self.job
                self.job = None
            rc = self.mem.query(self.emb([bgr])[0], gate)
            self.result = (rc, gate, t_frame)


class Guidance:
    """Bearing/range/height -> body velocity + yaw rate.

    Far from the gate: yaw toward it, correct sideways offset with lateral
    velocity, cap speed by distance (v <= approach_min + approach_slope * range),
    and climb on the glide slope to the gate (feed-forward v * dz / range plus a
    proportional term). Within the commit distance (grows with speed): freeze
    heading and the vertical command and carry through the plane, latched until
    the gate index advances -- point-blank estimates are unreliable, the lesson
    recorded in the UAV-ND autopilot ("do not yaw-chase the gate").
    """

    def __init__(self, v_cruise=4.0, approach_slope=0.6, approach_min=1.5, commit_frac=0.8,
                 k_yaw=2.0, k_lat=1.2, k_z=1.0, vz_max=2.5, commit_m=3.0, commit_s=0.0, steer="yaw"):
        self.v, self.slope, self.vmin, self.cfrac = v_cruise, approach_slope, approach_min, commit_frac
        self.k_yaw, self.k_lat, self.k_z, self.vz_max = k_yaw, k_lat, k_z, vz_max
        self.commit_m = max(commit_m, commit_s * v_cruise)
        self.commit_gate, self.commit_t, self.commit_vy, self.commit_vz, self.commit_v = None, 0.0, 0.0, 0.0, 0.0
        self.last_v = 0.0
        self.steer = steer   # "yaw": turn the nose, small lateral nudge; "vector": point the velocity at the gate

    def __call__(self, gate, bearing, rng, dz, now):
        b = math.radians(bearing)
        lat = rng * math.sin(b) if np.isfinite(rng) else 0.0
        align = max(0.15, math.cos(b) ** 4) if abs(b) < math.pi / 2 else 0.1
        v = self.v * align
        if np.isfinite(rng):
            v = min(v, self.vmin + self.slope * rng)
        glide = v * dz / max(rng, 2.0) if np.isfinite(rng) and np.isfinite(dz) else 0.0
        vz_up = float(np.clip(glide + self.k_z * dz, -self.vz_max, self.vz_max)) if np.isfinite(dz) else 0.0
        if (self.commit_gate != gate and np.isfinite(rng) and rng < self.commit_m and abs(bearing) < 40):
            self.commit_gate, self.commit_t = gate, now
            self.commit_vy = float(np.clip(self.k_lat * lat, -1.5, 1.5))
            self.commit_vz = float(np.clip(0.8 * vz_up, -self.vz_max, self.vz_max))
            self.commit_v = max(self.cfrac * self.last_v, 2.5)
            if self.steer == "vector":      # freeze the whole velocity vector, aimed at the gate centre
                bb = float(np.clip(b, -0.6, 0.6))
                self.commit_vy = self.commit_v * math.sin(bb)
                self.commit_v = self.commit_v * math.cos(bb)
        if self.commit_gate == gate and now - self.commit_t < 2.5:
            return self.commit_v, self.commit_vy, 0.0, self.commit_vz
        yaw_rate = float(np.clip(self.k_yaw * b, -1.8, 1.8))
        self.last_v = v
        if self.steer == "vector":
            # velocity vector toward the gate: the sideways component no longer waits for the yaw
            bb = float(np.clip(b, -1.05, 1.05))
            spd = max(v, self.v * 0.5)
            return spd * math.cos(bb), spd * math.sin(bb), yaw_rate, vz_up
        vy = float(np.clip(self.k_lat * lat, -1.5, 1.5)) if abs(bearing) < 30 else 0.0
        return v, vy, yaw_rate, vz_up


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", required=True, choices=["gt", "det", "recall", "fused", "vision"])
    ap.add_argument("--memory", default=os.path.join(REPO, "data", "gz_memory",
                                                     os.environ.get("AIGP_COURSE", "aigp_course") + ".npz"),
                    help="course memory (one per course; default from AIGP_COURSE)")
    ap.add_argument("--out", required=True, help="run output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--v-cruise", type=float, default=4.0)
    ap.add_argument("--v-cruise-random", action="store_true", help="gt mode: random 3-5 m/s (memory laps)")
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--approach-slope", type=float, default=0.6, help="speed cap per metre of range")
    ap.add_argument("--approach-min", type=float, default=1.5)
    ap.add_argument("--commit-frac", type=float, default=0.8, help="fraction of speed carried through the gate")
    ap.add_argument("--commit-s", type=float, default=0.0, help="commit distance in seconds of flight (>= 3 m)")
    ap.add_argument("--vz-max", type=float, default=2.5)
    ap.add_argument("--steer", choices=["yaw", "vector"], default="yaw")
    ap.add_argument("--async-recall", action="store_true", help="run recall in a background thread")
    ap.add_argument("--recall-device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--align", action="store_true",
                    help="aim at a lead point behind the gate along its PnP normal (square-on crossings)")
    ap.add_argument("--assoc-nearest", action="store_true",
                    help="fused mode: nearest-gate association (always on in vision mode)")
    ap.add_argument("--recall-heading", action="store_true",
                    help="recall course-relative gate direction, then subtract the gyro heading")
    ap.add_argument("--rank-penalty", type=float, default=4.0, help="EKF cost per detector rank below top")
    ap.add_argument("--recall-lat-floor", type=float, default=2.0, help="m of lateral uncertainty in recall")
    ap.add_argument("--save-frames", action="store_true")
    ap.add_argument("--show", action="store_true", help="live pilot-view window with overlays")
    args = ap.parse_args()
    rnd = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if args.save_frames:
        os.makedirs(os.path.join(args.out, "frames"), exist_ok=True)

    vision, status, truth = VisionRX(5600), JsonRX(5601), JsonRX(5602, keep_history=True)
    L = MavLink()
    L.set_params()
    L.request_streams(50)
    cam_model = CameraModel()

    mem = embedder = recaller = None
    if args.mode in ("recall", "fused"):
        from dronevision.memory import CourseMemory, FrameEmbedder
        z = np.load(args.memory)
        # heading-compensated memory: store the gate direction relative to the course
        # (gyro heading + bearing) so a view at the same place but a different heading
        # still recalls the right bearing once the current heading is subtracted
        lab_b = z["bearing"] + z["heading"] if args.recall_heading and "heading" in z else z["bearing"]
        mem = CourseMemory(k=10).fit(z["emb"], z["gate"], lab_b, z["range"], z["dz"])
        if args.recall_device == "cpu":
            import torch
            torch.set_num_threads(4)
        # CPU: ~70 ms but bounded; GPU: faster alone but stalls up to ~1 s when it shares
        # the GPU with the simulator's renderer (measured under WSL)
        embedder = FrameEmbedder(device=args.recall_device)
        recaller = RecallWorker(mem, embedder) if args.async_recall else None
        print(f"memory: {len(mem)} frames", flush=True)
    ekf = GateEKF(EKFParams(q_bearing=100.0, recall_inflate=1.0, det_sigma_b_inner=2.0,
                            rank_penalty=args.rank_penalty, recall_lat_floor_m=args.recall_lat_floor,
                            assoc_nearest=args.mode == "vision" or args.assoc_nearest),
                  use_vision=True, use_recall=args.mode == "fused") if args.mode in ("fused", "vision") else None
    # map-agnostic look-ahead (mode "vision"): while approaching gate k the camera often already
    # sees gate k+1 off to the side; remember its course-relative direction (bearing + gyro heading)
    # and aim there after the pass. If nothing was seen, slow down and yaw-search.
    look = {"gate": None, "cr": None, "r": None, "dz": None, "t": -1e9}
    search = {"gate": None, "on": False, "dir": 1.0, "t_switch": 0.0, "psi0": 0.0}
    spacing = []          # range at which each new gate was first acquired (learned gate spacing)
    close_since = None    # time the estimate first said "at the gate" without the referee advancing
    aim = {"gate": None, "d": 0.0}   # smoothed gate-normal aim correction (deg)
    confirmed_gate = None            # last gate with an accepted detection (acquisition vs tracking)
    dz_f = {"x": None, "P": None, "gate": None}

    # GT memory laps use a random 3-5 m/s unless a speed is given explicitly
    v_cruise = (float(rnd.uniform(3.0, 5.0)) if args.mode == "gt" and args.v_cruise_random
                else args.v_cruise)
    guide = Guidance(v_cruise=v_cruise, approach_slope=args.approach_slope, approach_min=args.approach_min,
                     commit_frac=args.commit_frac, commit_s=args.commit_s, vz_max=args.vz_max, steer=args.steer)
    offsets = {g: (float(rnd.uniform(-0.2, 0.2)), float(rnd.uniform(-0.15, 0.15))) for g in range(20)}

    time.sleep(4.0)
    if not L.engage(timeout=45.0):
        print("could not engage offboard", flush=True)
        os._exit(2)
    t_up = time.time()
    while time.time() - t_up < 5.0:          # complete PX4 takeoff (ramp) before racing
        L.velocity(0, 0, -1.2)
        time.sleep(0.05)

    log = open(os.path.join(args.out, "frames.csv"), "w", newline="")
    w = None
    last_id, held, held_gate = -1, None, None
    prev_psi, prev_t = None, None
    t0 = time.time()
    while time.time() - t0 < args.timeout:
        fr = vision.wait(last_id, timeout=0.5)
        st = status.latest or {}
        if st.get("finished") or st.get("crashed"):
            break
        if fr is None or fr[0] == last_id:
            continue
        fid, sim_ns, wall, bgr = fr
        last_id = fid
        att = L.state.get("ATTITUDE")
        lp = L.state.get("LOCAL_POSITION_NED")
        roll, pitch = (att.roll, att.pitch) if att else (0.0, 0.0)
        gate = int(st.get("active_gate", 0))
        psi = L.state.get("gyro_yaw_deg", 0.0)
        dt = 0.0 if prev_t is None else min(wall - prev_t, 0.5)
        dpsi = 0.0 if prev_psi is None else psi - prev_psi
        prev_psi, prev_t = psi, wall

        t_a = time.perf_counter()
        cands = perceive(bgr, roll, pitch, cam_model)
        t_b = time.perf_counter()
        rc = None
        recall_age = float("nan")
        if recaller is not None:
            recaller.submit(bgr, gate, wall)
            rc, recall_age = recaller.latest(gate, wall)
            if rc is not None:
                import copy
                rc = copy.copy(rc)
        elif mem is not None:
            rc = mem.query(embedder([bgr])[0], gate)
        if (rc is None and recaller is not None and args.mode == "fused"
                and ekf is not None and ekf.gate != gate):
            # gate switch: async recall is still for the old gate; recall once synchronously so the
            # new track starts from memory, not from whatever gate happens to be in view
            rc = mem.query(embedder([bgr])[0], gate)
        if rc is not None and args.recall_heading:
            rc.bearing_deg = float((rc.bearing_deg - psi + 180.0) % 360.0 - 180.0)
        t_c = time.perf_counter()
        gt = truth.by_frame.get(fid) or truth.latest or {}

        # ---------------- next-gate estimate -----------------
        used = -1
        if args.mode == "gt":
            ob, odz = offsets[gate]
            r = gt.get("gt_range", float("nan"))
            b = gt.get("gt_bearing", 0.0) + math.degrees(math.atan2(ob, max(r, 2.0)))
            dz = gt.get("gt_dz", 0.0) + odz
        elif args.mode == "det":
            if cands:
                held, held_gate, used = cands[0], gate, 0
            if held is not None and held_gate == gate:
                b, r, dz = held["bearing"], held["range"], held["dz"]
            else:
                b, r, dz = 0.0, float("nan"), 0.0
        elif args.mode == "recall":
            b, r, dz = (rc.bearing_deg, rc.range_m, rc.dz_m) if rc else (0.0, float("nan"), 0.0)
        else:  # fused (memory) or vision (map-agnostic, no memory)
            ek = [Candidate(c["bearing"], c["range"], c["outer"], c["border"], c["k"]) for c in cands]
            if args.mode == "vision" and ekf.gate != gate:
                # gate switch. Priority: a PLAUSIBLY NEAR gate in view (nearest first; "near" from the
                # learned gate spacing, so a farther gate of a twisty course is not mistaken for the
                # next one) > look-ahead > search.
                fresh = look["gate"] == gate and wall - look["t"] < 3.0
                near_lim = max(18.0, 1.4 * float(np.median(spacing))) if spacing else 25.0
                near = sorted([c for c in cands if np.isfinite(c["range"]) and c["range"] <= near_lim],
                              key=lambda c: c["range"])
                search.update(gate=gate, on=not (near or fresh), t_switch=wall, psi0=psi)
                ekf.gate = gate
                close_since = None
                if near:
                    c0 = near[0]
                    ekf._init(c0["bearing"], c0["range"], 6.0, 8.0)
                    dz_f.update(x=c0["dz"] if np.isfinite(c0["dz"]) and not c0["outer"] else 0.0, P=4.0, gate=gate)
                    spacing.append(c0["range"])
                elif fresh:
                    b0 = (look["cr"] - psi + 180.0) % 360.0 - 180.0
                    # look-ahead gives a direction; its range may belong to a farther gate -> loose prior
                    r0 = min(look["r"], 30.0) if np.isfinite(look["r"]) else 15.0
                    ekf._init(b0, r0, 10.0, max(15.0, 0.8 * r0))
                    # its height may belong to a farther gate too: weak, clipped prior
                    dz_f.update(x=float(np.clip(look["dz"], -2.0, 2.0)) if np.isfinite(look["dz"]) else 0.0,
                                P=4.0, gate=gate)
                else:
                    ekf._init(0.0, 15.0, 60.0, 10.0)
                    dz_f.update(x=0.0, P=4.0, gate=gate)
            o = ekf.step(gate, dt, dpsi, ek, rc)
            b, r, used = o["bearing"], o["range"], o["used_cand"]
            # vertical: 1-D filter on gate height, predicted with vertical speed
            vz_up = -lp.vz if lp else 0.0
            if dz_f["gate"] != gate or dz_f["x"] is None:
                dz_f.update(x=rc.dz_m if rc and np.isfinite(rc.dz_m) else 0.0, P=4.0, gate=gate)
            else:
                dz_f["x"] -= vz_up * dt
                dz_f["P"] += 0.5 * dt
            meas = []
            # height noise from the Gazebo GT laps: inner-hole detections are accurate
            # (~0.05 m at 6-14 m); outer-fallback heights are biased (Part 5 P5.4) -> not used;
            # recalled height is coarse (laps fly different climb profiles) -> inflated x3
            if used >= 0 and np.isfinite(cands[used]["dz"]) and not cands[used]["outer"]:
                meas.append((cands[used]["dz"], (0.1 + 0.03 * max(cands[used]["range"], 1.0)) ** 2))
            if rc and np.isfinite(rc.dz_m):
                meas.append((rc.dz_m, (3.0 * rc.sigma_dz_m) ** 2))
            for zm, R in meas:
                K = dz_f["P"] / (dz_f["P"] + R)
                dz_f["x"] += K * (zm - dz_f["x"])
                dz_f["P"] *= (1 - K)
            dz = dz_f["x"]
            if args.mode == "vision":
                if used >= 0 and search["on"]:
                    spacing.append(r)            # first acquisition after a search
                # followed a gate to point-blank range but the referee did not advance: it was the
                # wrong gate (e.g. a later gate of a twisty course) -> forget it and search again
                close_since = (close_since or wall) if r < 1.0 else None
                if close_since is not None and wall - close_since > 1.0:
                    ekf._init(0.0, 15.0, 60.0, 10.0)
                    search.update(on=True, psi0=psi, t_switch=wall)
                    close_since = None
                if used >= 0:
                    search["on"] = False
                    # remember the most prominent OTHER gate in view as the next gate's direction
                    others = [c for c in cands if c["k"] != used and abs(c["bearing"] - cands[used]["bearing"]) > 6.0]
                    if others:
                        nb = max(others, key=lambda c: c["score"])
                        look.update(gate=gate + 1, cr=nb["bearing"] + psi, r=nb["range"], dz=nb["dz"], t=wall)
                        search["dir"] = 1.0 if nb["bearing"] > cands[used]["bearing"] else -1.0

        if used >= 0:
            confirmed_gate = gate
        b_guide = b
        if args.align and args.mode != "gt":
            if aim["gate"] != gate:
                aim.update(gate=gate, d=0.0)
            if used >= 0 and np.isfinite(cands[used]["aim_delta"]):
                aim["d"] = 0.7 * aim["d"] + 0.3 * float(np.clip(cands[used]["aim_delta"], -20.0, 20.0))
            if np.isfinite(r) and r < 14.0:
                b_guide = b + aim["d"]
        v, vy, yaw_rate, vz_up_cmd = guide(gate, b_guide, r, dz, wall)
        if args.mode == "vision" and confirmed_gate != gate and not search["on"]:
            # no gate confirmed in this frame: gentle vertical only (a wrong height prior must not
            # dive the drone into the ground before a detection confirms it)
            vz_up_cmd = float(np.clip(vz_up_cmd, -1.0, 1.0))
        if args.mode == "vision" and search["on"]:
            # nothing known about this gate yet: slow down and yaw toward the look-ahead side,
            # sweeping back the other way after ~120 deg, until a detection is accepted
            if abs(psi - search["psi0"]) > 120.0:
                search.update(dir=-search["dir"], psi0=psi)
            v, vy, yaw_rate, vz_up_cmd = min(v, 2.0), 0.0, 0.9 * search["dir"], 0.0
        L.velocity(v, vy, -vz_up_cmd, yaw_rate, frame=mavutil.mavlink.MAV_FRAME_BODY_NED)

        rec = dict(t=wall - t0, frame_id=fid, mode=args.mode, searching=bool(search["on"]) if args.mode == "vision" else False, latency_ms=1000 * (time.time() - wall),
                   perceive_ms=1000 * (t_b - t_a), recall_ms=1000 * (t_c - t_b), recall_age_ms=1000 * recall_age, active_gate=gate, n_cands=len(cands),
                   est_b=b, est_r=r, est_dz=dz, used=used, cmd_v=v, cmd_vy=vy, cmd_yaw=yaw_rate, cmd_vz=vz_up_cmd,
                   roll=roll, pitch=pitch, gyro_yaw=psi,
                   recall_b=rc.bearing_deg if rc else np.nan, recall_sim=rc.similarity if rc else np.nan,
                   gt_b=gt.get("gt_bearing", np.nan), gt_r=gt.get("gt_range", np.nan), gt_dz=gt.get("gt_dz", np.nan),
                   x=gt.get("x", np.nan), y=gt.get("y", np.nan), z=gt.get("z", np.nan), gt_yaw=gt.get("yaw", np.nan),
                   **{f"c{k}_{q}": c[q] for k, c in enumerate(cands[:3]) for q in ("bearing", "range", "dz")})
        if w is None:
            keys = list(rec.keys()) + [f"c{k}_{q}" for k in range(3) for q in ("bearing", "range", "dz")]
            w = csv.DictWriter(log, fieldnames=list(dict.fromkeys(keys)), extrasaction="ignore")
            w.writeheader()
        w.writerow(rec)
        # live view throttled to every 3rd frame at native size: drawing every frame on WSLg cost the
        # flight loop ~40% of its frames (30 -> 18.6 fps, recall age 34 -> 141 ms) in a live demo
        if args.show and fid % 3 == 0:
            vis = bgr.copy()
            for c in cands:      # detections: blue = accepted by the estimator, gray = others
                cv2.polylines(vis, [c["quad"]], True, (255, 180, 40) if c["k"] == used else (150, 150, 150),
                              2 if c["k"] == used else 1, cv2.LINE_AA)
            # estimate: bearing AND height projected back into the image (green crosshair);
            # if the gate is off-screen, an arrow at the image edge points to it
            px = (level_to_pixel(float(np.clip(b, -85, 85)), (dz - DZ_BIAS) / max(r, 0.5), roll, pitch)
                  if np.isfinite(r) and np.isfinite(dz) else None)
            if px and 0 <= px[0] < 640 and 0 <= px[1] < 360:
                pu, pv = int(px[0]), int(px[1])
                cv2.drawMarker(vis, (pu, pv), (60, 220, 80), cv2.MARKER_CROSS, 26, 2, cv2.LINE_AA)
            else:
                side = 630 if b > 0 else 10
                cv2.arrowedLine(vis, (320 + (150 if b > 0 else -150), 180), (side, 180), (60, 220, 80), 3,
                                tipLength=0.15)
            cv2.putText(vis, f"{args.mode}  gate {gate}  est b={b:+.1f} r={r:.1f} dz={dz:+.1f}", (8, 22),
                        0, 0.55, (255, 255, 255), 2)
            cv2.putText(vis, f"cmd v={v:.1f} vy={vy:+.1f} vz={vz_up_cmd:+.1f} yaw={yaw_rate:+.2f}  "
                        f"passed {len(st.get('passed', []))}/{st.get('n_gates', '?')}", (8, 44), 0, 0.5, (255, 255, 255), 1)
            cv2.imshow("pilot view", vis)
            cv2.waitKey(1)
        if args.save_frames:
            cv2.imwrite(os.path.join(args.out, "frames", f"{fid:06d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])

    st = status.latest or {}
    result = dict(mode=args.mode, seed=args.seed, v_cruise=v_cruise, lap_time=st.get("lap_time"),
                  course=os.environ.get("AIGP_COURSE", "aigp_course"), n_gates=st.get("n_gates"),
                  guidance=dict(approach_slope=args.approach_slope, approach_min=args.approach_min,
                                commit_frac=args.commit_frac, commit_s=args.commit_s, vz_max=args.vz_max, steer=args.steer),
                  splits=st.get("splits", []), passed=st.get("passed", []),
                  missed=st.get("missed", []), finished=st.get("finished", False),
                  crashed=st.get("crashed", False), elapsed=time.time() - t0,
                  frames=vision.n_complete, dropped=vision.n_dropped)
    json.dump(result, open(os.path.join(args.out, "result.json"), "w"), indent=1)
    print("RESULT", json.dumps(result), flush=True)
    log.close()
    if result["finished"] and not result["crashed"]:
        # after the finish line: brake to a hover, then hand over to PX4's LAND mode, instead of
        # dropping offboard setpoints (which triggers PX4's offboard-loss failsafe and looks like a crash)
        print("course finished: braking and landing", flush=True)
        t_end = time.time()
        while time.time() - t_end < 2.0:
            L.velocity(0, 0, 0)
            time.sleep(0.05)
        for _ in range(5):
            L.land()
            time.sleep(0.2)
    else:
        L.velocity(0, 0, 0)
    L.close()
    os._exit(0)


if __name__ == "__main__":
    main()
