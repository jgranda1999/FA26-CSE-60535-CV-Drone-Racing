#!/usr/bin/env python3
"""Gazebo <-> AI-GP interface bridge + race referee (run with system python3 after env.sh).

Makes the Gazebo course look like the AI-GP simulator to the pilot:

  camera  /race_camera (gz)  ->  UDP :5600, AI-GP chunked-JPEG protocol
          header '<IHHIIQ' = frame_id, chunk_id, total_chunks, jpeg_size,
          payload_size, sim_time_ns   (same as PyAIPilotExample vision_rx.py)
  status  referee state      ->  UDP :5601, JSON ~20 Hz
          {active_gate, passed, missed, finished, crashed, sim_time}
  truth   per camera frame   ->  UDP :5602, JSON (memory recording / scoring only;
          the vision pilot never reads it): pose and the next gate's bearing
          (deg, + right), horizontal range (m) and height difference (m).

Referee: a gate is PASSED when the drone crosses the gate plane inside the
1.5 m opening (with a 0.1 m margin for the drone body) and MISSED when it crosses
the plane outside it; either way the active gate advances. The run is
CRASHED if the drone drops near the ground or stops making progress.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import sys
import threading
import time

import cv2
import numpy as np
from gz.msgs.image_pb2 import Image
from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node

HEADER = "<IHHIIQ"
CHUNK = 8000
INNER_HALF = 0.75 - 0.1
GROUND_Z = -3.0


def quat_to_euler(w, x, y, z):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class Bridge:
    def __init__(self, course_path: str, model: str, host: str, jpeg_q: int, log_dir: str | None):
        self.gates = json.load(open(course_path))["gates"]
        self.model = model
        self.addr = host
        self.q = jpeg_q
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 << 20)
        self.lock = threading.Lock()
        self.pose = None            # (x, y, z, roll, pitch, yaw), gz ENU
        self.sim_ns = 0
        self.frame_id = 0
        self.active = 0
        self.passed: list[int] = []
        self.sim_t = 0.0             # latest simulation time (s), from the pose stream
        self.t_start = None          # race clock starts when the drone leaves the pad
        self.splits: list[float] = []  # race time at each gate plane crossing
        self.lap_time = None
        self.missed: list[int] = []
        self.finished = False
        self.crashed = False
        self.prev_side = None
        self.best_progress = (0, float("inf"), time.time())
        self.log = open(os.path.join(log_dir, "truth.jsonl"), "w") if log_dir else None

    # ---------------------------------------------------------------- referee
    def _gate_frame(self, g, p):
        c, s = math.cos(g["yaw"]), math.sin(g["yaw"])
        d = np.array([p[0] - g["x"], p[1] - g["y"], p[2] - g["z"]])
        along = d[0] * c + d[1] * s           # along the opening normal
        lateral = -d[0] * s + d[1] * c
        return along, lateral, d[2]

    def _referee(self, p):
        if self.finished or self.crashed:
            return
        g = self.gates[self.active]
        along, lat, up = self._gate_frame(g, p)
        side = along > 0
        if self.prev_side is not None and side != self.prev_side and abs(along) < 2.0:
            ok = abs(lat) <= INNER_HALF and abs(up) <= INNER_HALF
            (self.passed if ok else self.missed).append(self.active)
            self.splits.append(round(self.sim_t - (self.t_start or self.sim_t), 3))
            print(f"[referee] t={self.splits[-1]:6.2f}s gate {self.active} {'PASSED' if ok else 'MISSED'} "
                  f"(lat {lat:+.2f} m, up {up:+.2f} m)", flush=True)
            self.active += 1
            self.prev_side = None
            if self.active >= len(self.gates):
                self.finished = True
                self.lap_time = self.splits[-1]
                print("[referee] course finished", flush=True)
            return
        self.prev_side = side
        if p[2] < GROUND_Z + 0.35:
            self.crashed = True
            print("[referee] CRASH (ground)", flush=True)
        # no-progress watchdog: distance to active gate must shrink within 8 s
        dist = math.dist(p[:3], (g["x"], g["y"], g["z"]))
        k, best, t = self.best_progress
        if k != self.active or dist < best - 0.5:
            self.best_progress = (self.active, dist, time.time())
        elif time.time() - t > 8.0 and self.started:
            self.crashed = True
            print("[referee] CRASH (no progress)", flush=True)

    started = False

    def next_gate_truth(self, p):
        if self.active >= len(self.gates):
            return None
        g = self.gates[self.active]
        dx, dy, dz = g["x"] - p[0], g["y"] - p[1], g["z"] - p[2]
        az = math.atan2(dy, dx)
        bearing = math.degrees((p[5] - az + math.pi) % (2 * math.pi) - math.pi)   # + right
        return dict(bearing=bearing, range=math.hypot(dx, dy), dz=dz)

    # ------------------------------------------------------------- callbacks
    def on_pose(self, msg: Pose_V):
        self.sim_t = msg.header.stamp.sec + msg.header.stamp.nsec * 1e-9
        for ps in msg.pose:
            if ps.name == self.model:
                o, q = ps.position, ps.orientation
                r, pi, y = quat_to_euler(q.w, q.x, q.y, q.z)
                with self.lock:
                    self.pose = (o.x, o.y, o.z, r, pi, y)
                    if self.t_start is None and math.hypot(o.x, o.y) > 0.5:
                        self.t_start = self.sim_t       # race clock: drone leaves the start pad
                    if not self.started and math.hypot(o.x, o.y) > 2.0:
                        self.started = True
                    self._referee(self.pose)
                break

    def on_image(self, msg: Image):
        a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(a, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.q])
        if not ok:
            return
        data = jpg.tobytes()
        sim_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nsec
        with self.lock:
            self.frame_id += 1
            fid, pose = self.frame_id, self.pose
            truth = self.next_gate_truth(pose) if pose else None
            active = self.active
        n = (len(data) + CHUNK - 1) // CHUNK
        for i in range(n):
            part = data[i * CHUNK:(i + 1) * CHUNK]
            self.sock.sendto(struct.pack(HEADER, fid, i, n, len(data), len(part), sim_ns) + part, (self.addr, 5600))
        if pose:
            rec = dict(frame_id=fid, sim_ns=sim_ns, wall=time.time(), active_gate=active,
                       x=pose[0], y=pose[1], z=pose[2], roll=pose[3], pitch=pose[4], yaw=pose[5],
                       **({f"gt_{k}": v for k, v in truth.items()} if truth else {}))
            self.sock.sendto(json.dumps(rec).encode(), (self.addr, 5602))
            if self.log:
                self.log.write(json.dumps(rec) + "\n")

    def status_loop(self):
        while True:
            with self.lock:
                st = dict(active_gate=self.active, passed=self.passed, missed=self.missed,
                          splits=self.splits, lap_time=self.lap_time,
                          finished=self.finished, crashed=self.crashed, n_gates=len(self.gates),
                          wall=time.time())
            self.sock.sendto(json.dumps(st).encode(), (self.addr, 5601))
            if self.log:
                self.log.flush()
            time.sleep(0.05)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--course", default=os.path.join(os.path.dirname(__file__), "course.json"))
    ap.add_argument("--model", default="racer")
    ap.add_argument("--world", default="aigp_course")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--log-dir", default=None)
    args = ap.parse_args()
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
    b = Bridge(args.course, args.model, args.host, args.jpeg_quality, args.log_dir)
    node = Node()
    node.subscribe(Pose_V, f"/world/{args.world}/dynamic_pose/info", b.on_pose)
    node.subscribe(Image, "/race_camera", b.on_image)
    threading.Thread(target=b.status_loop, daemon=True).start()
    print("aigp_bridge running: camera->:5600 status->:5601 truth->:5602", flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
