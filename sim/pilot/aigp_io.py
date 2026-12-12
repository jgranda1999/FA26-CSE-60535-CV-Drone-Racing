"""
Receivers for the AI-GP simulator interface (also served by sim/gz/aigp_bridge.py).

VisionRX implements the PyAIPilotExample chunked-JPEG protocol with the fix
planned in Part 2 for the 30% frame loss: a dedicated receive thread and a
large socket buffer, keeping only the newest complete frame.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time

import cv2
import numpy as np

HEADER = "<IHHIIQ"
HSZ = struct.calcsize(HEADER)


class VisionRX:
    def __init__(self, port: int = 5600, host: str = "0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        self.sock.bind((host, port))
        self.sock.settimeout(0.5)
        self.cond = threading.Condition()
        self.latest = None          # (frame_id, sim_ns, wall, bgr)
        self.n_complete = 0
        self.n_dropped = 0
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        parts: dict[int, dict] = {}
        while self._run:
            try:
                pkt, _ = self.sock.recvfrom(65536)
            except socket.timeout:
                continue
            fid, cid, total, size, psz, sim_ns = struct.unpack(HEADER, pkt[:HSZ])
            f = parts.setdefault(fid, {"chunks": {}, "total": total, "ns": sim_ns})
            f["chunks"][cid] = pkt[HSZ:HSZ + psz]
            if len(f["chunks"]) == f["total"]:
                data = b"".join(f["chunks"][i] for i in range(f["total"]))
                del parts[fid]
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                with self.cond:
                    self.latest = (fid, sim_ns, time.time(), img)
                    self.n_complete += 1
                    self.cond.notify_all()
            # drop stale partial frames
            if len(parts) > 8:
                for k in sorted(parts)[:-8]:
                    del parts[k]
                    self.n_dropped += 1

    def wait(self, last_id: int, timeout: float = 1.0):
        with self.cond:
            self.cond.wait_for(lambda: self.latest is not None and self.latest[0] != last_id, timeout)
            return self.latest

    def close(self):
        self._run = False


class JsonRX:
    """Latest-value receiver for the JSON status (:5601) or truth (:5602) streams."""

    def __init__(self, port: int, keep_history: bool = False):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)
        self.latest: dict | None = None
        self.by_frame: dict[int, dict] = {} if keep_history else None
        self._run = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self._run:
            try:
                pkt, _ = self.sock.recvfrom(65536)
            except socket.timeout:
                continue
            d = json.loads(pkt)
            self.latest = d
            if self.by_frame is not None and "frame_id" in d:
                self.by_frame[d["frame_id"]] = d
                if len(self.by_frame) > 2000:
                    for k in sorted(self.by_frame)[:500]:
                        del self.by_frame[k]

    def close(self):
        self._run = False
