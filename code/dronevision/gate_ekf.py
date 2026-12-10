"""
Next-gate EKF fusing vision, IMU and course-memory recall (Part 1 state filter).

State (camera-relative, horizontal):  x = [b, r, v]
    b  bearing of the next gate (deg, + right of the optical axis)
    r  horizontal range to the next gate (m)
    v  closing speed (m/s)

Prediction (between frames, IMU):
    b <- b - dpsi            dpsi = gyro yaw increment (deg, body z), physics slope -1
    r <- r - v dt cos(b)
    v <- v                   (random walk)
Process noise grows near the gate, where translation moves the bearing fast.

Updates:
  * vision - every detector candidate is tested against the prediction with a
    Mahalanobis gate; the most consistent candidate (if any passes) updates
    (b, r). This is what lets the filter ignore a wrong gate or a false alarm
    that the detector ranked first (Part 5, P5.4c).
  * recall - course memory gives (b, r) with its own uncertainty every frame,
    whether or not the gate is visible.

On a gate pass (active gate index increments) the state is re-initialised
from recall, which is exactly when the new gate is most often out of view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

CHI2_2D_99 = 9.21
CHI2_1D_99 = 6.63

# Camera model fitted on training flights (memory_fit_bearing): tilt (deg),
# roll gain, pitch gain. Physically: 20 deg up-tilt (spec), gains ~1.
DEFAULT_BEARING_MODEL = (-20.7, 0.95, 1.03)


def horizontal_bearing(u: float, v: float, roll: float, pitch: float,
                       model=DEFAULT_BEARING_MODEL, f: float = 320.0,
                       cx: float = 320.0, cy: float = 180.0) -> float:
    """Pixel (u, v) -> horizontal bearing (deg, + right), using roll/pitch (rad, from AHRS)."""
    tilt, rs, ps = model
    x, y = (u - cx) / f, (v - cy) / f
    ro = rs * roll
    xr = np.cos(ro) * x - np.sin(ro) * y
    yr = np.sin(ro) * x + np.cos(ro) * y
    el = np.radians(tilt) + ps * pitch
    return float(np.degrees(np.arctan2(xr, np.cos(el) - np.sin(el) * yr)))


@dataclass
class EKFParams:
    q_bearing: float = 4.0        # deg^2 / s
    q_range: float = 1.0          # m^2 / s
    q_speed: float = 4.0          # (m/s)^2 / s
    near_m: float = 6.0           # bearing noise inflation scale near the gate
    det_sigma_b_inner: float = 1.0
    det_sigma_b_outer: float = 3.0
    det_sigma_r_inner: float = 0.10   # fraction of range
    det_sigma_r_outer: float = 0.30
    recall_inflate: float = 2.0       # recall errors are correlated frame to frame
    reacquire_after: int = 8          # frames of rejected-but-present detections before re-init
    init_sigma_b: float = 20.0
    init_sigma_r: float = 10.0
    init_speed: float = 6.0


@dataclass
class Candidate:
    bearing: float
    range: float
    outer: bool
    border: bool
    index: int


@dataclass
class GateEKF:
    p: EKFParams = field(default_factory=EKFParams)
    use_vision: bool = True
    use_recall: bool = True
    x: np.ndarray | None = None
    P: np.ndarray | None = None
    gate: int = -999
    rejected_streak: int = 0

    # -- helpers --------------------------------------------------------------
    def _init(self, b: float, r: float, sb: float, sr: float):
        v = self.x[2] if self.x is not None else self.p.init_speed
        self.x = np.array([b, max(r, 0.5), v], float)
        self.P = np.diag([sb ** 2, sr ** 2, 3.0 ** 2])
        self.rejected_streak = 0

    def _update(self, z, H, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(3) - K @ H) @ self.P
        self.x[1] = max(self.x[1], 0.3)

    def _maha(self, z, H, R) -> float:
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        return float(y @ np.linalg.solve(S, y))

    def _det_model(self, c: Candidate):
        sb = (self.p.det_sigma_b_outer if c.outer else self.p.det_sigma_b_inner) + (2.0 if c.border else 0.0)
        if np.isfinite(c.range):
            sr = (self.p.det_sigma_r_outer if c.outer else self.p.det_sigma_r_inner) * max(c.range, 1.0)
            return np.array([c.bearing, c.range]), np.array([[1., 0, 0], [0, 1., 0]]), np.diag([sb ** 2, sr ** 2]), CHI2_2D_99
        return np.array([c.bearing]), np.array([[1., 0, 0]]), np.array([[sb ** 2]]), CHI2_1D_99

    # -- main step ------------------------------------------------------------
    def step(self, active_gate: int, dt: float, dpsi_deg: float,
             cands: list[Candidate], recall=None) -> dict:
        """Advance one frame. Returns the estimate and which candidate was used."""
        new_gate = active_gate != self.gate
        if new_gate or self.x is None:
            self.gate = active_gate
            if self.use_recall and recall is not None:
                self._init(recall.bearing_deg, recall.range_m,
                           max(recall.sigma_bearing_deg * self.p.recall_inflate, 3.0),
                           max(recall.sigma_range_m * self.p.recall_inflate, 2.0))
            elif self.use_vision and cands:
                c = cands[0]
                self._init(c.bearing, c.range if np.isfinite(c.range) else 15.0,
                           self.p.init_sigma_b, self.p.init_sigma_r)
            else:
                self._init(0.0, 15.0, self.p.init_sigma_b * 2, self.p.init_sigma_r)
        else:
            # --- predict with IMU ---
            b, r, v = self.x
            self.x = np.array([b - dpsi_deg, max(r - v * dt * np.cos(np.radians(b)), 0.3), v])
            F = np.array([[1, 0, 0],
                          [v * dt * np.sin(np.radians(b)) * np.pi / 180, 1, -dt * np.cos(np.radians(b))],
                          [0, 0, 1]])
            near = 1.0 + (self.p.near_m / max(self.x[1], 0.5)) ** 2
            Q = np.diag([self.p.q_bearing * near, self.p.q_range, self.p.q_speed]) * max(dt, 1e-3)
            self.P = F @ self.P @ F.T + Q

        used = -1
        if self.use_vision and cands:
            scored = []
            for c in cands:
                z, H, R, gate = self._det_model(c)
                scored.append((self._maha(z, H, R) / gate, c, z, H, R))
            best = min(scored, key=lambda s: s[0])
            if best[0] <= 1.0:
                self._update(best[2], best[3], best[4])
                used = best[1].index
                self.rejected_streak = 0
            else:
                self.rejected_streak += 1
                # persistent, unexplained detections: if recall is not anchoring
                # the track, re-acquire on the top candidate
                if self.rejected_streak >= self.p.reacquire_after and not self.use_recall:
                    c = cands[0]
                    self._init(c.bearing, c.range if np.isfinite(c.range) else self.x[1],
                               self.p.det_sigma_b_outer * 2, self.p.init_sigma_r)
                    used = c.index
        if self.use_recall and recall is not None and not new_gate:
            R = np.diag([(recall.sigma_bearing_deg * self.p.recall_inflate) ** 2,
                         (recall.sigma_range_m * self.p.recall_inflate) ** 2])
            self._update(np.array([recall.bearing_deg, recall.range_m]), np.array([[1., 0, 0], [0, 1., 0]]), R)

        return dict(bearing=float(self.x[0]), range=float(self.x[1]),
                    sigma_bearing=float(np.sqrt(self.P[0, 0])), used_cand=used)
