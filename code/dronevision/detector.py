"""
Stage 2 - classical gate detector.

Given the gate color mask, find the race gates and, for each, the four corners
of its *inner* square (the clean PnP target identified in Part 1, Appendix A).

Method
------
1. `findContours` with `RETR_CCOMP` so each red blob is returned as an outer
   contour (the gate frame) together with its holes (level-1 children).
2. For every outer contour large enough to matter, take its largest hole:
   the enclosed region bounded by the gate frame, i.e. the inner square.
3. Fit a rotated rectangle (`minAreaRect`) to that hole. The rectangle gives
   four ordered corners even when printed text / checker patterns nibble the
   inner edge, which a strict 4-point `approxPolyDP` would reject.
4. Shape-filter the candidate on aspect ratio and rectangularity, and score it
   so the controller can pick the *next* gate (biggest, most rectangular,
   most square).

No training and no labels are required; everything is derived from the known
color and shape of the gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .preprocessing import GateColorThresholds, gate_color_mask


# Outer / inner square sizes from the simulator spec (metres). Used to recover
# an approximate inner quad from the outer red frame when the hole is missing
# (point-blank / border overflow) — the Part 4 "small improvement".
GATE_INNER_M = 1.5
GATE_OUTER_M = 2.7
INNER_FROM_OUTER_SCALE = GATE_INNER_M / GATE_OUTER_M


@dataclass
class GateDetection:
    corners: np.ndarray        # (4, 2) float32, ordered TL, TR, BR, BL
    center: tuple              # (cx, cy) of the inner square, px
    inner_area: float          # hole area, px^2 (0 for outer-fallback)
    frame_area: float          # red-ring area, px^2
    aspect_ratio: float        # >= 1
    rectangularity: float      # hole_area / minAreaRect_area in [0, 1]
    score: float               # higher = more gate-like / nearer
    touches_border: bool       # True if the quad hits the image edge
    source: str = "inner"      # "inner" | "outer_fallback"


# --------------------------------------------------------------------------- #
# Corner ordering
# --------------------------------------------------------------------------- #
def order_quad(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL using the sum / difference trick."""
    pts = np.asarray(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()      # x - y ... actually y - x per column order
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(d)]
    bl = pts[np.argmax(d)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _touches_border(corners: np.ndarray, w: int, h: int, margin: int = 2) -> bool:
    x = corners[:, 0]
    y = corners[:, 1]
    return bool(
        (x <= margin).any() or (x >= w - 1 - margin).any()
        or (y <= margin).any() or (y >= h - 1 - margin).any()
    )


def _rect_stats(cnt: np.ndarray) -> tuple[np.ndarray, float, float, float, float, float] | None:
    """Return (corners TLTRBRBL, cx, cy, aspect, rectangularity, area) or None."""
    area = float(cv2.contourArea(cnt))
    (rcx, rcy), (rw, rh), ang = cv2.minAreaRect(cnt)
    if rw < 1.0 or rh < 1.0:
        return None
    aspect = max(rw, rh) / min(rw, rh)
    rectangularity = area / (rw * rh)
    corners = order_quad(cv2.boxPoints(((rcx, rcy), (rw, rh), ang)))
    return corners, float(rcx), float(rcy), float(aspect), float(rectangularity), area


def inner_corners_from_outer(outer_corners: np.ndarray) -> np.ndarray:
    """Scale an outer-frame quad toward its centre by INNER_FROM_OUTER_SCALE."""
    outer = np.asarray(outer_corners, dtype=np.float32)
    center = outer.mean(axis=0, keepdims=True)
    return (center + (outer - center) * INNER_FROM_OUTER_SCALE).astype(np.float32)


def _detection_from_hole(
    hole_cnt: np.ndarray,
    frame_area: float,
    w: int,
    h: int,
    max_aspect_ratio: float,
    min_rectangularity: float,
    min_inner_area: float,
) -> GateDetection | None:
    stats = _rect_stats(hole_cnt)
    if stats is None:
        return None
    corners, rcx, rcy, aspect, rectangularity, inner_area = stats
    if inner_area < min_inner_area:
        return None
    if aspect > max_aspect_ratio or rectangularity < min_rectangularity:
        return None
    score = inner_area * rectangularity / aspect
    return GateDetection(
        corners=corners,
        center=(rcx, rcy),
        inner_area=float(inner_area),
        frame_area=float(frame_area),
        aspect_ratio=aspect,
        rectangularity=rectangularity,
        score=float(score),
        touches_border=_touches_border(corners, w, h),
        source="inner",
    )


def _detection_from_outer_fallback(
    outer_cnt: np.ndarray,
    frame_area: float,
    w: int,
    h: int,
    max_aspect_ratio: float,
    min_rectangularity: float,
) -> GateDetection | None:
    """Approximate the 1.5 m inner square from the 2.7 m outer red frame."""
    stats = _rect_stats(outer_cnt)
    if stats is None:
        return None
    outer_corners, _ocx, _ocy, aspect, rectangularity, _ = stats
    if aspect > max_aspect_ratio + 0.4:  # slightly looser for partial frames
        return None
    if rectangularity < min_rectangularity - 0.15:
        return None
    corners = inner_corners_from_outer(outer_corners)
    rcx, rcy = float(corners[:, 0].mean()), float(corners[:, 1].mean())
    # Approximate inner area from scaled outer rect for scoring / ranking.
    side = np.linalg.norm(corners[0] - corners[1])
    inner_area = float(side * side)
    score = 0.55 * inner_area * max(rectangularity, 0.4) / max(aspect, 1.0)
    return GateDetection(
        corners=corners,
        center=(rcx, rcy),
        inner_area=inner_area,
        frame_area=float(frame_area),
        aspect_ratio=aspect,
        rectangularity=rectangularity,
        score=float(score),
        touches_border=_touches_border(corners, w, h),
        source="outer_fallback",
    )


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
def detect_gates(
    bgr: np.ndarray,
    thresholds: GateColorThresholds | None = None,
    min_frame_area: float = 250.0,
    min_inner_area: float = 100.0,
    max_aspect_ratio: float = 1.8,
    min_rectangularity: float = 0.60,
    mask: np.ndarray | None = None,
    allow_outer_fallback: bool = True,
) -> tuple[list[GateDetection], np.ndarray]:
    """Detect gates in a single BGR frame.

    Returns `(detections, mask)` where detections are sorted best-first; the
    first detection is the pipeline's guess at the *next* gate to fly through.

    When the inner hole is missing or the hole quad clips the image border
    (point-blank / edge overflow), optionally recover an approximate inner
    square from the outer red frame (`allow_outer_fallback=True`).
    """
    h, w = bgr.shape[:2]
    if mask is None:
        mask = gate_color_mask(bgr, thresholds)

    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    detections: list[GateDetection] = []
    if hierarchy is None:
        return detections, mask
    hierarchy = hierarchy[0]

    for i, cnt in enumerate(contours):
        if hierarchy[i][3] != -1:          # keep only outer contours (no parent)
            continue
        frame_area = cv2.contourArea(cnt)
        if frame_area < min_frame_area:
            continue

        # Collect child holes of this outer contour.
        child = hierarchy[i][2]
        holes = []
        while child != -1:
            holes.append(child)
            child = hierarchy[child][0]

        det: GateDetection | None = None
        if holes:
            hole = max(holes, key=lambda j: cv2.contourArea(contours[j]))
            det = _detection_from_hole(
                contours[hole], frame_area, w, h,
                max_aspect_ratio, min_rectangularity, min_inner_area,
            )
            # Point-blank / edge: hole exists but clips the border — prefer
            # outer-frame geometry when fallback is enabled.
            if (
                det is not None
                and det.touches_border
                and allow_outer_fallback
            ):
                fb = _detection_from_outer_fallback(
                    cnt, frame_area, w, h, max_aspect_ratio, min_rectangularity,
                )
                if fb is not None:
                    det = fb

        if det is None and allow_outer_fallback:
            det = _detection_from_outer_fallback(
                cnt, frame_area, w, h, max_aspect_ratio, min_rectangularity,
            )

        if det is not None:
            detections.append(det)

    detections.sort(key=lambda d: d.score, reverse=True)
    return detections, mask
