"""
Course memory and recall (Part 1 research component, built in the Part 5 extension).

The course is identical on every flight, so a frame that *looks like* a frame
from an earlier flight was probably taken from about the same place. The
memory stores, for frames of past (training) flights:

    embedding  - a global appearance descriptor of the whole frame
    label      - where the NEXT gate was relative to the camera at that moment:
                 horizontal bearing (deg, + right) and horizontal range (m)
    key        - the active gate index (reported live by the simulator)

Recall embeds the current frame, takes the k most similar stored frames with
the same active gate, and returns a robust (median) bearing / range plus an
uncertainty from the neighbours' spread and their similarity. Because it only
needs the image, recall works whether or not the next gate is visible, which
is the case where live detection fails (Part 5, P5.4c).

The descriptor is an ImageNet ResNet-18 global-average-pooled feature
(512-d, L2-normalised). No training on race data is involved, so the memory
recalls *place*, not *action*, as designed in Part 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
class FrameEmbedder:
    """ResNet-18 (ImageNet) global descriptor for a 640x360 BGR frame."""

    def __init__(self, device: str | None = None, size: tuple[int, int] = (320, 180)):
        import torchvision

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        self.net = net.eval().to(self.device)
        self.size = size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, bgr_batch: list[np.ndarray]) -> np.ndarray:
        x = np.stack([cv2.cvtColor(cv2.resize(b, self.size, interpolation=cv2.INTER_AREA),
                                   cv2.COLOR_BGR2RGB) for b in bgr_batch]).astype(np.float32) / 255.0
        t = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
        f = self.net((t - self.mean) / self.std)
        return F.normalize(f, dim=1).cpu().numpy().astype(np.float32)


# --------------------------------------------------------------------------- #
# Memory
# --------------------------------------------------------------------------- #
@dataclass
class Recall:
    bearing_deg: float
    range_m: float
    sigma_bearing_deg: float
    sigma_range_m: float
    similarity: float          # cosine similarity of the best neighbour
    n: int
    dz_m: float = float("nan")         # next gate height above the camera (if stored)
    sigma_dz_m: float = float("nan")


def _circ_median_deg(x: np.ndarray, w: np.ndarray) -> float:
    # bearings here stay well inside +-180, so a weighted median is adequate
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


class CourseMemory:
    def __init__(self, k: int = 10, min_sigma_deg: float = 1.5, sim_scale: float = 0.15):
        self.k = k
        self.min_sigma_deg = min_sigma_deg
        self.sim_scale = sim_scale
        self.emb: dict[int, np.ndarray] = {}
        self.lab: dict[int, np.ndarray] = {}

    def fit(self, emb: np.ndarray, active_gate: np.ndarray, bearing: np.ndarray, rng: np.ndarray,
            dz: np.ndarray | None = None):
        dz = np.full(len(bearing), np.nan) if dz is None else dz
        for g in np.unique(active_gate):
            m = active_gate == g
            self.emb[int(g)] = torch.from_numpy(np.ascontiguousarray(emb[m], dtype=np.float32))
            self.lab[int(g)] = np.stack([bearing[m], rng[m], dz[m]], 1)
        return self

    def __len__(self) -> int:
        return sum(len(v) for v in self.emb.values())

    def query(self, e: np.ndarray, active_gate: int) -> Recall | None:
        g = int(active_gate)
        if g not in self.emb:
            return None
        sims = (self.emb[g] @ torch.from_numpy(e)).numpy()
        k = min(self.k, len(sims))
        idx = np.argpartition(-sims, k - 1)[:k]
        s = sims[idx]
        lab = self.lab[g][idx]
        w = np.exp((s - s.max()) / 0.02)                      # soft weights by similarity
        b = _circ_median_deg(lab[:, 0], w)
        r = float(np.median(lab[:, 1]))
        mad_b = 1.4826 * float(np.median(np.abs(lab[:, 0] - b)))
        mad_r = 1.4826 * float(np.median(np.abs(lab[:, 1] - r)))
        # inflate when even the best match is dissimilar (unfamiliar view)
        infl = 1.0 + max(0.0, (0.9 - float(s.max()))) / self.sim_scale
        dzs = lab[:, 2]
        dz = float(np.median(dzs)) if np.isfinite(dzs).all() else float("nan")
        sdz = (max(0.2, 1.4826 * float(np.median(np.abs(dzs - dz)))) * infl) if np.isfinite(dz) else float("nan")
        return Recall(bearing_deg=b, range_m=r,
                      sigma_bearing_deg=max(self.min_sigma_deg, mad_b) * infl,
                      sigma_range_m=max(0.5, mad_r) * infl,
                      similarity=float(s.max()), n=k, dz_m=dz, sigma_dz_m=sdz)
