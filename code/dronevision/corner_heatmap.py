"""
Heatmap corner head with per-corner confidence (Part 5 improvement).

Part 4 identified two weaknesses of the direct-regression `CornerCNN`:

* it outputs 8 numbers and no notion of how sure it is, so a downstream filter
  cannot down-weight a bad refinement (P4.4, idea 2), and
* fully-connected coordinate regression discards spatial structure, which is
  known to generalise worse than spatial heatmaps for keypoints.

`CornerHeatmapNet` is a small U-Net style encoder/decoder that predicts one
64x64 heatmap per inner-gate corner (TL, TR, BR, BL) inside the same 128x128
crop the Part 4 CNN uses. Coordinates are read out with a differentiable
soft-argmax (DSNT, Nibali et al. 2018), so training still optimises corner
position directly, while the *spread* of each heatmap gives an uncertainty:

    sigma_k = sqrt( E_p[(u - mu_u)^2] + E_p[(v - mu_v)^2] )

converted to full-image pixels. The gate-level confidence is the worst corner
(`sigma_max`). At inference the refined corners are accepted only when
`sigma_max <= tau`; otherwise the classical corners are kept. `tau` is fixed on
the validation runs before the test split is touched.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("PyTorch is required for the Part 5 heatmap head.") from exc

from .corner_cnn import DEFAULT_PAD, crop_to_tensor, extract_crop

HEATMAP_SIZE = 64          # output resolution inside the 128x128 crop
TARGET_SIGMA_HM = 1.0      # Gaussian target std, heatmap pixels


def _block(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class CornerHeatmapNet(nn.Module):
    """128x128 crop -> 4 corner heatmaps at 64x64 (logits)."""

    def __init__(self) -> None:
        super().__init__()
        self.e1 = _block(3, 32)            # 128
        self.e2 = _block(32, 64)           # 64
        self.e3 = _block(64, 128)          # 32
        self.e4 = nn.Sequential(           # 16, dilated for wide context
            _block(128, 128, dilation=1), _block(128, 128, dilation=2),
        )
        self.d3 = _block(128 + 128, 128)   # 32
        self.d2 = _block(128 + 64, 64)     # 64
        self.out = nn.Conv2d(64, 4, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        e4 = self.e4(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([F.interpolate(e4, scale_factor=2, mode="bilinear",
                                              align_corners=False), e3], 1))
        d2 = self.d2(torch.cat([F.interpolate(d3, scale_factor=2, mode="bilinear",
                                              align_corners=False), e2], 1))
        return self.out(d2)                # (B, 4, 64, 64)


# --------------------------------------------------------------------------- #
# Soft-argmax read-out
# --------------------------------------------------------------------------- #
def _grid(n: int, device) -> torch.Tensor:
    # pixel-centre coordinates in normalised [0, 1] crop units
    return (torch.arange(n, device=device, dtype=torch.float32) + 0.5) / n


def soft_argmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    logits (B,4,H,W) -> (coords (B,4,2) in [0,1], spread (B,4) in [0,1] units,
    log-probabilities (B,4,H,W)).
    """
    b, k, h, w = logits.shape
    logp = F.log_softmax(logits.reshape(b, k, -1), dim=-1).reshape(b, k, h, w)
    p = logp.exp()
    gx, gy = _grid(w, logits.device), _grid(h, logits.device)
    px, py = p.sum(2), p.sum(3)                    # marginals (B,4,W), (B,4,H)
    mx = (px * gx).sum(-1)
    my = (py * gy).sum(-1)
    vx = (px * (gx - mx[..., None]) ** 2).sum(-1)
    vy = (py * (gy - my[..., None]) ** 2).sum(-1)
    coords = torch.stack([mx, my], -1)
    spread = torch.sqrt(vx + vy + 1e-12)
    return coords, spread, logp


def gaussian_targets(coords: torch.Tensor, size: int = HEATMAP_SIZE,
                     sigma_hm: float = TARGET_SIGMA_HM) -> torch.Tensor:
    """coords (B,4,2) normalised -> normalised Gaussian target maps (B,4,H,W)."""
    g = _grid(size, coords.device)
    s = sigma_hm / size
    gx = torch.exp(-((g[None, None, :] - coords[..., 0:1]) ** 2) / (2 * s * s))  # (B,4,W)
    gy = torch.exp(-((g[None, None, :] - coords[..., 1:2]) ** 2) / (2 * s * s))  # (B,4,H)
    t = gy[..., :, None] * gx[..., None, :]
    return t / t.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-12)


def heatmap_loss(logits: torch.Tensor, target_norm: torch.Tensor,
                 ce_weight: float = 0.1) -> torch.Tensor:
    """
    DSNT-style loss: smooth-L1 on soft-argmax coordinates (in heatmap pixels)
    plus a cross-entropy regulariser towards a small Gaussian, which keeps the
    heatmaps unimodal so their spread is a meaningful uncertainty.
    """
    coords, _, logp = soft_argmax(logits)
    tgt = target_norm.reshape(-1, 4, 2)
    coord_loss = F.smooth_l1_loss(coords * HEATMAP_SIZE, tgt * HEATMAP_SIZE)
    ce = -(gaussian_targets(tgt) * logp).sum(dim=(-1, -2)).mean()
    return coord_loss + ce_weight * ce


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #
@dataclass
class HeatmapPrediction:
    corners: np.ndarray        # (4,2) image px, TL TR BR BL
    sigma_px: np.ndarray       # (4,) per-corner spread, image px
    sigma_max: float           # worst corner, image px (gate confidence)
    heatmaps: np.ndarray       # (4,64,64) probabilities (for figures)


def load_corner_heatmap(weights_path: str, device=None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = CornerHeatmapNet().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"] if "model" in state else state)
    model.eval()
    tau = float(state.get("tau_px", np.inf)) if isinstance(state, dict) else np.inf
    return model, device, tau


def predict_heatmap_corners(model: CornerHeatmapNet, bgr: np.ndarray,
                            seed_corners: np.ndarray, device=None,
                            pad: float = DEFAULT_PAD) -> HeatmapPrediction:
    crop, meta = extract_crop(bgr, seed_corners, pad=pad)
    device = device or next(model.parameters()).device
    with torch.no_grad():
        logits = model(crop_to_tensor(crop, device=device))
        coords, spread, logp = soft_argmax(logits)
    c = coords[0].cpu().numpy()
    s = spread[0].cpu().numpy()
    # spread is in normalised crop units; scale x/y separately then combine
    scale = np.sqrt((meta.width ** 2 + meta.height ** 2) / 2.0)
    sigma_px = s * scale
    return HeatmapPrediction(
        corners=meta.to_image(c),
        sigma_px=sigma_px,
        sigma_max=float(sigma_px.max()),
        heatmaps=logp[0].exp().cpu().numpy(),
    )


def gated_corners(pred: HeatmapPrediction, classical: np.ndarray, tau_px: float) -> tuple[np.ndarray, bool]:
    """Accept the heatmap refinement only when its worst-corner spread <= tau."""
    if pred.sigma_max <= tau_px:
        return pred.corners, True
    return np.asarray(classical, dtype=np.float32).reshape(4, 2), False
