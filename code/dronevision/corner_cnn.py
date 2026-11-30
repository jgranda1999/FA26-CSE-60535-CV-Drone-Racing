"""
Learned corner CNN (Part 4).

A tiny convolutional regressor that refines the four inner-gate corners
inside a crop proposed by the classical detector. Trained with smooth-L1
against classical (pseudo-label) corners; at inference it maps 8 normalized
crop coordinates back to full-image pixels for PnP.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch is required for the Part 4 corner CNN. "
        "Install with: pip install torch --index-url https://download.pytorch.org/whl/cpu"
    ) from exc


CROP_SIZE = 128
DEFAULT_PAD = 0.25


class CornerCNN(nn.Module):
    """3–4 conv blocks -> FC -> 8 normalized corner coords in [0, 1]."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(4),  # 4x4
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 8),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


@dataclass
class CropMeta:
    """Maps normalized crop coords <-> full-image pixels."""

    x0: int
    y0: int
    x1: int
    y1: int
    size: int = CROP_SIZE

    @property
    def width(self) -> float:
        return float(self.x1 - self.x0)

    @property
    def height(self) -> float:
        return float(self.y1 - self.y0)

    def to_image(self, norm_xy: np.ndarray) -> np.ndarray:
        """(4,2) or (8,) normalized -> (4,2) image pixels."""
        pts = np.asarray(norm_xy, dtype=np.float32).reshape(4, 2)
        out = np.empty_like(pts)
        out[:, 0] = self.x0 + pts[:, 0] * self.width
        out[:, 1] = self.y0 + pts[:, 1] * self.height
        return out

    def to_norm(self, image_xy: np.ndarray) -> np.ndarray:
        pts = np.asarray(image_xy, dtype=np.float32).reshape(4, 2)
        out = np.empty_like(pts)
        out[:, 0] = (pts[:, 0] - self.x0) / max(self.width, 1.0)
        out[:, 1] = (pts[:, 1] - self.y0) / max(self.height, 1.0)
        return np.clip(out, 0.0, 1.0)


def corners_bbox(corners: np.ndarray, pad: float = DEFAULT_PAD,
                 img_w: int = 640, img_h: int = 360) -> tuple[int, int, int, int]:
    """Axis-aligned bbox around corners with relative padding, clipped to image."""
    pts = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    px, py = bw * pad, bh * pad
    x0 = int(max(0, np.floor(x0 - px)))
    y0 = int(max(0, np.floor(y0 - py)))
    x1 = int(min(img_w, np.ceil(x1 + px)))
    y1 = int(min(img_h, np.ceil(y1 + py)))
    if x1 <= x0:
        x1 = min(img_w, x0 + 1)
    if y1 <= y0:
        y1 = min(img_h, y0 + 1)
    return x0, y0, x1, y1


def extract_crop(
    bgr: np.ndarray,
    corners: np.ndarray,
    pad: float = DEFAULT_PAD,
    size: int = CROP_SIZE,
) -> tuple[np.ndarray, CropMeta]:
    h, w = bgr.shape[:2]
    x0, y0, x1, y1 = corners_bbox(corners, pad=pad, img_w=w, img_h=h)
    crop = bgr[y0:y1, x0:x1]
    crop_r = cv2.resize(crop, (size, size), interpolation=cv2.INTER_LINEAR)
    return crop_r, CropMeta(x0=x0, y0=y0, x1=x1, y1=y1, size=size)


def crop_to_tensor(crop_bgr: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """BGR uint8 HxWx3 -> float tensor 1x3xHxW in [0,1], RGB order."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
    if device is not None:
        t = t.to(device)
    return t


def load_corner_cnn(
    weights_path: str,
    device: str | torch.device | None = None,
) -> tuple[CornerCNN, torch.device]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)
    model = CornerCNN().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state:
        model.load_state_dict(state["model"])
    else:
        model.load_state_dict(state)
    model.eval()
    return model, device


def predict_corners(
    model: CornerCNN,
    bgr: np.ndarray,
    seed_corners: np.ndarray,
    device: torch.device | None = None,
    pad: float = DEFAULT_PAD,
) -> np.ndarray:
    """Refine seed corners with the CNN; returns (4,2) image-pixel corners."""
    crop, meta = extract_crop(bgr, seed_corners, pad=pad)
    if device is None:
        device = next(model.parameters()).device
    with torch.no_grad():
        pred = model(crop_to_tensor(crop, device=device)).cpu().numpy().reshape(4, 2)
    return meta.to_image(pred)


def ensure_weights(
    weights_path: str,
    drive_url: str | None = None,
) -> str:
    """Return a usable weights path, downloading via gdown if needed."""
    if os.path.isfile(weights_path):
        return weights_path
    os.makedirs(os.path.dirname(weights_path) or ".", exist_ok=True)
    if not drive_url:
        raise FileNotFoundError(
            f"Corner CNN weights not found at {weights_path} and no download URL set."
        )
    try:
        import gdown
    except ImportError as exc:
        raise ImportError("gdown is required to download weights: pip install gdown") from exc
    gdown.download(drive_url, weights_path, quiet=False, fuzzy=True)
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"Download finished but {weights_path} is missing.")
    return weights_path
