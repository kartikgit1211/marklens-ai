"""Phase 8A Stretch: Lightweight PyTorch Siamese CNN encoder trained with Triplet Margin Loss."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SIAMESE_INPUT_SIZE = 128
SIAMESE_EMBEDDING_DIM = 512


class SiameseLogoEncoder(nn.Module):
    """
    Lightweight residual-friendly ConvNet mapping 128x128 RGB logos to 512-D L2 embeddings.

    Designed for fast CPU training and inference (approx. 420k parameters) without external weight downloads.
    """

    def __init__(self, embedding_dim: int = SIAMESE_EMBEDDING_DIM) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64x64
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(512, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        avg_f = self.avg_pool(feat).flatten(1)
        max_f = self.max_pool(feat).flatten(1)
        pooled = torch.cat([avg_f, max_f], dim=1)  # 512-D concatenation
        emb = self.head(pooled)
        return F.normalize(emb, p=2, dim=1)


def preprocess_rgb_for_siamese(rgb_image: np.ndarray) -> torch.Tensor:
    """Resize RGB numpy image to normalized (1, 3, 128, 128) float32 tensor."""
    resized = cv2.resize(
        rgb_image, (SIAMESE_INPUT_SIZE, SIAMESE_INPUT_SIZE), interpolation=cv2.INTER_AREA
    )
    arr = resized.astype(np.float32) / 255.0
    # Channel-wise centering for stable gradient scaling
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


@lru_cache(maxsize=2)
def load_siamese_encoder(weights_path_str: str) -> SiameseLogoEncoder | None:
    """Load trained SiameseLogoEncoder checkpoint cleanly on CPU, or None if missing."""
    path = Path(weights_path_str)
    if not path.is_file():
        return None
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    model = SiameseLogoEncoder(embedding_dim=SIAMESE_EMBEDDING_DIM)
    model.load_state_dict(state)
    model.eval()
    return model


def is_siamese_trained(weights_path: str | Path) -> bool:
    """Return True when a trained Siamese checkpoint exists on disk."""
    return Path(weights_path).is_file()


def encode_with_siamese(rgb_image: np.ndarray, weights_path: str | Path) -> np.ndarray | None:
    """Compute 512-D L2-normalized embedding from trained Siamese encoder, or None if missing."""
    model = load_siamese_encoder(str(Path(weights_path).resolve()))
    if model is None:
        return None
    tensor = preprocess_rgb_for_siamese(rgb_image)
    with torch.no_grad():
        vec = model(tensor)[0].cpu().numpy().astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec
