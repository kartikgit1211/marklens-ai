"""Stage B visual embedding encoder (pretrained CLIP ViT-B/32 + deterministic descriptor fallback)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ai.embeddings.siamese import encode_with_siamese

EMBEDDING_DIM = 512


@lru_cache(maxsize=1)
def _load_clip_encoder(model_name: str):
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name)
    model.eval()
    return processor, model, torch


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def _deterministic_visual_descriptor(rgb_image: np.ndarray) -> np.ndarray:
    """
    Zero-network 512-D L2-normalized visual descriptor (spatial HSV + edge orientation + moments).

    Used in offline tests or when pretrained CLIP weights are unavailable/disabled.
    """
    resized = cv2.resize(rgb_image, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

    parts: list[np.ndarray] = []
    # 2x2 spatial grid HSV histograms (4 * 64 = 256 dims)
    for gy in (0, 64):
        for gx in (0, 64):
            patch = hsv[gy : gy + 64, gx : gx + 64]
            hist = cv2.calcHist([patch], [0, 1], None, [8, 8], [0, 180, 0, 256]).flatten()
            parts.append(hist.astype(np.float32))

    # Global Sobel gradient magnitude/orientation histogram (128 dims)
    gx_grad = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy_grad = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx_grad, gy_grad, angleInDegrees=True)
    edge_hist = np.zeros(128, dtype=np.float32)
    bins = np.clip((ang / 360.0 * 64).astype(int), 0, 63)
    for b_idx in range(64):
        mask = bins == b_idx
        edge_hist[b_idx] = float(np.sum(mag[mask]))
        edge_hist[64 + b_idx] = float(np.mean(mask))
    parts.append(edge_hist)

    # Downsampled luminance grid (128 dims = 8x16)
    lum = cv2.resize(gray, (16, 8), interpolation=cv2.INTER_AREA).flatten().astype(np.float32) / 255.0
    parts.append(lum)

    vec = np.concatenate(parts, axis=0)
    assert vec.shape == (EMBEDDING_DIM,)
    return _l2_normalize(vec)


def encode_logo_image(
    rgb_image: np.ndarray,
    model_name: str = "openai/clip-vit-base-patch32",
    use_pretrained: bool = True,
    encoder_mode: str = "baseline",
    siamese_weights_path: str | Path = "data/weights/siamese_triplet.pt",
) -> tuple[np.ndarray, str]:
    """
    Encode an RGB logo crop into a 512-D L2-normalized float32 vector.

    Supports selectable encoder_mode:
      - 'baseline' (default): pretrained CLIP ViT-B/32 when enabled & available, else 512-D descriptor.
      - 'fine_tuned': Phase 8A Triplet-trained SiameseLogoEncoder checkpoint (falls back cleanly if absent).
    Returns (embedding_vector, encoder_tag).
    """
    if encoder_mode == "fine_tuned":
        s_vec = encode_with_siamese(rgb_image, siamese_weights_path)
        if s_vec is not None:
            return s_vec, f"siamese_triplet:{Path(siamese_weights_path).name}"

    if use_pretrained:
        try:
            processor, model, torch = _load_clip_encoder(model_name)
            pil = Image.fromarray(rgb_image.astype(np.uint8))
            inputs = processor(images=pil, return_tensors="pt")
            with torch.no_grad():
                feats = model.get_image_features(**inputs)
            vec = feats[0].cpu().numpy().astype(np.float32)
            return _l2_normalize(vec), f"clip:{model_name}"
        except Exception:
            pass

    return _deterministic_visual_descriptor(rgb_image), "descriptor:hsv_sobel_512d"


def vector_to_bytes(vec: np.ndarray) -> bytes:
    """Serialize float32 embedding vector for database storage."""
    return np.asarray(vec, dtype=np.float32).tobytes()


def bytes_to_vector(blob: bytes) -> np.ndarray:
    """Deserialize float32 embedding vector from database storage."""
    return np.frombuffer(blob, dtype=np.float32).copy()
