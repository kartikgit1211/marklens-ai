"""Phase 8B: Ephemeral in-memory webcam frame validation, per-user drop lock, and inference."""

from __future__ import annotations

import io
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from flask import current_app
from PIL import Image, ImageOps, UnidentifiedImageError

from ai.detection.detector import detect_logos
from ai.embeddings.encoder import encode_logo_image
from ai.embeddings.index import identify_brand
from ai.scoring.scorer import classify_similarity_band
from app.services.pipeline_service import get_or_build_trademark_index

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

_INFLIGHT_LOCK = threading.Lock()
_ACTIVE_USER_IDS: set[int] = set()


class WebcamFrameTooLargeError(ValueError):
    """Raised when a webcam frame exceeds WEBCAM_MAX_FRAME_BYTES."""


class WebcamFrameInvalidError(ValueError):
    """Raised when webcam bytes fail magic-byte or Pillow image checks."""


class WebcamBusyError(RuntimeError):
    """Raised when a client sends a frame while a previous inference for that user is in flight."""


@contextmanager
def user_inference_slot(user_id: int):
    """Enforce single in-flight webcam inference per authenticated user (drop-frame policy)."""
    with _INFLIGHT_LOCK:
        if user_id in _ACTIVE_USER_IDS:
            raise WebcamBusyError("Previous webcam inference still in flight; frame dropped.")
        _ACTIVE_USER_IDS.add(user_id)
    try:
        yield
    finally:
        with _INFLIGHT_LOCK:
            _ACTIVE_USER_IDS.discard(user_id)


def force_acquire_user_slot_for_test(user_id: int) -> None:
    """Test helper to simulate an active concurrent inference for a user."""
    with _INFLIGHT_LOCK:
        _ACTIVE_USER_IDS.add(user_id)


def force_release_user_slot_for_test(user_id: int) -> None:
    """Test helper to release simulated active inference slot."""
    with _INFLIGHT_LOCK:
        _ACTIVE_USER_IDS.discard(user_id)


def decode_ephemeral_frame(
    raw_bytes: bytes,
    max_bytes: int = 1024 * 1024,
    max_dimension: int = 960,
) -> tuple[np.ndarray, int, int]:
    """Validate and decode a webcam frame purely in memory (never written to disk)."""
    if not raw_bytes:
        raise WebcamFrameInvalidError("Empty webcam frame payload.")
    if len(raw_bytes) > max_bytes:
        raise WebcamFrameTooLargeError(
            f"Webcam frame ({len(raw_bytes)} bytes) exceeds max limit of {max_bytes} bytes."
        )
    if not (raw_bytes.startswith(_JPEG_MAGIC) or raw_bytes.startswith(_PNG_MAGIC)):
        raise WebcamFrameInvalidError("Frame payload must be a valid JPEG or PNG image.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as v_img:
            if (v_img.format or "").upper() not in {"JPEG", "PNG"}:
                raise WebcamFrameInvalidError("Unsupported webcam frame image format.")
            v_img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            if rgb.width > max_dimension or rgb.height > max_dimension:
                rgb.thumbnail((max_dimension, max_dimension), Image.Resampling.BILINEAR)
            arr = np.asarray(rgb, dtype=np.uint8)
            return arr, int(arr.shape[1]), int(arr.shape[0])
    except WebcamFrameInvalidError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise WebcamFrameInvalidError("Unable to decode webcam image frame.") from exc


def run_webcam_frame_inference(raw_bytes: bytes) -> dict[str, Any]:
    """Execute Stage A + Stage B visual lookup in memory without saving files or DB records."""
    t0 = time.perf_counter()
    max_bytes = int(current_app.config.get("WEBCAM_MAX_FRAME_BYTES", 1024 * 1024))
    max_dim = int(current_app.config.get("WEBCAM_MAX_DIMENSION", 960))

    rgb, width, height = decode_ephemeral_frame(
        raw_bytes, max_bytes=max_bytes, max_dimension=max_dim
    )

    app_root = Path(current_app.root_path).parent
    weights_cfg = current_app.config.get("YOLO_WEIGHTS_PATH", "data/weights/yolov8_logo.pt")
    weights_path = Path(weights_cfg) if Path(weights_cfg).is_absolute() else app_root / weights_cfg

    detections = detect_logos(rgb, weights_path=weights_path, conf_threshold=0.25)

    clip_model = current_app.config.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    use_pretrained = bool(current_app.config.get("USE_PRETRAINED_ENCODER", True))
    encoder_mode = current_app.config.get("EMBEDDING_ENCODER_MODE", "baseline")
    siamese_cfg = current_app.config.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
    siamese_weights = (
        Path(siamese_cfg) if Path(siamese_cfg).is_absolute() else app_root / siamese_cfg
    )
    id_threshold = float(current_app.config.get("BRAND_ID_THRESHOLD", 0.45))
    low_max = float(current_app.config.get("BAND_LOW_MAX", 0.40))
    moderate_max = float(current_app.config.get("BAND_MODERATE_MAX", 0.70))

    index, tm_meta = get_or_build_trademark_index()

    items: list[dict[str, Any]] = []
    for det in detections:
        vec, _ = encode_logo_image(
            det.crop_rgb,
            model_name=clip_model,
            use_pretrained=use_pretrained,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights,
        )
        predicted_brand = "Unknown brand"
        top_score = 0.0
        band = "Low"

        if index is not None and tm_meta:
            hits = index.search_top_k(vec, k=min(3, len(tm_meta)))
            candidates = [
                (tid, tm_meta[tid]["brand_name"], vis)
                for tid, vis in hits
                if tid in tm_meta
            ]
            predicted_brand, top_score = identify_brand(
                candidates, confidence_threshold=id_threshold
            )
            band = classify_similarity_band(top_score, low_max=low_max, moderate_max=moderate_max)

        items.append(
            {
                "logo_index": det.logo_index,
                "bbox": [round(float(v), 1) for v in det.bbox],
                "detection_confidence": round(float(det.confidence), 4),
                "predicted_brand": predicted_brand,
                "similarity_score": round(float(top_score), 4),
                "band": band,
                "is_demo_output": det.is_demo_output,
            }
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "status": "ok",
        "frame_width": width,
        "frame_height": height,
        "inference_ms": elapsed_ms,
        "demo_mode": any(i["is_demo_output"] for i in items),
        "detections": items,
    }
