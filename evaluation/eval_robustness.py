"""Phase 7 Robustness evaluation: rotated, blurred, cropped, color-jittered, and duplicate logos."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from evaluation.eval_retrieval import compute_retrieval_metrics


def _rotate_image(rgb: np.ndarray, angle_deg: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(rgb, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def _blur_image(rgb: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(rgb, (ksize, ksize), 0)


def _crop_partial(rgb: np.ndarray, keep_ratio: float) -> np.ndarray:
    h, w = rgb.shape[:2]
    nh, nw = max(16, int(h * keep_ratio)), max(16, int(w * keep_ratio))
    y0 = (h - nh) // 2
    x0 = (w - nw) // 2
    return cv2.resize(rgb[y0 : y0 + nh, x0 : x0 + nw], (w, h), interpolation=cv2.INTER_AREA)


def _color_shift(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16)
    hsv[:, :, 0] = (hsv[:, :, 0] + 35) % 180
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] - 40, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def _reencode_jpeg_duplicate(rgb: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return rgb
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)


TRANSFORMS = {
    "duplicate_jpeg_q75": _reencode_jpeg_duplicate,
    "rotate_15deg": lambda im: _rotate_image(im, 15.0),
    "rotate_45deg": lambda im: _rotate_image(im, 45.0),
    "gaussian_blur_5x5": lambda im: _blur_image(im, 5),
    "gaussian_blur_11x11": lambda im: _blur_image(im, 11),
    "partial_crop_70pct": lambda im: _crop_partial(im, 0.70),
    "partial_crop_50pct": lambda im: _crop_partial(im, 0.50),
    "color_hue_shift": _color_shift,
}


def run_robustness_suite(
    gallery_items: list[tuple[int, str, np.ndarray]],
    use_pretrained: bool = False,
    out_path: Path | None = Path("data/artifacts/robustness_metrics.json"),
) -> dict:
    """Measure retrieval Recall@1, Recall@5, and mAP across each geometric/photometric perturbation."""
    results = {}
    for name, fn in TRANSFORMS.items():
        queries = [(brand, fn(img)) for _, brand, img in gallery_items]
        metrics = compute_retrieval_metrics(gallery_items, queries, use_pretrained=use_pretrained)
        results[name] = {
            "recall_at_1": metrics["recall_at_1"],
            "recall_at_5": metrics["recall_at_5"],
            "mAP": metrics["mAP"],
            "mean_query_ms": metrics["mean_query_ms"],
        }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
