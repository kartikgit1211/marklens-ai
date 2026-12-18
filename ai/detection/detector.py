"""Stage A: Single-class ('logo') YOLOv8 localization with honest DEMO MODE fallback."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class LogoDetection:
    """Single detected logo region cropped for Stage B embedding and OCR."""

    logo_index: int
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    crop_rgb: np.ndarray
    is_demo_output: bool


@lru_cache(maxsize=1)
def _load_yolo_cached(weights_path_str: str):
    from ultralytics import YOLO

    return YOLO(weights_path_str)


def is_detector_trained(weights_path: str | Path) -> bool:
    """Return True only when fine-tuned YOLOv8 logo weights exist on disk."""
    return Path(weights_path).is_file()


def _demo_salient_boxes(rgb_image: np.ndarray) -> list[tuple[float, float, float, float, float]]:
    """
    Deterministic heuristic region proposer used ONLY in DEMO MODE when trained weights are absent.

    Produces bounded contour proposals (capped at 3) and never claims real YOLO inference.
    """
    h, w = rgb_image.shape[:2]
    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_area = float(h * w)
    boxes: list[tuple[float, float, float, float, float]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_frac = (bw * bh) / max(img_area, 1.0)
        if 0.04 <= area_frac <= 0.92 and bw >= 24 and bh >= 24:
            boxes.append((float(x), float(y), float(x + bw), float(y + bh), 0.75))
        if len(boxes) >= 3:
            break

    if not boxes:
        # Fallback padded center region
        pad_x, pad_y = int(w * 0.08), int(h * 0.08)
        boxes.append(
            (
                float(pad_x),
                float(pad_y),
                float(max(pad_x + 16, w - pad_x)),
                float(max(pad_y + 16, h - pad_y)),
                0.70,
            )
        )
    return boxes


def detect_logos(
    rgb_image: np.ndarray,
    weights_path: str | Path = "data/weights/yolov8_logo.pt",
    conf_threshold: float = 0.25,
) -> list[LogoDetection]:
    """
    Localize logos in an RGB image.

    Uses fine-tuned 1-class YOLOv8 when weights exist; otherwise returns clearly flagged
    DEMO MODE proposals (is_demo_output=True).
    """
    h, w = rgb_image.shape[:2]
    w_path = Path(weights_path)

    if w_path.is_file():
        model = _load_yolo_cached(str(w_path.resolve()))
        preds = model.predict(source=rgb_image, conf=conf_threshold, verbose=False)
        detections: list[LogoDetection] = []
        idx = 0
        for res in preds:
            if res.boxes is None:
                continue
            for box in res.boxes:
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                conf = float(box.conf[0])
                ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                if ix2 <= ix1 or iy2 <= iy1:
                    continue
                crop = np.ascontiguousarray(rgb_image[iy1:iy2, ix1:ix2], dtype=np.uint8)
                detections.append(
                    LogoDetection(
                        logo_index=idx,
                        bbox=(round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)),
                        confidence=round(conf, 4),
                        crop_rgb=crop,
                        is_demo_output=False,
                    )
                )
                idx += 1
        return detections

    # Clearly labelled DEMO MODE fallback when trained logo weights do not exist
    demo_boxes = _demo_salient_boxes(rgb_image)
    out: list[LogoDetection] = []
    for idx, (x1, y1, x2, y2, conf) in enumerate(demo_boxes):
        ix1, iy1 = max(0, int(x1)), max(0, int(y1))
        ix2, iy2 = min(w, int(x2)), min(h, int(y2))
        crop = np.ascontiguousarray(rgb_image[iy1:iy2, ix1:ix2], dtype=np.uint8)
        out.append(
            LogoDetection(
                logo_index=idx,
                bbox=(x1, y1, x2, y2),
                confidence=conf,
                crop_rgb=crop,
                is_demo_output=True,
            )
        )
    return out
