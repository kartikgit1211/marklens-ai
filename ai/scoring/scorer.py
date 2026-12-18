"""Nice classification overlap, composite similarity scoring, and band classification."""

from __future__ import annotations

from dataclasses import dataclass

import imagehash
import numpy as np
from PIL import Image

CATEGORY_TO_NICE: dict[str, list[int]] = {
    "Clothing": [25],
    "Electronics": [9, 11],
    "Food and beverages": [29, 30, 32],
    "Automobile": [12, 37],
    "Sports": [25, 28, 41],
    "Technology": [9, 42],
    "Healthcare": [5, 10, 44],
}


@dataclass(frozen=True)
class RankedMatch:
    """Ranked trademark similarity breakdown returned by Stage B scoring."""

    trademark_id: int
    rank: int
    visual_score: float
    text_score: float
    class_score: float
    combined_score: float
    band: str  # "Low" | "Moderate" | "High"
    is_duplicate_flag: bool


def nice_classes_for_category(category: str | None) -> list[int]:
    """Map category label to Nice classes (1-45)."""
    if not category:
        return []
    return list(CATEGORY_TO_NICE.get(category.strip(), []))


def compute_nice_class_overlap(
    query_classes: list[int] | None, trademark_classes: list[int] | None
) -> float:
    """Compute Jaccard overlap between query Nice classes and registered Nice classes."""
    if not query_classes or not trademark_classes:
        return 0.0
    set_a = {int(c) for c in query_classes}
    set_b = {int(c) for c in trademark_classes}
    union = set_a | set_b
    if not union:
        return 0.0
    return round(len(set_a & set_b) / len(union), 4)


def classify_similarity_band(
    score: float, low_max: float = 0.40, moderate_max: float = 0.70
) -> str:
    """Classify technical similarity score into Low (<40%), Moderate (40-70%), or High (>70%)."""
    if score < low_max:
        return "Low"
    if score <= moderate_max:
        return "Moderate"
    return "High"


def compute_phash_distance(img_a: np.ndarray, img_b: np.ndarray) -> int:
    """Compute perceptual hash Hamming distance between two RGB arrays."""
    ha = imagehash.phash(Image.fromarray(img_a.astype(np.uint8)))
    hb = imagehash.phash(Image.fromarray(img_b.astype(np.uint8)))
    return int(ha - hb)


def score_candidate_matches(
    visual_candidates: list[tuple[int, float]],
    trademark_metadata: dict[int, dict],
    ocr_text: str | None,
    query_nice_classes: list[int] | None,
    text_scorer,
    w_visual: float = 0.55,
    w_text: float = 0.30,
    w_class: float = 0.15,
    low_max: float = 0.40,
    moderate_max: float = 0.70,
    query_crop_rgb: np.ndarray | None = None,
    top_k: int = 5,
) -> list[RankedMatch]:
    """Combine visual, text, and Nice-class similarity into ranked matches."""
    # If neither OCR text nor query Nice classes were supplied, normalize weight across active signals
    use_text = bool(ocr_text and ocr_text.strip())
    use_class = bool(query_nice_classes)
    eff_wv = w_visual
    eff_wt = w_text if use_text else 0.0
    eff_wc = w_class if use_class else 0.0
    w_sum = eff_wv + eff_wt + eff_wc
    if w_sum <= 0:
        eff_wv, w_sum = 1.0, 1.0
    eff_wv /= w_sum
    eff_wt /= w_sum
    eff_wc /= w_sum

    scored_rows = []
    for tm_id, vis_score in visual_candidates:
        meta = trademark_metadata.get(tm_id)
        if not meta:
            continue
        t_score = float(text_scorer(ocr_text, meta["brand_name"])) if use_text else 0.0
        c_score = (
            compute_nice_class_overlap(query_nice_classes, meta.get("nice_classes", []))
            if use_class
            else 0.0
        )
        combined = round(eff_wv * vis_score + eff_wt * t_score + eff_wc * c_score, 4)

        is_dup = vis_score >= 0.96
        if not is_dup and query_crop_rgb is not None and meta.get("rgb_image") is not None:
            try:
                if compute_phash_distance(query_crop_rgb, meta["rgb_image"]) <= 4:
                    is_dup = True
            except Exception:
                pass

        scored_rows.append(
            {
                "trademark_id": tm_id,
                "visual_score": round(float(vis_score), 4),
                "text_score": round(t_score, 4),
                "class_score": round(c_score, 4),
                "combined_score": combined,
                "band": classify_similarity_band(combined, low_max=low_max, moderate_max=moderate_max),
                "is_duplicate_flag": is_dup,
            }
        )

    scored_rows.sort(key=lambda r: r["combined_score"], reverse=True)
    ranked: list[RankedMatch] = []
    for idx, row in enumerate(scored_rows[:top_k], start=1):
        ranked.append(RankedMatch(rank=idx, **row))
    return ranked
