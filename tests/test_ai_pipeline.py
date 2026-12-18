"""Unit tests for Stage A detection, Stage B embeddings/index, OCR matching, and scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai.detection.detector import detect_logos, is_detector_trained
from ai.embeddings.encoder import EMBEDDING_DIM, encode_logo_image
from ai.embeddings.index import TrademarkVectorIndex, identify_brand
from ai.ocr.text_matcher import compute_text_similarity
from ai.scoring.scorer import (
    classify_similarity_band,
    compute_nice_class_overlap,
    score_candidate_matches,
)


def test_ai_package_has_zero_flask_imports():
    ai_root = Path("ai")
    for py_file in ai_root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "import flask" not in src.lower()
        assert "from flask" not in src.lower()


def test_demo_detector_fallback_finds_region_without_weights(tmp_path: Path):
    missing_weights = tmp_path / "nonexistent.pt"
    assert is_detector_trained(missing_weights) is False

    img = np.full((240, 240, 3), 245, dtype=np.uint8)
    img[50:190, 50:190] = (34, 211, 238)

    detections = detect_logos(img, weights_path=missing_weights)
    assert len(detections) >= 1
    det = detections[0]
    assert det.is_demo_output is True
    assert det.bbox[2] > det.bbox[0] and det.bbox[3] > det.bbox[1]
    assert det.crop_rgb.size > 0


def test_encoder_and_vector_index_retrieval():
    rng = np.random.default_rng(7)
    img_a = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)
    img_b = rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)

    va, mode = encode_logo_image(img_a, use_pretrained=False)
    vb, _ = encode_logo_image(img_b, use_pretrained=False)
    assert va.shape == (EMBEDDING_DIM,)
    assert mode == "descriptor:hsv_sobel_512d"
    assert abs(float(np.linalg.norm(va)) - 1.0) < 1e-4

    idx = TrademarkVectorIndex([10, 20], np.stack([va, vb], axis=0))
    hits = idx.search_top_k(va, k=2)
    assert hits[0][0] == 10
    assert hits[0][1] > 0.99

    brand, conf = identify_brand([(10, "ApexVolt", 0.30)], confidence_threshold=0.45)
    assert brand == "Unknown brand"
    assert conf == 0.30


def test_text_class_and_band_scoring():
    assert compute_text_similarity("APEX VOLT", "ApexVolt") > 0.80
    assert compute_text_similarity("Fonik", "Phonik") > 0.65  # Metaphone phonetic boost
    assert compute_nice_class_overlap([9, 42], [9, 11]) == round(1 / 3, 4)

    assert classify_similarity_band(0.39) == "Low"
    assert classify_similarity_band(0.40) == "Moderate"
    assert classify_similarity_band(0.70) == "Moderate"
    assert classify_similarity_band(0.71) == "High"

    matches = score_candidate_matches(
        visual_candidates=[(1, 0.85), (2, 0.25)],
        trademark_metadata={
            1: {"brand_name": "ApexVolt", "nice_classes": [9, 11], "rgb_image": None},
            2: {"brand_name": "NovaStride", "nice_classes": [25], "rgb_image": None},
        },
        ocr_text="ApexVolt",
        query_nice_classes=[9, 11],
        text_scorer=compute_text_similarity,
        top_k=5,
    )
    assert len(matches) == 2
    assert matches[0].trademark_id == 1
    assert matches[0].band == "High"
    assert matches[1].band == "Low"
