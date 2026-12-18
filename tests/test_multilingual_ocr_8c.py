"""Phase 8C tests: Devanagari/Latin script detection, script-aware matching, testset, and upload selector."""

from __future__ import annotations

import io
from pathlib import Path

from ai.ocr.text_matcher import (
    compute_text_similarity,
    detect_script,
    normalize_ocr_language,
)
from app.models import UploadedImage
from evaluation.eval_multilingual_ocr import (
    build_multilingual_testset,
    char_accuracy,
    word_accuracy,
)
from tests.conftest import extract_csrf, login_as, make_synthetic_logo_png_bytes


def test_script_detection_and_language_normalization():
    assert detect_script("APEXVOLT") == "latin"
    assert detect_script("भारत") == "devanagari"
    assert detect_script("मराठी Brand") == "mixed"
    assert detect_script("12345") == "unknown"

    assert normalize_ocr_language("HI") == "hi"
    assert normalize_ocr_language("mr") == "mr"
    assert normalize_ocr_language("unsupported_lang") == "auto"


def test_script_aware_matching_disables_metaphone_for_devanagari():
    # Exact Devanagari word must score 1.0 (not capped at 0.65 by Latin Metaphone)
    assert compute_text_similarity("मराठी", "मराठी") == 1.0
    fuzzy_hi = compute_text_similarity("कमल", "कमला")
    assert 0.5 < fuzzy_hi < 1.0

    # Latin keeps Metaphone phonetic boost
    assert compute_text_similarity("Fonik", "Phonik") > 0.65

    # Cross-script without transliteration stays safe (low score, no crash)
    assert compute_text_similarity("भारत", "ApexVolt") < 0.2


def test_multilingual_testset_builder_and_accuracy_metrics(tmp_path: Path):
    manifest = build_multilingual_testset(out_dir=tmp_path / "ocr_set")
    assert len(manifest) == 12
    assert (tmp_path / "ocr_set" / "labels.json").is_file()
    langs = {m["lang"] for m in manifest}
    assert langs == {"en", "hi", "mr"}

    assert char_accuracy("भारत", "भारत") == 1.0
    assert word_accuracy("भारत", "भारत") == 1.0
    assert char_accuracy("कमल", "कमर") == round(2 / 3, 4)
    assert word_accuracy("कमल", "कमर") == 0.0


def test_upload_persists_selected_ocr_language(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = extract_csrf(client.get("/upload").data)
    png = make_synthetic_logo_png_bytes(220, 160)

    r = client.post(
        "/upload",
        data={
            "csrf_token": csrf,
            "target_category": "Electronics",
            "ocr_language": "mr",
            "image": (io.BytesIO(png), "marathi_brand.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert r.status_code == 302
    with app.app_context():
        u = UploadedImage.query.first()
        assert u is not None
        assert u.ocr_language == "mr"
