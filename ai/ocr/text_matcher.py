"""OCR extraction (EasyOCR + Tesseract fallback) with rapidfuzz and Metaphone matching."""

from __future__ import annotations

import os
import re
import shutil
from functools import lru_cache

import jellyfish
import numpy as np
from rapidfuzz import fuzz


@lru_cache(maxsize=1)
def _load_easyocr_reader():
    import easyocr

    return easyocr.Reader(["en"], gpu=False, verbose=False)


def _find_tesseract() -> str | None:
    env_cmd = os.environ.get("TESSERACT_CMD")
    if env_cmd and os.path.exists(env_cmd):
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    for cand in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if os.path.exists(cand):
            return cand
    return None


def extract_logo_text(rgb_crop: np.ndarray, use_easyocr: bool = True) -> str:
    """Extract text from a logo crop via EasyOCR (primary) or Tesseract (fallback)."""
    if use_easyocr:
        try:
            reader = _load_easyocr_reader()
            tokens = reader.readtext(rgb_crop, detail=0)
            joined = " ".join(str(t).strip() for t in tokens if str(t).strip())
            if joined:
                return joined[:255]
        except Exception:
            pass

    tess = _find_tesseract()
    if tess:
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = tess
            txt = pytesseract.image_to_string(rgb_crop) or ""
            cleaned = " ".join(txt.split())
            return cleaned[:255]
        except Exception:
            pass

    return ""


def _phonetic_similarity(a: str, b: str) -> float:
    """Compute Metaphone phonetic similarity between normalized alphanumeric tokens."""
    tokens_a = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in a.split()]
    tokens_b = [re.sub(r"[^a-z0-9]", "", w.lower()) for w in b.split()]
    tokens_a = [t for t in tokens_a if t]
    tokens_b = [t for t in tokens_b if t]
    if not tokens_a or not tokens_b:
        return 0.0

    best = 0.0
    for ta in tokens_a:
        ma = jellyfish.metaphone(ta)
        for tb in tokens_b:
            mb = jellyfish.metaphone(tb)
            if not ma or not mb:
                continue
            score = fuzz.ratio(ma, mb) / 100.0
            if score > best:
                best = score
    return round(float(best), 4)


def compute_text_similarity(ocr_text: str | None, brand_name: str) -> float:
    """
    Combine fuzzy string matching (rapidfuzz) and Metaphone phonetic similarity.

    Returns score in [0.0, 1.0].
    """
    if not ocr_text or not ocr_text.strip() or not brand_name.strip():
        return 0.0

    clean_ocr = " ".join(ocr_text.lower().split())
    clean_brand = " ".join(brand_name.lower().split())

    fuzzy_score = max(
        fuzz.token_set_ratio(clean_ocr, clean_brand),
        fuzz.partial_ratio(clean_ocr, clean_brand),
    ) / 100.0
    phonetic = _phonetic_similarity(clean_ocr, clean_brand)
    combined = 0.65 * fuzzy_score + 0.35 * phonetic
    return round(min(1.0, max(0.0, combined)), 4)
