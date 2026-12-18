"""Multi-script OCR extraction (Latin + Devanagari Hindi/Marathi) and script-aware matching."""

from __future__ import annotations

import os
import re
import shutil
import unicodedata
from functools import lru_cache

import jellyfish
import numpy as np
from rapidfuzz import fuzz

SUPPORTED_OCR_LANGUAGES: dict[str, str] = {
    "auto": "Auto (Latin + Devanagari Hindi/Marathi)",
    "en": "English (Latin)",
    "hi": "Hindi (Devanagari)",
    "mr": "Marathi (Devanagari)",
}

_EASYOCR_LANG_MAP: dict[str, tuple[str, ...]] = {
    "auto": ("hi", "en"),  # EasyOCR Devanagari model recognizes both Devanagari and ASCII English
    "en": ("en",),
    "hi": ("hi", "en"),
    "mr": ("mr", "en"),
}

_TESSERACT_LANG_MAP: dict[str, str] = {
    "auto": "hin+mar+eng",
    "en": "eng",
    "hi": "hin+eng",
    "mr": "mar+eng",
}


def normalize_ocr_language(lang: str | None) -> str:
    """Validate and normalize requested OCR language selector to supported keys."""
    if not lang:
        return "auto"
    cleaned = lang.strip().lower()
    return cleaned if cleaned in SUPPORTED_OCR_LANGUAGES else "auto"


def detect_script(text: str | None) -> str:
    """Classify dominant script of text: 'devanagari', 'latin', 'mixed', or 'unknown'."""
    if not text or not text.strip():
        return "unknown"
    has_deva = bool(re.search(r"[\u0900-\u097F]", text))
    has_latin = bool(re.search(r"[A-Za-z]", text))
    if has_deva and has_latin:
        return "mixed"
    if has_deva:
        return "devanagari"
    if has_latin:
        return "latin"
    return "unknown"


@lru_cache(maxsize=4)
def _load_easyocr_reader(langs: tuple[str, ...]):
    import easyocr

    return easyocr.Reader(list(langs), gpu=False, verbose=False)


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


def _run_easyocr_pass(rgb_crop: np.ndarray, langs: tuple[str, ...]) -> tuple[str, float]:
    reader = _load_easyocr_reader(langs)
    results = reader.readtext(rgb_crop, detail=1)
    tokens: list[str] = []
    confs: list[float] = []
    for item in results:
        if len(item) >= 3:
            txt = str(item[1]).strip()
            conf = float(item[2])
            if txt:
                tokens.append(txt)
                confs.append(conf)
    joined = " ".join(tokens).strip()
    mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
    return joined, mean_conf


def extract_logo_text_with_script(
    rgb_crop: np.ndarray,
    use_easyocr: bool = True,
    ocr_lang: str = "auto",
) -> tuple[str, str]:
    """
    Extract text from a logo crop and infer its Unicode script.

    Supports 'auto', 'en', 'hi', and 'mr'. In 'auto' mode, evaluates both Devanagari+English
    and Latin-focused EasyOCR passes cleanly when Devanagari isn't confidently detected.
    """
    lang_key = normalize_ocr_language(ocr_lang)

    if use_easyocr:
        try:
            primary_langs = _EASYOCR_LANG_MAP[lang_key]
            text_primary, conf_primary = _run_easyocr_pass(rgb_crop, primary_langs)

            # In auto mode, compare English-only pass if primary output contains zero Devanagari characters
            if lang_key == "auto" and detect_script(text_primary) != "devanagari":
                text_en, conf_en = _run_easyocr_pass(rgb_crop, ("en",))
                if conf_en >= conf_primary and text_en:
                    cleaned = unicodedata.normalize("NFC", text_en)[:255]
                    return cleaned, detect_script(cleaned)

            if text_primary:
                cleaned = unicodedata.normalize("NFC", text_primary)[:255]
                return cleaned, detect_script(cleaned)
        except Exception:
            pass

    tess = _find_tesseract()
    if tess:
        try:
            import pytesseract

            pytesseract.pytesseract.tesseract_cmd = tess
            tess_lang = _TESSERACT_LANG_MAP[lang_key]
            txt = pytesseract.image_to_string(rgb_crop, lang=tess_lang) or ""
            cleaned = unicodedata.normalize("NFC", " ".join(txt.split()))[:255]
            return cleaned, detect_script(cleaned)
        except Exception:
            pass

    return "", "unknown"


def extract_logo_text(
    rgb_crop: np.ndarray,
    use_easyocr: bool = True,
    ocr_lang: str = "auto",
) -> str:
    """Extract normalized text string from a cropped logo region."""
    text, _script = extract_logo_text_with_script(
        rgb_crop, use_easyocr=use_easyocr, ocr_lang=ocr_lang
    )
    return text


def _phonetic_similarity(a: str, b: str) -> float:
    """Compute Metaphone phonetic similarity for Latin alphanumeric tokens only."""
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
    Compute script-aware text similarity in [0.0, 1.0].

    - For Latin strings: blends rapidfuzz (0.65) + Metaphone phonetic matching (0.35).
    - For non-Latin scripts (e.g. Devanagari Hindi/Marathi): Metaphone is NOT applied because
      Metaphone is Latin-orthography-specific; normalized Unicode fuzzy matching receives 100% weight.
    """
    if not ocr_text or not ocr_text.strip() or not brand_name.strip():
        return 0.0

    clean_ocr = unicodedata.normalize("NFC", " ".join(ocr_text.lower().split()))
    clean_brand = unicodedata.normalize("NFC", " ".join(brand_name.lower().split()))

    script_ocr = detect_script(clean_ocr)
    script_brand = detect_script(clean_brand)

    fuzzy_score = max(
        fuzz.token_set_ratio(clean_ocr, clean_brand),
        fuzz.partial_ratio(clean_ocr, clean_brand),
    ) / 100.0

    if script_ocr == "latin" and script_brand == "latin":
        phonetic = _phonetic_similarity(clean_ocr, clean_brand)
        combined = 0.65 * fuzzy_score + 0.35 * phonetic
    else:
        # Non-Latin / mixed scripts: avoid Latin-only Metaphone penalty (no phonetic blending)
        combined = float(fuzz.token_set_ratio(clean_ocr, clean_brand)) / 100.0

    return round(min(1.0, max(0.0, combined)), 4)
