"""Phase 8C: Labelled multi-script OCR test set (Latin, Hindi Devanagari, Marathi Devanagari) & evaluation."""

from __future__ import annotations

import argparse
import json
import unicodedata
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features
from rapidfuzz.distance import Levenshtein

from ai.ocr.text_matcher import detect_script, extract_logo_text_with_script

MULTILINGUAL_SAMPLES: list[dict[str, str]] = [
    # English / Latin
    {"id": "en_01", "lang": "en", "script": "latin", "text": "APEXVOLT"},
    {"id": "en_02", "lang": "en", "script": "latin", "text": "NOVALENS"},
    {"id": "en_03", "lang": "en", "script": "latin", "text": "QUANTUM"},
    {"id": "en_04", "lang": "en", "script": "latin", "text": "ZENITH"},
    # Hindi / Devanagari
    {"id": "hi_01", "lang": "hi", "script": "devanagari", "text": "भारत"},
    {"id": "hi_02", "lang": "hi", "script": "devanagari", "text": "कमल"},
    {"id": "hi_03", "lang": "hi", "script": "devanagari", "text": "तेजस"},
    {"id": "hi_04", "lang": "hi", "script": "devanagari", "text": "नमन"},
    # Marathi / Devanagari
    {"id": "mr_01", "lang": "mr", "script": "devanagari", "text": "मराठी"},
    {"id": "mr_02", "lang": "mr", "script": "devanagari", "text": "सहकारी"},
    {"id": "mr_03", "lang": "mr", "script": "devanagari", "text": "पावन"},
    {"id": "mr_04", "lang": "mr", "script": "devanagari", "text": "सागर"},
]


def _pick_font(script: str, size: int = 44) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\Nirmala.ttc",
            r"C:\Windows\Fonts\mangal.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
        ]
        if script == "devanagari"
        else [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _render_text_logo_crop(text: str, script: str) -> np.ndarray:
    """Render a crisp high-contrast synthetic trademark wordmark PNG crop."""
    img = Image.new("RGB", (320, 128), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    # Subtle brand accent bar above wordmark
    draw.rectangle([20, 14, 300, 22], fill=(18, 26, 51))
    font = _pick_font(script, size=46)
    draw.text((28, 38), text, fill=(15, 23, 42), font=font)
    return np.asarray(img, dtype=np.uint8)


def _apply_ocr_transform(rgb: np.ndarray, transform_name: str) -> np.ndarray:
    if transform_name == "clean":
        return rgb
    if transform_name == "blur_3x3":
        return cv2.GaussianBlur(rgb, (3, 3), 0)
    if transform_name == "blur_7x7":
        return cv2.GaussianBlur(rgb, (7, 7), 0)
    if transform_name == "rotate_10deg":
        h, w = rgb.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 10.0, 1.0)
        return cv2.warpAffine(rgb, mat, (w, h), borderValue=(248, 250, 252))
    if transform_name == "rotate_25deg":
        h, w = rgb.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 25.0, 1.0)
        return cv2.warpAffine(rgb, mat, (w, h), borderValue=(248, 250, 252))
    return rgb


def char_accuracy(ground_truth: str, predicted: str) -> float:
    """Compute normalized character accuracy = max(0, 1 - CER)."""
    gt = unicodedata.normalize("NFC", " ".join(ground_truth.split())).lower()
    pr = unicodedata.normalize("NFC", " ".join(predicted.split())).lower()
    if not gt:
        return 1.0 if not pr else 0.0
    dist = Levenshtein.distance(gt, pr)
    return round(max(0.0, 1.0 - (dist / len(gt))), 4)


def word_accuracy(ground_truth: str, predicted: str) -> float:
    """Compute exact normalized word-level accuracy."""
    gt = unicodedata.normalize("NFC", " ".join(ground_truth.split())).lower()
    pr = unicodedata.normalize("NFC", " ".join(predicted.split())).lower()
    return 1.0 if gt == pr else 0.0


def build_multilingual_testset(
    out_dir: Path = Path("data/ocr_testset"),
) -> list[dict]:
    """Generate and persist labelled English, Hindi, and Marathi synthetic wordmark crops."""
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in MULTILINGUAL_SAMPLES:
        rgb = _render_text_logo_crop(item["text"], item["script"])
        img_path = img_dir / f"{item['id']}.png"
        Image.fromarray(rgb).save(img_path, format="PNG")
        manifest.append(
            {
                **item,
                "image_path": str(img_path),
                "source": "Synthetic Pillow wordmark fixture generated in-repo (Phase 8C)",
                "license": "Project-authored synthetic test fixture (Nirmala.ttc / Arial system font raster)",
                "raqm_shaping_available": bool(features.check("raqm")),
            }
        )
    manifest_path = out_dir / "labels.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def evaluate_multilingual_ocr(
    use_easyocr: bool = True,
    out_json: Path = Path("docs/OCR_MULTILINGUAL_RESULTS.json"),
) -> dict:
    """Evaluate character-level and word-level OCR accuracy per script and per transformation."""
    manifest = build_multilingual_testset()
    transforms = ("clean", "blur_3x3", "blur_7x7", "rotate_10deg", "rotate_25deg")

    detailed_rows: list[dict] = []
    agg_script: dict[str, dict[str, list[float]]] = {}
    agg_transform: dict[str, dict[str, list[float]]] = {}

    for entry in manifest:
        rgb = np.asarray(Image.open(entry["image_path"]).convert("RGB"), dtype=np.uint8)
        gt = entry["text"]
        lang = entry["lang"]

        for tf in transforms:
            t_img = _apply_ocr_transform(rgb, tf)
            pred, pred_script = extract_logo_text_with_script(
                t_img, use_easyocr=use_easyocr, ocr_lang=lang
            )
            c_acc = char_accuracy(gt, pred)
            w_acc = word_accuracy(gt, pred)

            detailed_rows.append(
                {
                    "id": entry["id"],
                    "lang": lang,
                    "expected_script": entry["script"],
                    "predicted_script": pred_script if pred else detect_script(pred),
                    "transform": tf,
                    "ground_truth": gt,
                    "predicted": pred,
                    "char_accuracy": c_acc,
                    "word_accuracy": w_acc,
                }
            )

            s_key = f"{lang}_{entry['script']}"
            agg_script.setdefault(s_key, {"char": [], "word": []})
            agg_script[s_key]["char"].append(c_acc)
            agg_script[s_key]["word"].append(w_acc)

            t_key = f"{lang}:{tf}"
            agg_transform.setdefault(t_key, {"char": [], "word": []})
            agg_transform[t_key]["char"].append(c_acc)
            agg_transform[t_key]["word"].append(w_acc)

    by_script = {
        k: {
            "samples": len(v["char"]),
            "char_accuracy": round(float(np.mean(v["char"])), 4),
            "word_accuracy": round(float(np.mean(v["word"])), 4),
        }
        for k, v in agg_script.items()
    }
    by_script_and_transform = {
        k: {
            "samples": len(v["char"]),
            "char_accuracy": round(float(np.mean(v["char"])), 4),
            "word_accuracy": round(float(np.mean(v["word"])), 4),
        }
        for k, v in agg_transform.items()
    }

    report = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "use_easyocr": use_easyocr,
        "raqm_shaping_available": bool(features.check("raqm")),
        "testset_source": "Synthetic labelled fixtures (data/ocr_testset/labels.json)",
        "by_language_script": by_script,
        "by_language_and_transform": by_script_and_transform,
        "samples": detailed_rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    Path("data/artifacts/ocr_multilingual_results.json").parent.mkdir(parents=True, exist_ok=True)
    Path("data/artifacts/ocr_multilingual_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Phase 8C Multi-Script OCR.")
    parser.add_argument("--no-easyocr", action="store_true")
    args = parser.parse_args()
    res = evaluate_multilingual_ocr(use_easyocr=not args.no_easyocr)
    print(
        json.dumps(
            {
                "raqm_shaping_available": res["raqm_shaping_available"],
                "by_language_script": res["by_language_script"],
                "by_language_and_transform": res["by_language_and_transform"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
