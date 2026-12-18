"""Backend service orchestrating Stage A detection, Stage B retrieval, OCR, and scoring."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from flask import current_app
from PIL import Image

from ai.detection.detector import detect_logos, is_detector_trained
from ai.embeddings.encoder import bytes_to_vector, encode_logo_image, vector_to_bytes
from ai.embeddings.index import TrademarkVectorIndex, identify_brand
from ai.ocr.text_matcher import (
    compute_text_similarity,
    extract_logo_text_with_script,
)
from ai.scoring.scorer import nice_classes_for_category, score_candidate_matches
from app.extensions import db
from app.models import (
    DetectionHistory,
    DetectionResult,
    SimilarityResult,
    Trademark,
    UploadedImage,
)
from app.services.upload_guard import save_crop_image

_INDEX_LOCK = threading.Lock()
_CACHED_INDEX: TrademarkVectorIndex | None = None
_CACHED_TRADEMARK_META: dict[int, dict[str, Any]] = {}
_CACHED_INDEX_SIGNATURE: tuple[int, str] | None = None


def invalidate_trademark_index_cache() -> None:
    """Clear the cached trademark embedding index after catalog mutations."""
    global _CACHED_INDEX, _CACHED_TRADEMARK_META, _CACHED_INDEX_SIGNATURE
    with _INDEX_LOCK:
        _CACHED_INDEX = None
        _CACHED_TRADEMARK_META = {}
        _CACHED_INDEX_SIGNATURE = None


def resolve_trademark_image_path(trademark: Trademark, app_root: Path) -> Path | None:
    """Locate a trademark image cleanly under static or data directories."""
    raw = Path(trademark.image_path)
    if raw.is_absolute() and raw.is_file():
        return raw
    for base in (app_root / "app" / "static", app_root, app_root / "instance"):
        candidate = (base / raw).resolve()
        if candidate.is_file():
            return candidate
    return None


def _load_rgb_array(image_path: Path) -> np.ndarray | None:
    try:
        with Image.open(image_path) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except OSError:
        return None


def get_or_build_trademark_index() -> tuple[TrademarkVectorIndex | None, dict[int, dict[str, Any]]]:
    """Lazily build and cache the Stage B trademark embedding index."""
    global _CACHED_INDEX, _CACHED_TRADEMARK_META, _CACHED_INDEX_SIGNATURE

    clip_model = current_app.config.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    use_pretrained = bool(current_app.config.get("USE_PRETRAINED_ENCODER", True))
    encoder_mode = current_app.config.get("EMBEDDING_ENCODER_MODE", "baseline")
    siamese_cfg = current_app.config.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
    app_root = Path(current_app.root_path).parent
    siamese_weights = (
        Path(siamese_cfg) if Path(siamese_cfg).is_absolute() else app_root / siamese_cfg
    )

    trademarks = Trademark.query.order_by(Trademark.id.asc()).all()
    if not trademarks:
        return None, {}

    active_tag = f"{encoder_mode}:{siamese_weights.name if encoder_mode == 'fine_tuned' else clip_model}:{use_pretrained}"
    marker_file = Path(current_app.instance_path) / "active_encoder.txt"
    stored_tag = marker_file.read_text(encoding="utf-8").strip() if marker_file.is_file() else ""
    force_rebuild = stored_tag != active_tag

    sig = (
        len(trademarks),
        f"{trademarks[-1].id}:{active_tag}",
    )

    with _INDEX_LOCK:
        if _CACHED_INDEX is not None and _CACHED_INDEX_SIGNATURE == sig and not force_rebuild:
            return _CACHED_INDEX, _CACHED_TRADEMARK_META

        ids: list[int] = []
        vectors: list[np.ndarray] = []
        meta: dict[int, dict[str, Any]] = {}
        dirty = False

        for tm in trademarks:
            img_path = resolve_trademark_image_path(tm, app_root)
            rgb = _load_rgb_array(img_path) if img_path else None

            if tm.embedding_vector and not force_rebuild:
                vec = bytes_to_vector(tm.embedding_vector)
            elif rgb is not None:
                vec, _ = encode_logo_image(
                    rgb,
                    model_name=clip_model,
                    use_pretrained=use_pretrained,
                    encoder_mode=encoder_mode,
                    siamese_weights_path=siamese_weights,
                )
                tm.embedding_vector = vector_to_bytes(vec)
                dirty = True
            else:
                continue

            ids.append(tm.id)
            vectors.append(vec)
            meta[tm.id] = {
                "brand_name": tm.brand_name,
                "nice_classes": tm.nice_class_list(),
                "rgb_image": rgb,
                "category": tm.category,
                "registration_number": tm.registration_number,
                "is_sample": tm.is_sample,
            }

        if dirty:
            db.session.commit()
        if dirty or force_rebuild:
            marker_file.parent.mkdir(parents=True, exist_ok=True)
            marker_file.write_text(active_tag, encoding="utf-8")

        if not ids:
            return None, {}

        matrix = np.vstack(vectors).astype(np.float32)
        index = TrademarkVectorIndex(ids, matrix)
        _CACHED_INDEX = index
        _CACHED_TRADEMARK_META = meta
        _CACHED_INDEX_SIGNATURE = sig
        return index, meta


def get_runtime_mode_info() -> dict[str, Any]:
    """Report honest AI runtime status (DEMO MODE banner when YOLOv8 weights are absent)."""
    weights_path = current_app.config.get("YOLO_WEIGHTS_PATH", "data/weights/yolov8_logo.pt")
    app_root = Path(current_app.root_path).parent
    resolved_weights = (
        Path(weights_path) if Path(weights_path).is_absolute() else app_root / weights_path
    )
    detector_ready = is_detector_trained(resolved_weights)
    use_pretrained_encoder = bool(current_app.config.get("USE_PRETRAINED_ENCODER", True))
    encoder_mode = current_app.config.get("EMBEDDING_ENCODER_MODE", "baseline")
    siamese_cfg = current_app.config.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
    siamese_path = Path(siamese_cfg) if Path(siamese_cfg).is_absolute() else app_root / siamese_cfg
    if encoder_mode == "fine_tuned" and siamese_path.is_file():
        encoder_label = f"Siamese Triplet Fine-Tuned ({siamese_path.name})"
    elif use_pretrained_encoder:
        encoder_label = current_app.config.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    else:
        encoder_label = "Deterministic visual fallback (offline baseline)"
    return {
        "demo_mode": not detector_ready,
        "detector_ready": detector_ready,
        "detector_label": "YOLOv8 Logo Detector" if detector_ready else "DEMO MODE (contour fallback)",
        "encoder_mode": encoder_mode,
        "encoder_label": encoder_label,
        "weights_path": str(weights_path),
    }


def parse_nice_classes_input(raw_classes: str | None, category: str | None) -> list[int]:
    """Parse manual comma-separated Nice classes or derive defaults from selected category."""
    parsed: list[int] = []
    if raw_classes:
        for token in raw_classes.split(","):
            token = token.strip()
            if token.isdigit():
                num = int(token)
                if 1 <= num <= 45:
                    parsed.append(num)
    if parsed:
        return sorted(set(parsed))
    return nice_classes_for_category(category)


def run_analysis_pipeline(uploaded_image: UploadedImage, image_abs_path: Path) -> dict[str, Any]:
    """Execute Stage A + Stage B + OCR + Nice-class scoring and store results cleanly."""
    t0 = time.perf_counter()
    rgb_image = _load_rgb_array(image_abs_path)
    if rgb_image is None:
        raise ValueError("Unable to load sanitized uploaded image for analysis.")

    app_root = Path(current_app.root_path).parent
    weights_cfg = current_app.config.get("YOLO_WEIGHTS_PATH", "data/weights/yolov8_logo.pt")
    weights_path = Path(weights_cfg) if Path(weights_cfg).is_absolute() else app_root / weights_cfg

    detections = detect_logos(rgb_image, weights_path=weights_path, conf_threshold=0.25)

    clip_model = current_app.config.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    use_pretrained = bool(current_app.config.get("USE_PRETRAINED_ENCODER", True))
    encoder_mode = current_app.config.get("EMBEDDING_ENCODER_MODE", "baseline")
    siamese_cfg = current_app.config.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
    siamese_weights = (
        Path(siamese_cfg) if Path(siamese_cfg).is_absolute() else app_root / siamese_cfg
    )
    use_easyocr = bool(current_app.config.get("USE_EASYOCR", True))
    id_threshold = float(current_app.config.get("BRAND_ID_THRESHOLD", 0.45))

    w_visual = float(current_app.config.get("SIMILARITY_WEIGHT_VISUAL", 0.55))
    w_text = float(current_app.config.get("SIMILARITY_WEIGHT_TEXT", 0.30))
    w_class = float(current_app.config.get("SIMILARITY_WEIGHT_CLASS", 0.15))
    low_max = float(current_app.config.get("BAND_LOW_MAX", 0.40))
    moderate_max = float(current_app.config.get("BAND_MODERATE_MAX", 0.70))

    query_nice_classes = parse_nice_classes_input(
        uploaded_image.target_nice_classes, uploaded_image.target_category
    )
    index, tm_meta = get_or_build_trademark_index()

    highest_combined_score = 0.0
    top_brands_summary: list[str] = []

    ocr_lang = getattr(uploaded_image, "ocr_language", "auto") or "auto"
    for det in detections:
        crop_rel_path = save_crop_image(det.crop_rgb, current_app.instance_path)
        ocr_text, ocr_script = extract_logo_text_with_script(
            det.crop_rgb, use_easyocr=use_easyocr, ocr_lang=ocr_lang
        )
        query_vec, _encoder_mode = encode_logo_image(
            det.crop_rgb,
            model_name=clip_model,
            use_pretrained=use_pretrained,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights,
        )

        ranked_matches = []
        predicted_brand = "Unknown brand"
        id_conf = 0.0

        if index is not None and tm_meta:
            raw_visual_top = index.search_top_k(query_vec, k=min(10, len(tm_meta)))
            brand_candidates = [
                (tm_id, tm_meta[tm_id]["brand_name"], vis_score)
                for tm_id, vis_score in raw_visual_top
                if tm_id in tm_meta
            ]
            predicted_brand, id_conf = identify_brand(
                brand_candidates, confidence_threshold=id_threshold
            )
            ranked_matches = score_candidate_matches(
                visual_candidates=raw_visual_top,
                trademark_metadata=tm_meta,
                ocr_text=ocr_text,
                query_nice_classes=query_nice_classes,
                text_scorer=compute_text_similarity,
                w_visual=w_visual,
                w_text=w_text,
                w_class=w_class,
                low_max=low_max,
                moderate_max=moderate_max,
                query_crop_rgb=det.crop_rgb,
                top_k=5,
            )

        det_row = DetectionResult(
            uploaded_image_id=uploaded_image.id,
            logo_index=det.logo_index,
            bbox_x1=det.bbox[0],
            bbox_y1=det.bbox[1],
            bbox_x2=det.bbox[2],
            bbox_y2=det.bbox[3],
            detection_confidence=det.confidence,
            crop_path=crop_rel_path,
            predicted_brand=predicted_brand,
            identification_confidence=id_conf,
            ocr_text=ocr_text or None,
            ocr_script=ocr_script if ocr_text else None,
            is_demo_output=det.is_demo_output,
        )
        db.session.add(det_row)
        db.session.flush()

        for match in ranked_matches:
            sim_row = SimilarityResult(
                detection_result_id=det_row.id,
                trademark_id=match.trademark_id,
                rank=match.rank,
                visual_score=match.visual_score,
                text_score=match.text_score,
                class_score=match.class_score,
                combined_score=match.combined_score,
                band=match.band,
                is_duplicate_flag=match.is_duplicate_flag,
            )
            db.session.add(sim_row)
            if match.combined_score > highest_combined_score:
                highest_combined_score = match.combined_score

        if predicted_brand != "Unknown brand":
            top_brands_summary.append(predicted_brand)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    note = (
        f"Detected {len(detections)} region(s); top brands: {', '.join(top_brands_summary)}"
        if top_brands_summary
        else f"Detected {len(detections)} region(s); no confident match above threshold"
    )
    history_row = DetectionHistory(
        user_id=uploaded_image.user_id,
        uploaded_image_id=uploaded_image.id,
        logos_found=len(detections),
        top_similarity_score=round(highest_combined_score, 4),
        summary_note=note[:255],
    )
    db.session.add(history_row)
    db.session.commit()

    return {
        "logos_found": len(detections),
        "top_similarity_score": round(highest_combined_score, 4),
        "elapsed_ms": elapsed_ms,
        "demo_mode": any(d.is_demo_output for d in detections),
    }
