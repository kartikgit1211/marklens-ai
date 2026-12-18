"""Phase 8B: Live webcam detection blueprint with rate limits, drop-frame locks, and explicit save."""

from __future__ import annotations

import base64
import io

from flask import Blueprint, current_app, jsonify, render_template, request, url_for
from flask_login import current_user, login_required
from werkzeug.datastructures import FileStorage

from app.extensions import db, limiter
from app.models import UploadedImage
from app.services.audit_service import log_event
from app.services.pipeline_service import run_analysis_pipeline
from app.services.upload_guard import UploadValidationError, validate_and_save_upload
from app.services.webcam_service import (
    WebcamBusyError,
    WebcamFrameInvalidError,
    WebcamFrameTooLargeError,
    run_webcam_frame_inference,
    user_inference_slot,
)

webcam_bp = Blueprint("webcam", __name__, url_prefix="/webcam")


def _extract_frame_bytes() -> bytes:
    """Extract raw image bytes from multipart 'frame' or JSON base64 'frame_b64'."""
    file_obj = request.files.get("frame")
    if file_obj is not None:
        return file_obj.read()

    if request.is_json:
        body = request.get_json(silent=True) or {}
        b64 = body.get("frame_b64", "")
        if isinstance(b64, str) and b64:
            if "," in b64:
                b64 = b64.split(",", 1)[1]
            try:
                return base64.b64decode(b64, validate=True)
            except Exception as exc:
                raise WebcamFrameInvalidError("Malformed base64 frame payload.") from exc

    raise WebcamFrameInvalidError("Missing webcam frame payload.")


def _webcam_rate_limit() -> str:
    return str(current_app.config.get("WEBCAM_RATE_LIMIT", "240 per minute"))


@webcam_bp.route("/")
@login_required
def live_page():
    return render_template(
        "main/webcam.html",
        max_frame_kb=int(current_app.config.get("WEBCAM_MAX_FRAME_BYTES", 1024 * 1024)) // 1024,
        default_fps=3,
    )


@webcam_bp.route("/detect", methods=["POST"])
@login_required
@limiter.limit(_webcam_rate_limit)
def detect_frame():
    max_bytes = int(current_app.config.get("WEBCAM_MAX_FRAME_BYTES", 1024 * 1024))
    if request.content_length and request.content_length > max_bytes * 2:
        return jsonify({"status": "error", "error": "Frame payload exceeds maximum frame limit."}), 413

    try:
        raw_bytes = _extract_frame_bytes()
        with user_inference_slot(current_user.id):
            result = run_webcam_frame_inference(raw_bytes)
        return jsonify(result), 200
    except WebcamBusyError as exc:
        return jsonify({"status": "dropped", "reason": str(exc)}), 429
    except WebcamFrameTooLargeError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 413
    except WebcamFrameInvalidError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400


@webcam_bp.route("/save", methods=["POST"])
@login_required
@limiter.limit("30 per hour")
def save_snapshot():
    """Persist a single user-approved webcam frame cleanly into UploadedImage & run full pipeline."""
    try:
        raw_bytes = _extract_frame_bytes()
    except WebcamFrameInvalidError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400

    max_frame_bytes = int(current_app.config.get("WEBCAM_MAX_FRAME_BYTES", 1024 * 1024))
    if len(raw_bytes) > max_frame_bytes:
        return jsonify({"status": "error", "error": "Snapshot exceeds maximum allowed size."}), 413

    ext = "png" if raw_bytes.startswith(b"\x89PNG") else "jpg"
    storage = FileStorage(
        stream=io.BytesIO(raw_bytes),
        filename=f"webcam_capture.{ext}",
        content_type="image/png" if ext == "png" else "image/jpeg",
    )
    try:
        saved = validate_and_save_upload(
            storage, current_app.instance_path, max_bytes=max_frame_bytes
        )
    except UploadValidationError as exc:
        return jsonify({"status": "error", "error": str(exc)}), 400

    upload_row = UploadedImage(
        user_id=current_user.id,
        original_filename=saved.original_filename,
        storage_path=saved.relative_path,
        sha256=saved.sha256,
        width=saved.width,
        height=saved.height,
        target_category=(request.form.get("target_category") or "").strip() or None,
    )
    db.session.add(upload_row)
    db.session.flush()

    summary = run_analysis_pipeline(upload_row, saved.absolute_path)
    log_event(
        "WEBCAM_ANALYSIS_SAVED",
        "uploaded_image",
        resource_id=upload_row.id,
        details=summary,
    )
    db.session.commit()
    return jsonify(
        {
            "status": "saved",
            "upload_id": upload_row.id,
            "redirect_url": url_for("main.results_detail", upload_id=upload_row.id),
        }
    ), 201
