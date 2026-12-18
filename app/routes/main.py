"""Core user workflow routes: dashboard, upload, results, comparison, PDF, file serving."""

from __future__ import annotations

from functools import wraps
from pathlib import Path

from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)
from flask_login import current_user, login_required
from flask_wtf import FlaskForm
from wtforms import SelectField, StringField
from wtforms.validators import Length, Optional

from ai.ocr.text_matcher import SUPPORTED_OCR_LANGUAGES, normalize_ocr_language
from app.extensions import db, limiter
from app.models import DetectionHistory, DetectionResult, SimilarityResult, Trademark, UploadedImage
from app.services.audit_service import log_event
from app.services.pdf_service import generate_analysis_pdf
from app.services.pipeline_service import get_runtime_mode_info, run_analysis_pipeline
from app.services.upload_guard import (
    UploadValidationError,
    cleanup_expired_uploads,
    safe_resolve_instance_path,
    validate_and_save_upload,
)
from config import CATEGORY_TO_NICE_CLASSES

main_bp = Blueprint("main", __name__)


class UploadAnalysisForm(FlaskForm):
    target_category = SelectField(
        "Target Goods / Services Category (Optional)",
        choices=[("", "-- Select category (optional) --")]
        + [(cat, cat) for cat in CATEGORY_TO_NICE_CLASSES],
        validators=[Optional()],
    )
    target_nice_classes = StringField(
        "Nice Classes (Optional, comma-separated 1-45)",
        validators=[Optional(), Length(max=80)],
    )
    ocr_language = SelectField(
        "OCR Script / Language",
        choices=[(k, v) for k, v in SUPPORTED_OCR_LANGUAGES.items()],
        default="auto",
        validators=[Optional()],
    )


def _check_upload_ownership(upload: UploadedImage) -> None:
    """Enforce owner-or-ADMIN authorization on uploaded images, crops, results, and PDFs."""
    if not current_user.is_authenticated:
        abort(401)
    if upload.user_id != current_user.id and not current_user.is_admin:
        log_event(
            "AUTHZ_DENIED",
            "uploaded_image",
            resource_id=upload.id,
            details={"owner_id": upload.user_id},
        )
        db.session.commit()
        abort(403)


def admin_or_owner_required(fn):
    """Reserved helper decorator for clarity across protected routes."""

    @wraps(fn)
    @login_required
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


@main_bp.route("/health")
def health():
    mode = get_runtime_mode_info()
    return jsonify({"status": "ok", "demo_mode": mode["demo_mode"]})


@main_bp.route("/")
def index():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))
    trademark_count = Trademark.query.count()
    return render_template("main/landing.html", trademark_count=trademark_count)


@main_bp.route("/dashboard")
@login_required
def dashboard():
    recent_uploads = (
        UploadedImage.query.filter_by(user_id=current_user.id)
        .order_by(UploadedImage.created_at.desc())
        .limit(8)
        .all()
    )
    user_uploads_total = UploadedImage.query.filter_by(user_id=current_user.id).count()
    total_logos = (
        db.session.query(db.func.coalesce(db.func.sum(DetectionHistory.logos_found), 0))
        .filter(DetectionHistory.user_id == current_user.id)
        .scalar()
        or 0
    )
    high_sim_count = (
        db.session.query(SimilarityResult.id)
        .join(DetectionResult, SimilarityResult.detection_result_id == DetectionResult.id)
        .join(UploadedImage, DetectionResult.uploaded_image_id == UploadedImage.id)
        .filter(UploadedImage.user_id == current_user.id, SimilarityResult.band == "High")
        .count()
    )
    trademark_count = Trademark.query.count()

    return render_template(
        "main/dashboard.html",
        recent_uploads=recent_uploads,
        stats={
            "total_uploads": user_uploads_total,
            "total_logos": int(total_logos),
            "high_similarity": high_sim_count,
            "trademarks": trademark_count,
        },
    )


@main_bp.route("/upload", methods=["GET", "POST"])
@login_required
@limiter.limit("20 per hour")
def upload():
    form = UploadAnalysisForm()
    if form.validate_on_submit():
        retention_days = int(current_app.config.get("UPLOAD_RETENTION_DAYS", 30))
        cleanup_expired_uploads(current_app.instance_path, retention_days)

        file_obj = request.files.get("image")
        max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024))
        try:
            saved = validate_and_save_upload(
                file_obj, current_app.instance_path, max_bytes=max_bytes
            )
        except UploadValidationError as exc:
            log_event("UPLOAD_REJECTED", "uploaded_image", details={"reason": str(exc)})
            db.session.commit()
            flash(str(exc), "danger")
            return render_template("main/upload.html", form=form), 400

        upload_row = UploadedImage(
            user_id=current_user.id,
            original_filename=saved.original_filename,
            storage_path=saved.relative_path,
            sha256=saved.sha256,
            width=saved.width,
            height=saved.height,
            target_category=(form.target_category.data or "").strip() or None,
            target_nice_classes=(form.target_nice_classes.data or "").strip() or None,
            ocr_language=normalize_ocr_language(form.ocr_language.data),
        )
        db.session.add(upload_row)
        db.session.flush()

        summary = run_analysis_pipeline(upload_row, saved.absolute_path)
        log_event(
            "ANALYSIS_COMPLETED",
            "uploaded_image",
            resource_id=upload_row.id,
            details=summary,
        )
        db.session.commit()
        flash(
            f"Analysis finished in {summary['elapsed_ms']} ms: "
            f"{summary['logos_found']} logo region(s) evaluated.",
            "success",
        )
        return redirect(url_for("main.results_detail", upload_id=upload_row.id))

    return render_template("main/upload.html", form=form)


@main_bp.route("/results")
@login_required
def results_list():
    q = (request.args.get("q") or "").strip()
    query = UploadedImage.query.filter_by(user_id=current_user.id)
    if q:
        query = query.filter(UploadedImage.original_filename.ilike(f"%{q}%"))
    uploads = query.order_by(UploadedImage.created_at.desc()).all()
    return render_template("main/results_list.html", uploads=uploads, q=q)


@main_bp.route("/results/<int:upload_id>")
@login_required
def results_detail(upload_id: int):
    upload_row = db.session.get(UploadedImage, upload_id)
    if upload_row is None:
        abort(404)
    _check_upload_ownership(upload_row)
    return render_template("main/results.html", upload=upload_row)


@main_bp.route("/compare")
@login_required
def compare_latest():
    latest = (
        UploadedImage.query.filter_by(user_id=current_user.id)
        .order_by(UploadedImage.created_at.desc())
        .first()
    )
    if latest and latest.detections and latest.detections[0].similarity_matches:
        det = latest.detections[0]
        sim = det.similarity_matches[0]
        return redirect(
            url_for("main.compare_pair", detection_id=det.id, trademark_id=sim.trademark_id)
        )
    flash("Upload an image with matches first to open the side-by-side comparison view.", "info")
    return redirect(url_for("main.upload"))


@main_bp.route("/compare/<int:detection_id>/<int:trademark_id>")
@login_required
def compare_pair(detection_id: int, trademark_id: int):
    det = db.session.get(DetectionResult, detection_id)
    if det is None:
        abort(404)
    _check_upload_ownership(det.uploaded_image)

    trademark = db.session.get(Trademark, trademark_id)
    if trademark is None:
        abort(404)

    sim = SimilarityResult.query.filter_by(
        detection_result_id=det.id, trademark_id=trademark.id
    ).first()
    return render_template(
        "main/compare.html",
        detection=det,
        upload=det.uploaded_image,
        trademark=trademark,
        similarity=sim,
    )


@main_bp.route("/uploads/<int:upload_id>/file")
@login_required
def serve_uploaded_image(upload_id: int):
    upload_row = db.session.get(UploadedImage, upload_id)
    if upload_row is None:
        abort(404)
    _check_upload_ownership(upload_row)

    resolved = safe_resolve_instance_path(current_app.instance_path, upload_row.storage_path)
    if resolved is None:
        abort(404)
    return send_file(resolved, mimetype="image/png", max_age=300)


@main_bp.route("/crops/<int:detection_id>/file")
@login_required
def serve_detection_crop(detection_id: int):
    det = db.session.get(DetectionResult, detection_id)
    if det is None:
        abort(404)
    _check_upload_ownership(det.uploaded_image)

    resolved = safe_resolve_instance_path(current_app.instance_path, det.crop_path)
    if resolved is None:
        abort(404)
    return send_file(resolved, mimetype="image/png", max_age=300)


@main_bp.route("/reports/<int:upload_id>/pdf")
@login_required
def download_pdf_report(upload_id: int):
    upload_row = db.session.get(UploadedImage, upload_id)
    if upload_row is None:
        abort(404)
    _check_upload_ownership(upload_row)

    mode = get_runtime_mode_info()
    pdf_bytes = generate_analysis_pdf(upload_row, is_demo_mode=mode["demo_mode"])
    log_event("REPORT_PDF_DOWNLOADED", "uploaded_image", resource_id=upload_row.id)
    db.session.commit()

    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="marklens_report_{upload_row.id}.pdf"'
        },
    )


@main_bp.route("/uploads/<int:upload_id>/delete", methods=["POST"])
@login_required
def delete_upload(upload_id: int):
    upload_row = db.session.get(UploadedImage, upload_id)
    if upload_row is None:
        abort(404)
    _check_upload_ownership(upload_row)

    inst_dir = Path(current_app.instance_path)
    main_file = safe_resolve_instance_path(inst_dir, upload_row.storage_path)
    if main_file:
        main_file.unlink(missing_ok=True)
    for det in upload_row.detections:
        crop_file = safe_resolve_instance_path(inst_dir, det.crop_path)
        if crop_file:
            crop_file.unlink(missing_ok=True)

    db.session.delete(upload_row)
    log_event("UPLOAD_DELETED", "uploaded_image", resource_id=upload_id)
    db.session.commit()
    flash("Uploaded image and associated results permanently deleted.", "info")
    return redirect(url_for("main.results_list"))
