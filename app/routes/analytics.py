"""Analytics dashboard and filterable detection history blueprint."""

from __future__ import annotations

from collections import Counter, defaultdict

from flask import Blueprint, render_template, request
from flask_login import current_user, login_required

from app.extensions import db
from app.models import DetectionHistory, DetectionResult, SimilarityResult, Trademark, UploadedImage

analytics_bp = Blueprint("analytics", __name__, url_prefix="/analytics")


@analytics_bp.route("/")
@login_required
def overview():
    band_filter = (request.args.get("band") or "").strip()
    brand_filter = (request.args.get("brand") or "").strip()

    # Admin sees platform-wide analytics; regular users see only their own analyses
    base_uploads_q = UploadedImage.query
    if not current_user.is_admin:
        base_uploads_q = base_uploads_q.filter(UploadedImage.user_id == current_user.id)
    uploads = base_uploads_q.order_by(UploadedImage.created_at.asc()).all()

    timeline_counts: dict[str, int] = defaultdict(int)
    for u in uploads:
        day = u.created_at.strftime("%Y-%m-%d")
        timeline_counts[day] += 1

    sim_query = (
        db.session.query(SimilarityResult, Trademark.brand_name)
        .join(DetectionResult, SimilarityResult.detection_result_id == DetectionResult.id)
        .join(UploadedImage, DetectionResult.uploaded_image_id == UploadedImage.id)
        .join(Trademark, SimilarityResult.trademark_id == Trademark.id)
    )
    if not current_user.is_admin:
        sim_query = sim_query.filter(UploadedImage.user_id == current_user.id)

    band_counts = Counter({"Low": 0, "Moderate": 0, "High": 0})
    top_brand_counts: Counter[str] = Counter()
    for sim, brand_name in sim_query.all():
        if sim.rank == 1:
            band_counts[sim.band] += 1
            top_brand_counts[brand_name] += 1

    # History rows with optional filter
    history_q = (
        db.session.query(DetectionHistory, UploadedImage)
        .join(UploadedImage, DetectionHistory.uploaded_image_id == UploadedImage.id)
    )
    if not current_user.is_admin:
        history_q = history_q.filter(DetectionHistory.user_id == current_user.id)
    if brand_filter:
        history_q = history_q.filter(DetectionHistory.summary_note.ilike(f"%{brand_filter}%"))
    if band_filter in {"Low", "Moderate", "High"}:
        if band_filter == "Low":
            history_q = history_q.filter(DetectionHistory.top_similarity_score < 0.40)
        elif band_filter == "Moderate":
            history_q = history_q.filter(
                DetectionHistory.top_similarity_score >= 0.40,
                DetectionHistory.top_similarity_score <= 0.70,
            )
        else:
            history_q = history_q.filter(DetectionHistory.top_similarity_score > 0.70)

    history_rows = history_q.order_by(DetectionHistory.created_at.desc()).limit(50).all()

    chart_payload = {
        "timeline_labels": list(timeline_counts.keys()),
        "timeline_values": list(timeline_counts.values()),
        "band_labels": ["Low (<40%)", "Moderate (40-70%)", "High (>70%)"],
        "band_values": [band_counts["Low"], band_counts["Moderate"], band_counts["High"]],
        "top_brand_labels": [name for name, _ in top_brand_counts.most_common(6)],
        "top_brand_values": [cnt for _, cnt in top_brand_counts.most_common(6)],
    }

    return render_template(
        "analytics/overview.html",
        chart_payload=chart_payload,
        history_rows=history_rows,
        band_filter=band_filter,
        brand_filter=brand_filter,
        total_analyses=len(uploads),
        scope_label="Platform-Wide" if current_user.is_admin else "Personal Workspace",
    )
