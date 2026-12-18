"""Trademark catalog browser and safe image serving routes."""

from __future__ import annotations

from pathlib import Path

from flask import Blueprint, abort, current_app, render_template, request, send_file
from flask_login import login_required

from app.extensions import db
from app.models import Trademark
from app.services.pipeline_service import resolve_trademark_image_path
from config import CATEGORY_TO_NICE_CLASSES

trademarks_bp = Blueprint("trademarks", __name__, url_prefix="/trademarks")


@trademarks_bp.route("/")
@login_required
def catalog():
    q = (request.args.get("q") or "").strip()
    category = (request.args.get("category") or "").strip()
    nice_filter = (request.args.get("nice") or "").strip()

    query = Trademark.query
    if q:
        like_term = f"%{q}%"
        query = query.filter(
            db.or_(
                Trademark.brand_name.ilike(like_term),
                Trademark.registration_number.ilike(like_term),
                Trademark.owner.ilike(like_term),
                Trademark.goods_services.ilike(like_term),
            )
        )
    if category:
        query = query.filter(Trademark.category == category)
    if nice_filter and nice_filter.isdigit():
        # Filter in SQL by bounded comma-match or exact token later in Python for cleanliness
        candidates = query.order_by(Trademark.brand_name.asc()).all()
        target_cls = int(nice_filter)
        records = [tm for tm in candidates if target_cls in tm.nice_class_list()]
    else:
        records = query.order_by(Trademark.brand_name.asc()).all()

    return render_template(
        "trademarks/catalog.html",
        trademarks=records,
        categories=list(CATEGORY_TO_NICE_CLASSES.keys()),
        q=q,
        selected_category=category,
        selected_nice=nice_filter,
    )


@trademarks_bp.route("/<int:tm_id>")
@login_required
def detail(tm_id: int):
    tm = db.session.get(Trademark, tm_id)
    if tm is None:
        abort(404)
    return render_template("trademarks/detail.html", trademark=tm)


@trademarks_bp.route("/<int:tm_id>/image")
@login_required
def trademark_image(tm_id: int):
    tm = db.session.get(Trademark, tm_id)
    if tm is None:
        abort(404)
    app_root = Path(current_app.root_path).parent
    resolved = resolve_trademark_image_path(tm, app_root)
    if resolved is None:
        abort(404)
    return send_file(resolved, max_age=600)
