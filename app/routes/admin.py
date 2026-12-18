"""Administrator panel blueprint: trademark CRUD, user roster, and audit log viewer."""

from __future__ import annotations

from datetime import date
from functools import wraps
from pathlib import Path

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    redirect,
    render_template,
    request,
    url_for,
)
from flask_login import current_user, login_required
from flask_wtf import FlaskForm
from wtforms import BooleanField, DateField, SelectField, StringField, TextAreaField
from wtforms.validators import DataRequired, Length, Optional

from ai.embeddings.encoder import encode_logo_image, vector_to_bytes
from ai.scoring.scorer import nice_classes_for_category
from app.extensions import db
from app.models import AuditLog, Trademark, User
from app.services.audit_service import log_event
from app.services.pipeline_service import invalidate_trademark_index_cache
from app.services.upload_guard import UploadValidationError, validate_and_save_upload
from config import CATEGORY_TO_NICE_CLASSES

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


def admin_required(fn):
    """Restrict access strictly to active ADMIN accounts."""

    @wraps(fn)
    @login_required
    def wrapper(*args, **kwargs):
        if not current_user.is_admin:
            log_event("AUTHZ_ADMIN_DENIED", "admin_panel")
            db.session.commit()
            abort(403)
        return fn(*args, **kwargs)

    return wrapper


class TrademarkForm(FlaskForm):
    brand_name = StringField("Brand Name", validators=[DataRequired(), Length(min=1, max=180)])
    registration_number = StringField(
        "Registration Number", validators=[DataRequired(), Length(min=2, max=80)]
    )
    owner = StringField("Owner / Proprietor", validators=[DataRequired(), Length(min=2, max=200)])
    category = SelectField(
        "Category",
        choices=[(cat, cat) for cat in CATEGORY_TO_NICE_CLASSES],
        validators=[DataRequired()],
    )
    nice_classes = StringField(
        "Nice Classes (comma-separated, e.g. 9,42)",
        validators=[Optional(), Length(max=80)],
    )
    status = SelectField(
        "Status",
        choices=[("SAMPLE", "SAMPLE"), ("Registered", "Registered"), ("Pending", "Pending")],
        default="SAMPLE",
    )
    registration_date = DateField("Registration Date", validators=[Optional()], default=date.today)
    goods_services = TextAreaField(
        "Goods & Services Description", validators=[DataRequired(), Length(min=3, max=2000)]
    )
    is_sample = BooleanField("Synthetic / Sample Record", default=True)


def _compute_tm_embedding(image_abs_path: Path) -> bytes | None:
    import numpy as np
    from PIL import Image

    clip_model = current_app.config.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    use_pretrained = bool(current_app.config.get("USE_PRETRAINED_ENCODER", True))
    encoder_mode = current_app.config.get("EMBEDDING_ENCODER_MODE", "baseline")
    siamese_weights = current_app.config.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
    try:
        with Image.open(image_abs_path) as img:
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
        vec, _ = encode_logo_image(
            rgb,
            model_name=clip_model,
            use_pretrained=use_pretrained,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights,
        )
        return vector_to_bytes(vec)
    except OSError:
        return None


@admin_bp.route("/")
@admin_required
def panel():
    trademarks = Trademark.query.order_by(Trademark.id.desc()).all()
    users = User.query.order_by(User.id.asc()).all()
    logs = AuditLog.query.order_by(AuditLog.created_at.desc()).limit(30).all()
    return render_template(
        "admin/panel.html",
        trademarks=trademarks,
        users=users,
        logs=logs,
    )


@admin_bp.route("/trademarks/new", methods=["GET", "POST"])
@admin_required
def create_trademark():
    form = TrademarkForm()
    if form.validate_on_submit():
        reg_no = form.registration_number.data.strip()
        if Trademark.query.filter_by(registration_number=reg_no).first():
            flash("A trademark with that registration number already exists.", "warning")
            return render_template("admin/trademark_form.html", form=form, mode="create"), 409

        file_obj = request.files.get("logo_image")
        max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024))
        try:
            saved = validate_and_save_upload(
                file_obj, current_app.instance_path, max_bytes=max_bytes
            )
        except UploadValidationError as exc:
            flash(str(exc), "danger")
            return render_template("admin/trademark_form.html", form=form, mode="create"), 400

        nice_raw = (form.nice_classes.data or "").strip()
        if not nice_raw:
            nice_raw = ",".join(str(c) for c in nice_classes_for_category(form.category.data))

        emb_bytes = _compute_tm_embedding(saved.absolute_path)
        tm = Trademark(
            brand_name=form.brand_name.data.strip(),
            image_path=saved.relative_path,
            registration_number=reg_no,
            owner=form.owner.data.strip(),
            category=form.category.data,
            nice_classes=nice_raw,
            status=form.status.data,
            registration_date=form.registration_date.data,
            goods_services=form.goods_services.data.strip(),
            is_sample=bool(form.is_sample.data),
            embedding_vector=emb_bytes,
        )
        db.session.add(tm)
        db.session.flush()
        log_event("ADMIN_TRADEMARK_CREATE", "trademark", resource_id=tm.id)
        db.session.commit()
        invalidate_trademark_index_cache()
        flash(f"Trademark '{tm.brand_name}' added and indexed.", "success")
        return redirect(url_for("admin.panel"))

    return render_template("admin/trademark_form.html", form=form, mode="create")


@admin_bp.route("/trademarks/<int:tm_id>/edit", methods=["GET", "POST"])
@admin_required
def edit_trademark(tm_id: int):
    tm = db.session.get(Trademark, tm_id)
    if tm is None:
        abort(404)
    form = TrademarkForm(obj=tm)
    if form.validate_on_submit():
        new_reg = form.registration_number.data.strip()
        existing = Trademark.query.filter(
            Trademark.registration_number == new_reg, Trademark.id != tm.id
        ).first()
        if existing:
            flash("Another trademark already uses that registration number.", "warning")
            return render_template(
                "admin/trademark_form.html", form=form, mode="edit", trademark=tm
            ), 409

        tm.brand_name = form.brand_name.data.strip()
        tm.registration_number = new_reg
        tm.owner = form.owner.data.strip()
        tm.category = form.category.data
        tm.nice_classes = (
            (form.nice_classes.data or "").strip()
            or ",".join(str(c) for c in nice_classes_for_category(form.category.data))
        )
        tm.status = form.status.data
        tm.registration_date = form.registration_date.data
        tm.goods_services = form.goods_services.data.strip()
        tm.is_sample = bool(form.is_sample.data)

        file_obj = request.files.get("logo_image")
        if file_obj and file_obj.filename:
            max_bytes = int(current_app.config.get("MAX_CONTENT_LENGTH", 10 * 1024 * 1024))
            try:
                saved = validate_and_save_upload(
                    file_obj, current_app.instance_path, max_bytes=max_bytes
                )
            except UploadValidationError as exc:
                flash(str(exc), "danger")
                return render_template(
                    "admin/trademark_form.html", form=form, mode="edit", trademark=tm
                ), 400
            tm.image_path = saved.relative_path
            tm.embedding_vector = _compute_tm_embedding(saved.absolute_path)

        log_event("ADMIN_TRADEMARK_EDIT", "trademark", resource_id=tm.id)
        db.session.commit()
        invalidate_trademark_index_cache()
        flash(f"Trademark '{tm.brand_name}' updated.", "success")
        return redirect(url_for("admin.panel"))

    return render_template("admin/trademark_form.html", form=form, mode="edit", trademark=tm)


@admin_bp.route("/trademarks/<int:tm_id>/delete", methods=["POST"])
@admin_required
def delete_trademark(tm_id: int):
    tm = db.session.get(Trademark, tm_id)
    if tm is None:
        abort(404)
    brand = tm.brand_name
    db.session.delete(tm)
    log_event(
        "ADMIN_TRADEMARK_DELETE", "trademark", resource_id=tm_id, details={"brand": brand}
    )
    db.session.commit()
    invalidate_trademark_index_cache()
    flash(f"Trademark '{brand}' deleted from catalog.", "info")
    return redirect(url_for("admin.panel"))


@admin_bp.route("/users/<int:user_id>/toggle-active", methods=["POST"])
@admin_required
def toggle_user_active(user_id: int):
    user = db.session.get(User, user_id)
    if user is None:
        abort(404)
    if user.id == current_user.id:
        flash("You cannot deactivate your own currently signed-in admin account.", "warning")
        return redirect(url_for("admin.panel"))
    user.is_active = not user.is_active
    log_event(
        "ADMIN_USER_TOGGLE",
        "user",
        resource_id=user.id,
        details={"is_active": user.is_active},
    )
    db.session.commit()
    flash(
        f"Account {user.email} is now {'active' if user.is_active else 'inactive'}.",
        "info",
    )
    return redirect(url_for("admin.panel"))
