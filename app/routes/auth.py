"""Authentication blueprint: registration, login, logout, and rate-limited forms."""

from __future__ import annotations

from urllib.parse import urlsplit

from flask import Blueprint, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required, login_user, logout_user
from flask_wtf import FlaskForm
from wtforms import BooleanField, PasswordField, StringField
from wtforms.validators import DataRequired, Email, EqualTo, Length

from app.extensions import db, limiter
from app.models import User
from app.services.audit_service import log_event

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")


class LoginForm(FlaskForm):
    email = StringField("Email", validators=[DataRequired(), Email(check_deliverability=False), Length(max=255)])
    password = PasswordField("Password", validators=[DataRequired(), Length(min=1, max=128)])
    remember = BooleanField("Keep me signed in")


class RegisterForm(FlaskForm):
    full_name = StringField("Full Name", validators=[DataRequired(), Length(min=2, max=150)])
    email = StringField("Email", validators=[DataRequired(), Email(check_deliverability=False), Length(max=255)])
    password = PasswordField(
        "Password",
        validators=[DataRequired(), Length(min=8, max=128)],
    )
    confirm_password = PasswordField(
        "Confirm Password",
        validators=[
            DataRequired(),
            EqualTo("password", message="Passwords must match."),
        ],
    )


def _is_safe_next(target: str | None) -> bool:
    if not target:
        return False
    parsed = urlsplit(target)
    return not parsed.scheme and not parsed.netloc and target.startswith("/")


@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit("15 per minute")
def login():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = LoginForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        user = User.query.filter_by(email=email).first()
        if user is None or not user.check_password(form.password.data):
            log_event("AUTH_LOGIN_FAILED", "user", details={"email": email})
            db.session.commit()
            flash("Invalid email or password.", "danger")
            return render_template("auth/login.html", form=form), 401

        if not user.is_active:
            log_event("AUTH_LOGIN_DISABLED", "user", resource_id=user.id, actor=user)
            db.session.commit()
            flash("This account has been deactivated by an administrator.", "danger")
            return render_template("auth/login.html", form=form), 403

        login_user(user, remember=bool(form.remember.data))
        log_event("AUTH_LOGIN_SUCCESS", "user", resource_id=user.id, actor=user)
        db.session.commit()
        next_url = request.args.get("next")
        if _is_safe_next(next_url):
            return redirect(next_url)
        return redirect(url_for("main.dashboard"))

    return render_template("auth/login.html", form=form)


@auth_bp.route("/register", methods=["GET", "POST"])
@limiter.limit("10 per minute")
def register():
    if current_user.is_authenticated:
        return redirect(url_for("main.dashboard"))

    form = RegisterForm()
    if form.validate_on_submit():
        email = form.email.data.strip().lower()
        if User.query.filter_by(email=email).first():
            flash("An account with this email already exists.", "warning")
            return render_template("auth/register.html", form=form), 409

        # Always assign role='USER' on public signup regardless of request parameters
        user = User(
            email=email,
            full_name=form.full_name.data.strip(),
            role="USER",
            is_active=True,
        )
        user.set_password(form.password.data)
        db.session.add(user)
        db.session.flush()
        log_event("AUTH_REGISTER", "user", resource_id=user.id, actor=user)
        db.session.commit()

        login_user(user)
        flash("Account created successfully. Welcome to MARKLENS AI.", "success")
        return redirect(url_for("main.dashboard"))

    return render_template("auth/register.html", form=form)


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    log_event("AUTH_LOGOUT", "user", resource_id=current_user.id, actor=current_user)
    db.session.commit()
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.login"))
