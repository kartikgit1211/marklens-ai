"""Flask application factory for MARKLENS AI."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, render_template

from app.extensions import csrf, db, limiter, login_manager, migrate
from app.models import User
from app.services.pdf_service import DISCLAIMER_TEXT
from app.services.pipeline_service import get_runtime_mode_info
from config import CATEGORY_TO_NICE_CLASSES, CONFIG_MAP


def create_app(config_name: str | None = None) -> Flask:
    """Create and configure the MARKLENS AI Flask application."""
    env_name = config_name or os.environ.get("FLASK_ENV", "development")
    cfg_cls = CONFIG_MAP.get(env_name, CONFIG_MAP["development"])
    if hasattr(cfg_cls, "validate"):
        cfg_cls.validate()

    app = Flask(__name__, instance_relative_config=True)
    app.config.from_object(cfg_cls)
    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    (Path(app.instance_path) / "uploads").mkdir(parents=True, exist_ok=True)
    (Path(app.instance_path) / "crops").mkdir(parents=True, exist_ok=True)

    # Extensions
    db.init_app(app)
    migrate.init_app(app, db)
    csrf.init_app(app)
    limiter.init_app(app)
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message_category = "warning"

    @login_manager.user_loader
    def load_user(user_id: str) -> User | None:
        try:
            return db.session.get(User, int(user_id))
        except (TypeError, ValueError):
            return None

    # Register blueprints
    from app.routes.admin import admin_bp
    from app.routes.analytics import analytics_bp
    from app.routes.auth import auth_bp
    from app.routes.main import main_bp
    from app.routes.trademarks import trademarks_bp
    from app.routes.webcam import webcam_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)
    app.register_blueprint(trademarks_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(webcam_bp)

    @app.context_processor
    def inject_globals():
        return {
            "runtime_mode": get_runtime_mode_info(),
            "legal_disclaimer": DISCLAIMER_TEXT,
            "categories_map": CATEGORY_TO_NICE_CLASSES,
        }

    @app.after_request
    def apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response

    @app.errorhandler(403)
    def err_403(_exc):
        return render_template("errors/error.html", code=403, title="Access Denied"), 403

    @app.errorhandler(404)
    def err_404(_exc):
        return render_template("errors/error.html", code=404, title="Resource Not Found"), 404

    @app.errorhandler(413)
    def err_413(_exc):
        return render_template("errors/error.html", code=413, title="File Too Large"), 413

    @app.errorhandler(429)
    def err_429(_exc):
        return render_template("errors/error.html", code=429, title="Too Many Requests"), 429

    @app.errorhandler(500)
    def err_500(_exc):
        return render_template("errors/error.html", code=500, title="Internal Server Error"), 500

    return app
