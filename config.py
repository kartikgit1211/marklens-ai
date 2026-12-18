"""Application configuration classes, similarity weights, and Nice-class mappings."""

import os
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

if os.environ.get("FLASK_ENV") != "testing":
    load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
INSTANCE_DIR = BASE_DIR / "instance"

# Mapping from trademark category labels to WIPO Nice Classification numbers (1-45)
CATEGORY_TO_NICE_CLASSES: dict[str, list[int]] = {
    "Clothing": [25],
    "Electronics": [9, 11],
    "Food and beverages": [29, 30, 32],
    "Automobile": [12, 37],
    "Sports": [25, 28, 41],
    "Technology": [9, 42],
    "Healthcare": [5, 10, 44],
}


class BaseConfig:
    """Shared settings across development, testing, and production."""

    SECRET_KEY = os.environ.get("SECRET_KEY") or "dev-only-insecure-secret-change-in-env"
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Session & CSRF security
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_NAME = "marklens_session"
    PERMANENT_SESSION_LIFETIME = timedelta(minutes=60)
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

    # Rate limiting
    RATELIMIT_STORAGE_URI = os.environ.get("RATELIMIT_STORAGE_URI", "memory://")
    RATELIMIT_HEADERS_ENABLED = True

    # Upload limits (10 MB max, JPG/JPEG/PNG only)
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024
    UPLOAD_RETENTION_DAYS = int(os.environ.get("UPLOAD_RETENTION_DAYS", "30"))

    # Phase 8B Live Webcam limits (no persistence unless explicitly saved)
    WEBCAM_MAX_FRAME_BYTES = int(os.environ.get("WEBCAM_MAX_FRAME_BYTES", str(1024 * 1024)))
    WEBCAM_RATE_LIMIT = os.environ.get("WEBCAM_RATE_LIMIT", "240 per minute")
    WEBCAM_MAX_DIMENSION = 960

    # AI Pipeline configuration
    YOLO_WEIGHTS_PATH = os.environ.get("YOLO_WEIGHTS_PATH", "data/weights/yolov8_logo.pt")
    CLIP_MODEL_NAME = os.environ.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
    EMBEDDING_ENCODER_MODE = os.environ.get("EMBEDDING_ENCODER_MODE", "baseline")  # baseline | fine_tuned
    SIAMESE_WEIGHTS_PATH = os.environ.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
    USE_PRETRAINED_ENCODER = os.environ.get("USE_PRETRAINED_ENCODER", "1") == "1"
    USE_EASYOCR = os.environ.get("USE_EASYOCR", "1") == "1"
    BRAND_ID_THRESHOLD = float(os.environ.get("BRAND_ID_THRESHOLD", "0.45"))

    # Configurable composite similarity weights (must sum to 1.0 when text/class enabled)
    SIMILARITY_WEIGHT_VISUAL = float(os.environ.get("SIMILARITY_WEIGHT_VISUAL", "0.55"))
    SIMILARITY_WEIGHT_TEXT = float(os.environ.get("SIMILARITY_WEIGHT_TEXT", "0.30"))
    SIMILARITY_WEIGHT_CLASS = float(os.environ.get("SIMILARITY_WEIGHT_CLASS", "0.15"))

    # Similarity score bands (technical indicators only: <40% Low, 40-70% Moderate, >70% High)
    BAND_LOW_MAX = 0.40
    BAND_MODERATE_MAX = 0.70


class DevelopmentConfig(BaseConfig):
    """Local development config defaulting to SQLite inside instance/."""

    DEBUG = True
    SESSION_COOKIE_SECURE = False
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", f"sqlite:///{INSTANCE_DIR / 'marklens.db'}"
    )


class TestingConfig(BaseConfig):
    """Automated test suite configuration."""

    TESTING = True
    DEBUG = False
    SESSION_COOKIE_SECURE = False
    SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
    # Keep unit/integration tests deterministic offline without downloading HF/EasyOCR weights
    USE_PRETRAINED_ENCODER = False
    USE_EASYOCR = False
    EMBEDDING_ENCODER_MODE = "baseline"


class ProductionConfig(BaseConfig):
    """Production configuration requiring explicit SECRET_KEY and DATABASE_URL."""

    DEBUG = False
    SESSION_COOKIE_SECURE = True
    SQLALCHEMY_DATABASE_URI = os.environ.get("DATABASE_URL", "")

    @classmethod
    def validate(cls) -> None:
        if not os.environ.get("SECRET_KEY"):
            raise RuntimeError("SECRET_KEY environment variable is required in production.")
        if not os.environ.get("DATABASE_URL"):
            raise RuntimeError("DATABASE_URL environment variable is required in production.")


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}
