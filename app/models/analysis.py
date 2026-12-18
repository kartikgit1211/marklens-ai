"""Uploaded images, detected logo crops, ranked similarity matches, and history models."""

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.extensions import db
from app.models.trademark import Trademark
from app.models.user import User, utcnow


class UploadedImage(db.Model):
    """Sanitized user-uploaded image stored privately under instance/uploads/."""

    __tablename__ = "uploaded_images"
    __table_args__ = (Index("ix_uploads_user_created", "user_id", "created_at"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(500), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    target_category: Mapped[str | None] = mapped_column(String(80), nullable=True)
    target_nice_classes: Mapped[str | None] = mapped_column(String(80), nullable=True)
    ocr_language: Mapped[str] = mapped_column(String(20), default="auto", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    user: Mapped[User] = relationship(back_populates="uploads")
    detections: Mapped[list["DetectionResult"]] = relationship(
        back_populates="uploaded_image",
        cascade="all, delete-orphan",
        order_by="DetectionResult.logo_index.asc()",
    )
    history_entry: Mapped["DetectionHistory | None"] = relationship(
        back_populates="uploaded_image", uselist=False, cascade="all, delete-orphan"
    )


class DetectionResult(db.Model):
    """Single localized logo bounding box, crop, identified brand, and OCR text."""

    __tablename__ = "detection_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    uploaded_image_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("uploaded_images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    logo_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    detection_confidence: Mapped[float] = mapped_column(Float, nullable=False)
    crop_path: Mapped[str] = mapped_column(String(500), nullable=False)
    predicted_brand: Mapped[str] = mapped_column(String(180), default="Unknown brand", nullable=False)
    identification_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ocr_text: Mapped[str | None] = mapped_column(String(255), nullable=True)
    ocr_script: Mapped[str | None] = mapped_column(String(30), nullable=True)
    is_demo_output: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    uploaded_image: Mapped[UploadedImage] = relationship(back_populates="detections")
    similarity_matches: Mapped[list["SimilarityResult"]] = relationship(
        back_populates="detection",
        cascade="all, delete-orphan",
        order_by="SimilarityResult.rank.asc()",
    )


class SimilarityResult(db.Model):
    """Ranked trademark similarity breakdown (visual, text, Nice-class, composite)."""

    __tablename__ = "similarity_results"
    __table_args__ = (Index("ix_sim_det_rank", "detection_result_id", "rank"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    detection_result_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("detection_results.id", ondelete="CASCADE"), nullable=False, index=True
    )
    trademark_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("trademarks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    rank: Mapped[int] = mapped_column(Integer, nullable=False)
    visual_score: Mapped[float] = mapped_column(Float, nullable=False)
    text_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    class_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    combined_score: Mapped[float] = mapped_column(Float, nullable=False)
    band: Mapped[str] = mapped_column(String(20), nullable=False)  # Low | Moderate | High
    is_duplicate_flag: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    detection: Mapped[DetectionResult] = relationship(back_populates="similarity_matches")
    trademark: Mapped[Trademark] = relationship(foreign_keys=[trademark_id])


class DetectionHistory(db.Model):
    """Summary timeline entry per uploaded analysis for dashboard and filtering."""

    __tablename__ = "detection_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    uploaded_image_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("uploaded_images.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    logos_found: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    top_similarity_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    summary_note: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )

    user: Mapped[User] = relationship(foreign_keys=[user_id])
    uploaded_image: Mapped[UploadedImage] = relationship(back_populates="history_entry")
