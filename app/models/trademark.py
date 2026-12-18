"""Registered/sample trademark catalog SQLAlchemy model."""

from datetime import date, datetime

from sqlalchemy import Boolean, Date, DateTime, Integer, LargeBinary, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.extensions import db
from app.models.user import utcnow


class Trademark(db.Model):
    """Trademark reference record with Nice classes and cached embedding vector."""

    __tablename__ = "trademarks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    brand_name: Mapped[str] = mapped_column(String(180), nullable=False, index=True)
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    registration_number: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    owner: Mapped[str] = mapped_column(String(200), nullable=False)
    category: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    nice_classes: Mapped[str] = mapped_column(String(80), nullable=False)  # e.g. "9,42"
    status: Mapped[str] = mapped_column(String(40), default="SAMPLE", nullable=False)
    registration_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    goods_services: Mapped[str] = mapped_column(Text, nullable=False)
    is_sample: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    embedding_vector: Mapped[bytes | None] = mapped_column(LargeBinary, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    def nice_class_list(self) -> list[int]:
        """Parse stored comma-separated Nice classes into sorted integer list."""
        vals = []
        for token in (self.nice_classes or "").split(","):
            token = token.strip()
            if token.isdigit():
                vals.append(int(token))
        return sorted(set(vals))
