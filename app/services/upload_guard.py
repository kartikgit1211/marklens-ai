"""Secure image upload validation, EXIF stripping, re-encoding, and retention cleanup."""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}
MAX_IMAGE_DIMENSION = 4096
MIN_IMAGE_DIMENSION = 16

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails extension, magic-byte, or image decoding checks."""


@dataclass(frozen=True)
class SanitizedUpload:
    """Metadata and relative path for a validated, re-encoded private upload."""

    original_filename: str
    relative_path: str
    absolute_path: Path
    sha256: str
    width: int
    height: int


def _has_valid_magic_bytes(raw: bytes) -> bool:
    return raw.startswith(_JPEG_MAGIC) or raw.startswith(_PNG_MAGIC)


def validate_and_save_upload(
    file_storage: FileStorage | None,
    instance_dir: str | Path,
    max_bytes: int = 10 * 1024 * 1024,
) -> SanitizedUpload:
    """Validate extension, magic bytes, and Pillow structure; strip EXIF and store cleanly."""
    if file_storage is None or not file_storage.filename:
        raise UploadValidationError("Please choose a JPG, JPEG, or PNG image file to upload.")

    clean_name = secure_filename(file_storage.filename) or "upload.png"
    ext = clean_name.rsplit(".", 1)[-1].lower() if "." in clean_name else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise UploadValidationError(
            "Unsupported file extension. Only JPG, JPEG, and PNG images are permitted."
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise UploadValidationError("The uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise UploadValidationError(
            f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    if not _has_valid_magic_bytes(raw_bytes):
        raise UploadValidationError(
            "File signature does not match a valid JPEG or PNG header."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as verify_img:
            img_format = (verify_img.format or "").upper()
            if img_format not in ALLOWED_FORMATS:
                raise UploadValidationError("Unsupported internal image container format.")
            verify_img.verify()

        with Image.open(io.BytesIO(raw_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            rgb_img = transposed.convert("RGB")
            width, height = rgb_img.size
            if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
                raise UploadValidationError(
                    f"Image is too small ({width}x{height} px). Minimum is {MIN_IMAGE_DIMENSION} px."
                )
            if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
                rgb_img.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)
                width, height = rgb_img.size

            # Re-encode as clean PNG without EXIF or trailing chunks
            out_buf = io.BytesIO()
            rgb_img.save(out_buf, format="PNG", optimize=True)
            sanitized_bytes = out_buf.getvalue()
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadValidationError("Uploaded file is corrupt or cannot be decoded cleanly.") from exc

    digest = hashlib.sha256(sanitized_bytes).hexdigest()
    inst_root = Path(instance_dir).resolve()
    uploads_dir = inst_root / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    unique_name = f"{uuid.uuid4().hex}.png"
    target_path = uploads_dir / unique_name
    target_path.write_bytes(sanitized_bytes)

    return SanitizedUpload(
        original_filename=clean_name[:255],
        relative_path=f"uploads/{unique_name}",
        absolute_path=target_path,
        sha256=digest,
        width=width,
        height=height,
    )


def save_crop_image(crop_rgb: np.ndarray, instance_dir: str | Path) -> str:
    """Persist a Stage A RGB crop privately under instance/crops/ and return relative path."""
    inst_root = Path(instance_dir).resolve()
    crops_dir = inst_root / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}.png"
    target_path = crops_dir / unique_name
    Image.fromarray(crop_rgb.astype(np.uint8)).save(target_path, format="PNG")
    return f"crops/{unique_name}"


def safe_resolve_instance_path(instance_dir: str | Path, relative_path: str) -> Path | None:
    """Resolve a stored relative path within instance/ without allowing path traversal."""
    inst_root = Path(instance_dir).resolve()
    candidate = (inst_root / relative_path).resolve()
    if not str(candidate).startswith(str(inst_root)):
        return None
    if not candidate.is_file():
        return None
    return candidate


def cleanup_expired_uploads(instance_dir: str | Path, retention_days: int) -> int:
    """Remove private upload/crop files older than retention_days (return count removed)."""
    if retention_days <= 0:
        return 0
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    inst_root = Path(instance_dir).resolve()
    removed = 0
    for sub in ("uploads", "crops"):
        folder = inst_root / sub
        if not folder.is_dir():
            continue
        for item in folder.iterdir():
            if not item.is_file():
                continue
            mtime = datetime.fromtimestamp(item.stat().st_mtime, tz=UTC)
            if mtime < cutoff:
                item.unlink(missing_ok=True)
                removed += 1
    return removed
