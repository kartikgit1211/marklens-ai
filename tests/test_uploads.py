"""Upload validation, EXIF stripping, spoofed header rejection, and cleanup tests."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

from PIL import Image

from app.services.upload_guard import cleanup_expired_uploads
from tests.conftest import extract_csrf, login_as, make_synthetic_logo_png_bytes


def test_rejects_wrong_extension_and_spoofed_png(client):
    login_as(client, "alice@example.com", "Password123!")
    csrf = extract_csrf(client.get("/upload").data)

    # Disallowed extension
    r1 = client.post(
        "/upload",
        data={"csrf_token": csrf, "image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r1.status_code == 400
    assert b"Unsupported file extension" in r1.data

    # Spoofed PNG extension with non-PNG magic bytes
    csrf2 = extract_csrf(client.get("/upload").data)
    r2 = client.post(
        "/upload",
        data={"csrf_token": csrf2, "image": (io.BytesIO(b"NOT_A_PNG_PAYLOAD"), "evil.png")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400
    assert b"signature" in r2.data.lower()


def test_strips_exif_metadata_from_jpeg_upload(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = extract_csrf(client.get("/upload").data)

    # Create JPEG containing synthetic EXIF artist tag
    raw_im = Image.new("RGB", (200, 200), (240, 240, 240))
    exif = raw_im.getexif()
    exif[0x013B] = "Sensitive Photographer Name"
    buf = io.BytesIO()
    raw_im.save(buf, format="JPEG", exif=exif.tobytes())
    buf.seek(0)

    r = client.post(
        "/upload",
        data={
            "csrf_token": csrf,
            "target_category": "Electronics",
            "image": (buf, "exif_photo.jpg"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert r.status_code == 302

    uploads_dir = Path(app.instance_path) / "uploads"
    saved_files = list(uploads_dir.glob("*.png"))
    assert len(saved_files) == 1
    with Image.open(saved_files[0]) as stored:
        assert len(stored.getexif()) == 0


def test_cleanup_expired_uploads_removes_old_files(tmp_path: Path):
    up_dir = tmp_path / "instance" / "uploads"
    up_dir.mkdir(parents=True)
    old_file = up_dir / "old.png"
    old_file.write_bytes(make_synthetic_logo_png_bytes())
    old_mtime = time.time() - (40 * 86400)
    os.utime(old_file, (old_mtime, old_mtime))

    fresh_file = up_dir / "fresh.png"
    fresh_file.write_bytes(make_synthetic_logo_png_bytes())

    removed = cleanup_expired_uploads(tmp_path / "instance", retention_days=30)
    assert removed == 1
    assert not old_file.exists()
    assert fresh_file.exists()
