"""Phase 8B tests: auth, rate limiting, oversized frames, drop-frame policy, ephemeral processing, save."""

from __future__ import annotations

import io
import re
from pathlib import Path

from app.models import AuditLog, UploadedImage, User
from app.services.webcam_service import (
    force_acquire_user_slot_for_test,
    force_release_user_slot_for_test,
)
from tests.conftest import login_as, make_synthetic_logo_png_bytes


def _get_webcam_csrf(client) -> str:
    resp = client.get("/webcam/")
    assert resp.status_code == 200
    m = re.search(r'id="webcamCsrfToken"\s+value="([^"]+)"', resp.data.decode("utf-8"))
    assert m, "Webcam CSRF token not rendered"
    return m.group(1)


def test_webcam_requires_authentication(client):
    assert client.get("/webcam/").status_code == 302
    assert client.post("/webcam/detect").status_code in (302, 400, 401)
    assert client.post("/webcam/save").status_code in (302, 400, 401)


def test_webcam_detect_is_ephemeral_and_does_not_persist(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = _get_webcam_csrf(client)
    frame_bytes = make_synthetic_logo_png_bytes(320, 240)

    r = client.post(
        "/webcam/detect",
        headers={"X-CSRFToken": csrf},
        data={"frame": (io.BytesIO(frame_bytes), "live.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 200
    payload = r.get_json()
    assert payload["status"] == "ok"
    assert isinstance(payload["detections"], list)
    assert len(payload["detections"]) >= 1
    assert "inference_ms" in payload

    # Zero disk files written and zero DB rows created
    with app.app_context():
        assert UploadedImage.query.count() == 0
    inst = Path(app.instance_path)
    assert list((inst / "uploads").glob("*")) == []
    assert list((inst / "crops").glob("*")) == []


def test_webcam_rejects_oversized_and_corrupt_frames(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = _get_webcam_csrf(client)
    app.config["WEBCAM_MAX_FRAME_BYTES"] = 512

    oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 600)
    r_big = client.post(
        "/webcam/detect",
        headers={"X-CSRFToken": csrf},
        data={"frame": (io.BytesIO(oversized), "huge.png")},
        content_type="multipart/form-data",
    )
    assert r_big.status_code == 413

    r_bad = client.post(
        "/webcam/detect",
        headers={"X-CSRFToken": csrf},
        data={"frame": (io.BytesIO(b"NOT_AN_IMAGE"), "bad.png")},
        content_type="multipart/form-data",
    )
    assert r_bad.status_code == 400


def test_webcam_drop_frame_when_user_inference_busy(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = _get_webcam_csrf(client)
    frame_bytes = make_synthetic_logo_png_bytes(200, 160)

    with app.app_context():
        alice = User.query.filter_by(email="alice@example.com").first()
        alice_id = alice.id

    force_acquire_user_slot_for_test(alice_id)
    try:
        resp = client.post(
            "/webcam/detect",
            headers={"X-CSRFToken": csrf},
            data={"frame": (io.BytesIO(frame_bytes), "frame.png")},
            content_type="multipart/form-data",
        )
        assert resp.status_code == 429
        assert resp.get_json()["status"] == "dropped"
    finally:
        force_release_user_slot_for_test(alice_id)


def test_webcam_rate_limit_enforced(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = _get_webcam_csrf(client)
    app.config["WEBCAM_RATE_LIMIT"] = "2 per minute"
    frame_bytes = make_synthetic_logo_png_bytes(200, 160)

    for _ in range(2):
        ok_r = client.post(
            "/webcam/detect",
            headers={"X-CSRFToken": csrf},
            data={"frame": (io.BytesIO(frame_bytes), "frame.png")},
            content_type="multipart/form-data",
        )
        assert ok_r.status_code == 200

    limited_r = client.post(
        "/webcam/detect",
        headers={"X-CSRFToken": csrf},
        data={"frame": (io.BytesIO(frame_bytes), "frame.png")},
        content_type="multipart/form-data",
    )
    assert limited_r.status_code == 429


def test_webcam_explicit_save_persists_analysis_and_audits(client, app):
    login_as(client, "alice@example.com", "Password123!")
    csrf = _get_webcam_csrf(client)
    frame_bytes = make_synthetic_logo_png_bytes(240, 180)

    r = client.post(
        "/webcam/save",
        headers={"X-CSRFToken": csrf},
        data={"frame": (io.BytesIO(frame_bytes), "snap.png")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 201
    data = r.get_json()
    assert data["status"] == "saved"
    assert f"/results/{data['upload_id']}" in data["redirect_url"]

    with app.app_context():
        assert UploadedImage.query.count() == 1
        audit = AuditLog.query.filter_by(action="WEBCAM_ANALYSIS_SAVED").first()
        assert audit is not None
