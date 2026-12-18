"""Authentication, CSRF, RBAC, and tenant isolation security tests."""

from __future__ import annotations

import io

from app.models import UploadedImage, User
from tests.conftest import extract_csrf, login_as, make_synthetic_logo_png_bytes


def test_register_forces_user_role_even_if_tampered(client, app):
    resp = client.get("/auth/register")
    token = extract_csrf(resp.data)
    post = client.post(
        "/auth/register",
        data={
            "full_name": "Mallory Attacker",
            "email": "mallory@example.com",
            "password": "Password123!",
            "confirm_password": "Password123!",
            "role": "ADMIN",  # Attempt privilege escalation
            "csrf_token": token,
        },
        follow_redirects=False,
    )
    assert post.status_code == 302
    with app.app_context():
        u = User.query.filter_by(email="mallory@example.com").first()
        assert u is not None
        assert u.role == "USER"


def test_csrf_protection_enforced(client):
    resp = client.post("/auth/login", data={"email": "alice@example.com", "password": "Password123!"})
    assert resp.status_code == 400


def test_user_isolation_prevents_viewing_other_users_upload(client, app):
    # Alice uploads an image
    login_as(client, "alice@example.com", "Password123!")
    up_page = client.get("/upload")
    csrf = extract_csrf(up_page.data)
    png_bytes = make_synthetic_logo_png_bytes()
    resp = client.post(
        "/upload",
        data={
            "csrf_token": csrf,
            "target_category": "Technology",
            "image": (io.BytesIO(png_bytes), "alice_logo.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=False,
    )
    assert resp.status_code == 302

    with app.app_context():
        alice = User.query.filter_by(email="alice@example.com").first()
        upload = UploadedImage.query.filter_by(user_id=alice.id).first()
        assert upload is not None
        upload_id = upload.id
        det_id = upload.detections[0].id

    # Sign out Alice and sign in as Bob
    out_csrf = extract_csrf(client.get("/dashboard").data)
    client.post("/auth/logout", data={"csrf_token": out_csrf})
    login_as(client, "bob@example.com", "Password123!")

    # Bob must get 403 on Alice's results, file, crop, PDF, and delete
    assert client.get(f"/results/{upload_id}").status_code == 403
    assert client.get(f"/uploads/{upload_id}/file").status_code == 403
    assert client.get(f"/crops/{det_id}/file").status_code == 403
    assert client.get(f"/reports/{upload_id}/pdf").status_code == 403
    del_csrf = extract_csrf(client.get("/dashboard").data)
    assert client.post(f"/uploads/{upload_id}/delete", data={"csrf_token": del_csrf}).status_code == 403


def test_non_admin_denied_admin_panel(client):
    login_as(client, "alice@example.com", "Password123!")
    assert client.get("/admin/").status_code == 403
    assert client.get("/admin/trademarks/new").status_code == 403


def test_security_headers_present(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"
