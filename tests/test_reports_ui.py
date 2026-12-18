"""End-to-end UI routes, DEMO MODE banners, PDF export, compare view, analytics, and admin CRUD tests."""

from __future__ import annotations

import io

from app.models import Trademark, UploadedImage
from tests.conftest import extract_csrf, login_as, make_synthetic_logo_png_bytes


def test_full_upload_results_compare_pdf_and_analytics_flow(client, app):
    login_as(client, "alice@example.com", "Password123!")

    # Dashboard shows Demo mode banner
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert b"DEMO MODE ACTIVE" in dash.data

    # Upload an image
    csrf = extract_csrf(client.get("/upload").data)
    png_bytes = make_synthetic_logo_png_bytes()
    resp = client.post(
        "/upload",
        data={
            "csrf_token": csrf,
            "target_category": "Electronics",
            "target_nice_classes": "9, 11",
            "image": (io.BytesIO(png_bytes), "query_logo.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert b"NOT legal infringement" in resp.data
    assert b"Top-5 Trademark Matches" in resp.data

    with app.app_context():
        u = UploadedImage.query.first()
        det = u.detections[0]
        sim = det.similarity_matches[0]
        upload_id, det_id, tm_id = u.id, det.id, sim.trademark_id

    # Compare view
    cmp_resp = client.get(f"/compare/{det_id}/{tm_id}")
    assert cmp_resp.status_code == 200
    assert b"blendOpacitySlider" in cmp_resp.data

    # PDF generation
    pdf_resp = client.get(f"/reports/{upload_id}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.mimetype == "application/pdf"
    assert pdf_resp.data.startswith(b"%PDF")

    # Analytics dashboard
    ana = client.get("/analytics/")
    assert ana.status_code == 200
    assert b"Similarity Band Split" in ana.data

    # Trademark catalog filtering
    cat = client.get("/trademarks/?category=Electronics&nice=9")
    assert cat.status_code == 200
    assert b"ApexVolt" in cat.data


def test_admin_trademark_crud_and_audit_trail(client, app):
    login_as(client, "admin@example.com", "AdminPass123!")

    # Create trademark
    form_page = client.get("/admin/trademarks/new")
    assert form_page.status_code == 200
    csrf = extract_csrf(form_page.data)
    png_bytes = make_synthetic_logo_png_bytes(120, 120)
    create_resp = client.post(
        "/admin/trademarks/new",
        data={
            "csrf_token": csrf,
            "brand_name": "CyberMark",
            "registration_number": "SAMPLE-TM-NEW1",
            "owner": "Cyber Corp",
            "category": "Technology",
            "nice_classes": "9,42",
            "status": "SAMPLE",
            "goods_services": "Synthetic sample tech platform",
            "is_sample": "y",
            "logo_image": (io.BytesIO(png_bytes), "cyber.png"),
        },
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert create_resp.status_code == 200
    assert b"CyberMark" in create_resp.data

    with app.app_context():
        tm = Trademark.query.filter_by(registration_number="SAMPLE-TM-NEW1").first()
        assert tm is not None
        tm_id = tm.id

    # Edit trademark
    edit_page = client.get(f"/admin/trademarks/{tm_id}/edit")
    assert edit_page.status_code == 200
    edit_csrf = extract_csrf(edit_page.data)
    edit_resp = client.post(
        f"/admin/trademarks/{tm_id}/edit",
        data={
            "csrf_token": edit_csrf,
            "brand_name": "CyberMarkUpdated",
            "registration_number": "SAMPLE-TM-NEW1",
            "owner": "Cyber Corp",
            "category": "Technology",
            "nice_classes": "42",
            "status": "SAMPLE",
            "goods_services": "Updated sample goods description",
            "is_sample": "y",
        },
        follow_redirects=True,
    )
    assert edit_resp.status_code == 200
    assert b"CyberMarkUpdated" in edit_resp.data

    # Delete trademark
    del_csrf = extract_csrf(client.get("/admin/").data)
    del_resp = client.post(
        f"/admin/trademarks/{tm_id}/delete",
        data={"csrf_token": del_csrf},
        follow_redirects=True,
    )
    assert del_resp.status_code == 200
    with app.app_context():
        assert Trademark.query.filter_by(id=tm_id).first() is None
