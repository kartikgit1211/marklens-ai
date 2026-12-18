"""Pytest fixtures and helpers for MARKLENS AI."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from ai.embeddings.encoder import encode_logo_image, vector_to_bytes
from app import create_app
from app.extensions import db
from app.models import Trademark, User


@pytest.fixture
def app(tmp_path: Path):
    """Create isolated Flask application with temporary instance folder and seeded sample data."""
    app = create_app("testing")
    app.instance_path = str(tmp_path / "instance")
    (tmp_path / "instance" / "uploads").mkdir(parents=True, exist_ok=True)
    (tmp_path / "instance" / "crops").mkdir(parents=True, exist_ok=True)

    with app.app_context():
        db.create_all()

        # Seed deterministic sample users
        u1 = User(email="alice@example.com", full_name="Alice User", role="USER")
        u1.set_password("Password123!")
        u2 = User(email="bob@example.com", full_name="Bob User", role="USER")
        u2.set_password("Password123!")
        admin = User(email="admin@example.com", full_name="Admin User", role="ADMIN")
        admin.set_password("AdminPass123!")
        db.session.add_all([u1, u2, admin])

        # Seed 6 synthetic trademarks pointing to real PNGs inside tmp_path
        import numpy as np

        specs = [
            ("ApexVolt", "Electronics", "9,11", "SAMPLE-TM-9001", (34, 211, 238)),
            ("VerdantLeaf", "Food and beverages", "29,30,32", "SAMPLE-TM-9002", (74, 222, 128)),
            ("NovaStride", "Clothing", "25", "SAMPLE-TM-9003", (139, 92, 246)),
            ("KwikPulse", "Technology", "9,42", "SAMPLE-TM-9004", (236, 72, 153)),
            ("TerraDrive", "Automobile", "12,37", "SAMPLE-TM-9005", (250, 204, 21)),
            ("VitalShield", "Healthcare", "5,10,44", "SAMPLE-TM-9006", (248, 113, 113)),
        ]
        for idx, (brand, cat, nice, reg_no, color) in enumerate(specs, start=1):
            img_path = tmp_path / f"tm_{idx}.png"
            im = Image.new("RGB", (160, 160), (18, 26, 51))
            d = ImageDraw.Draw(im)
            d.rectangle([30 + idx * 4, 30, 130, 120], fill=color)
            d.text((24, 132), brand, fill=(255, 255, 255))
            im.save(img_path, format="PNG")

            vec, _ = encode_logo_image(np.asarray(im, dtype=np.uint8), use_pretrained=False)
            tm = Trademark(
                brand_name=brand,
                image_path=str(img_path),
                registration_number=reg_no,
                owner=f"{brand} Sample Owner",
                category=cat,
                nice_classes=nice,
                status="SAMPLE",
                goods_services=f"SYNTHETIC SAMPLE {cat}",
                is_sample=True,
                embedding_vector=vector_to_bytes(vec),
            )
            db.session.add(tm)

        db.session.commit()
        yield app
        db.session.remove()
        db.drop_all()


@pytest.fixture
def client(app):
    return app.test_client()


def extract_csrf(html_bytes: bytes) -> str:
    """Parse hidden CSRF token from rendered Flask-WTF HTML."""
    text = html_bytes.decode("utf-8", errors="ignore")
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', text)
    assert m, "CSRF token not found in HTML form"
    return m.group(1)


def login_as(client, email: str, password: str) -> None:
    """Authenticate test client via real /auth/login POST with CSRF."""
    get_resp = client.get("/auth/login")
    token = extract_csrf(get_resp.data)
    post_resp = client.post(
        "/auth/login",
        data={"email": email, "password": password, "csrf_token": token},
        follow_redirects=False,
    )
    assert post_resp.status_code in (302, 200)


def make_synthetic_logo_png_bytes(width: int = 240, height: int = 180) -> bytes:
    """Generate an in-memory high-contrast geometric PNG with clear contour region."""
    im = Image.new("RGB", (width, height), (245, 247, 250))
    d = ImageDraw.Draw(im)
    d.rectangle([50, 35, 190, 145], fill=(34, 211, 238), outline=(18, 26, 51), width=4)
    d.ellipse([85, 60, 155, 120], fill=(109, 63, 224))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()
