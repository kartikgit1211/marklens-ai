"""Generate synthetic geometric placeholder logos and seed SAMPLE trademarks + demo users."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from PIL import Image, ImageDraw

from ai.embeddings.encoder import encode_logo_image, vector_to_bytes
from app import create_app
from app.extensions import db
from app.models import Trademark, User

SAMPLE_BRANDS = [
    ("ApexVolt", "Electronics", "9,11", "SAMPLE-TM-0001", "Sample Electronics Corp", "Consumer audio and smart power adapters", (34, 211, 238), "triangle"),
    ("VerdantLeaf", "Food and beverages", "29,30,32", "SAMPLE-TM-0002", "Sample Foods Pvt Ltd", "Organic beverages, teas, and snacks", (74, 222, 128), "circle"),
    ("NovaStride", "Clothing", "25", "SAMPLE-TM-0003", "Sample Apparel Mills", "Athletic footwear and casual clothing", (139, 92, 246), "diamond"),
    ("KwikPulse", "Technology", "9,42", "SAMPLE-TM-0004", "Sample Cloud Systems", "Developer analytics software and APIs", (236, 72, 153), "hex"),
    ("TerraDrive", "Automobile", "12,37", "SAMPLE-TM-0005", "Sample Mobility Ltd", "Electric scooters and vehicle servicing", (250, 204, 21), "square"),
    ("VitalShield", "Healthcare", "5,10,44", "SAMPLE-TM-0006", "Sample MedTech Labs", "Diagnostic kits and clinic monitoring tools", (248, 113, 113), "cross"),
    ("AeroPeak", "Sports", "25,28,41", "SAMPLE-TM-0007", "Sample Athletics Co", "Sporting goods and fitness training equipment", (14, 116, 144), "star"),
    ("QuickByte", "Technology", "9,42", "SAMPLE-TM-0008", "Sample Software Studio", "Edge AI tools and mobile apps", (109, 63, 224), "bars"),
    ("SunHarvest", "Food and beverages", "29,30", "SAMPLE-TM-0009", "Sample Agro Ventures", "Cold-pressed oils and grain products", (180, 83, 9), "ring"),
    ("LumenGear", "Electronics", "9", "SAMPLE-TM-0010", "Sample Optics Inc", "Smart cameras and wearable displays", (244, 114, 182), "lens"),
]


def _draw_placeholder_logo(out_path: Path, brand: str, color: tuple[int, int, int], shape_kind: str) -> None:
    """Create a clean 256x256 geometric placeholder logo (no real brand logos used)."""
    img = Image.new("RGB", (256, 256), (18, 26, 51))
    draw = ImageDraw.Draw(img)
    cx, cy = 128, 108

    if shape_kind == "triangle":
        draw.polygon([(cx, 38), (58, 170), (198, 170)], fill=color)
    elif shape_kind == "circle":
        draw.ellipse([58, 38, 198, 178], fill=color)
    elif shape_kind == "diamond":
        draw.polygon([(cx, 34), (198, cy), (cx, 182), (58, cy)], fill=color)
    elif shape_kind == "hex":
        draw.polygon([(88, 42), (168, 42), (204, cy), (168, 174), (88, 174), (52, cy)], fill=color)
    elif shape_kind == "square":
        draw.rounded_rectangle([62, 42, 194, 174], radius=24, fill=color)
    elif shape_kind == "cross":
        draw.rectangle([106, 40, 150, 176], fill=color)
        draw.rectangle([60, 86, 196, 130], fill=color)
    elif shape_kind == "star":
        draw.polygon([(cx, 34), (152, 92), (206, 92), (162, 128), (180, 180), (cx, 148), (76, 180), (94, 128), (50, 92), (104, 92)], fill=color)
    elif shape_kind == "bars":
        draw.rectangle([64, 54, 94, 168], fill=color)
        draw.rectangle([112, 38, 142, 168], fill=color)
        draw.rectangle([160, 74, 190, 168], fill=color)
    elif shape_kind == "ring":
        draw.ellipse([56, 36, 200, 180], outline=color, width=22)
    else:
        draw.ellipse([56, 36, 200, 180], outline=color, width=14)
        draw.ellipse([96, 76, 160, 140], fill=color)

    draw.text((54, 205), brand.upper(), fill=(230, 234, 245))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")


def seed_sample_data(use_pretrained_encoder: bool = False) -> dict[str, int]:
    """Seed synthetic SAMPLE trademarks and demo USER/ADMIN accounts."""
    created_tm = 0

    for idx, (brand, cat, nice, reg_no, owner, goods, color, shape) in enumerate(SAMPLE_BRANDS, start=1):
        img_rel = f"sample_logos/sample_{idx:02d}.png"
        img_full = Path("app/static") / img_rel
        if not img_full.exists():
            _draw_placeholder_logo(img_full, brand, color, shape)

        existing = Trademark.query.filter_by(registration_number=reg_no).first()
        if existing is None:
            import numpy as np

            rgb = np.asarray(Image.open(img_full).convert("RGB"), dtype=np.uint8)
            vec, _ = encode_logo_image(rgb, use_pretrained=use_pretrained_encoder)
            tm = Trademark(
                brand_name=brand,
                image_path=img_rel,
                registration_number=reg_no,
                owner=owner,
                category=cat,
                nice_classes=nice,
                status="SAMPLE",
                registration_date=date(2024, 1, min(28, idx)),
                goods_services=f"SYNTHETIC SAMPLE RECORD: {goods}",
                is_sample=True,
                embedding_vector=vector_to_bytes(vec),
            )
            db.session.add(tm)
            created_tm += 1

    if User.query.filter_by(email="demo.user@marklens.local").first() is None:
        u = User(email="demo.user@marklens.local", full_name="Demo Analyst", role="USER")
        u.set_password("DemoUser123!")
        db.session.add(u)

    if User.query.filter_by(email="demo.admin@marklens.local").first() is None:
        a = User(email="demo.admin@marklens.local", full_name="Demo Admin", role="ADMIN")
        a.set_password("DemoAdmin123!")
        db.session.add(a)

    db.session.commit()
    return {"trademarks_created": created_tm}


if __name__ == "__main__":
    app = create_app()
    with app.app_context():
        res = seed_sample_data(use_pretrained_encoder=bool(app.config.get("USE_PRETRAINED_ENCODER", False)))
        print("Seed result:", res)
