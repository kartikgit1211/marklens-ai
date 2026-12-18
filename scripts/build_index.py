"""Precompute and cache embedding vectors for all trademarks in the database."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ai.embeddings.encoder import encode_logo_image, vector_to_bytes
from app import create_app
from app.extensions import db
from app.models import Trademark


def rebuild_all_trademark_embeddings(use_pretrained: bool = False) -> int:
    """Recompute and persist embedding_vector blobs for every trademark row."""
    updated = 0
    for tm in Trademark.query.all():
        path = Path("app/static") / tm.image_path
        if not path.exists():
            path = Path("instance") / tm.image_path
        if not path.exists():
            continue
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        vec, _ = encode_logo_image(rgb, use_pretrained=use_pretrained)
        tm.embedding_vector = vector_to_bytes(vec)
        updated += 1
    db.session.commit()
    return updated


if __name__ == "__main__":
    app = create_app()
    with app.app_context():
        cnt = rebuild_all_trademark_embeddings(
            use_pretrained=bool(app.config.get("USE_PRETRAINED_ENCODER", False))
        )
        print(f"Rebuilt cached embeddings for {cnt} trademarks.")
