"""Precompute and cache embedding vectors for all trademarks using the active encoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from ai.embeddings.encoder import encode_logo_image, vector_to_bytes
from app import create_app
from app.extensions import db
from app.models import Trademark
from app.services.pipeline_service import (
    invalidate_trademark_index_cache,
    resolve_trademark_image_path,
)


def rebuild_all_trademark_embeddings(
    use_pretrained: bool = False,
    encoder_mode: str = "baseline",
    siamese_weights_path: str | Path = "data/weights/siamese_triplet.pt",
) -> int:
    """Recompute and persist embedding_vector blobs for every trademark row."""
    app_root = Path.cwd()
    updated = 0
    for tm in Trademark.query.all():
        path = resolve_trademark_image_path(tm, app_root)
        if path is None:
            continue
        rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
        vec, _ = encode_logo_image(
            rgb,
            use_pretrained=use_pretrained,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights_path,
        )
        tm.embedding_vector = vector_to_bytes(vec)
        updated += 1
    db.session.commit()
    invalidate_trademark_index_cache()
    return updated


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rebuild trademark database embeddings & vector index.")
    parser.add_argument(
        "--encoder-mode",
        choices=["baseline", "fine_tuned"],
        default=None,
        help="Override EMBEDDING_ENCODER_MODE from config.",
    )
    args = parser.parse_args()

    app = create_app()
    with app.app_context():
        mode = args.encoder_mode or app.config.get("EMBEDDING_ENCODER_MODE", "baseline")
        weights = app.config.get("SIAMESE_WEIGHTS_PATH", "data/weights/siamese_triplet.pt")
        use_pre = bool(app.config.get("USE_PRETRAINED_ENCODER", False))
        cnt = rebuild_all_trademark_embeddings(
            use_pretrained=use_pre, encoder_mode=mode, siamese_weights_path=weights
        )
        marker = Path(app.instance_path) / "active_encoder.txt"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(f"{mode}:{Path(weights).name if mode == 'fine_tuned' else app.config.get('CLIP_MODEL_NAME')}:{use_pre}", encoding="utf-8")
        print(f"Rebuilt cached embeddings for {cnt} trademarks using encoder_mode={mode}.")
