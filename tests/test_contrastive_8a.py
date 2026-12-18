"""Phase 8A tests: brand-disjoint splits, Triplet training checkpoint, encoder switching, and index rebuild."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai.embeddings.encoder import EMBEDDING_DIM, bytes_to_vector, encode_logo_image
from app.models import Trademark
from app.services.pipeline_service import (
    get_or_build_trademark_index,
    invalidate_trademark_index_cache,
)
from scripts.seed_trademarks import SAMPLE_BRANDS
from training.train_contrastive import (
    ContrastiveTrainConfig,
    build_brand_disjoint_splits,
    train_contrastive_encoder,
)


def test_contrastive_split_is_brand_disjoint_and_leakage_free():
    cfg = ContrastiveTrainConfig(num_synthetic_trainval_brands=16, val_brand_count=4, seed=42)
    train_brands, val_brands = build_brand_disjoint_splits(cfg)
    assert len(train_brands) == 12
    assert len(val_brands) == 4

    train_names = {b[1].lower() for b in train_brands}
    val_names = {b[1].lower() for b in val_brands}
    catalog_names = {b[0].lower() for b in SAMPLE_BRANDS}

    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(catalog_names)
    assert val_names.isdisjoint(catalog_names)


def test_triplet_training_smoke_and_selectable_encoder_rebuild(app, tmp_path: Path):
    weights_out = tmp_path / "siamese_smoke.pt"
    cfg = ContrastiveTrainConfig(
        seed=42,
        epochs=2,
        batch_brands=6,
        views_per_brand=3,
        num_synthetic_trainval_brands=10,
        val_brand_count=4,
        weights_out=str(weights_out),
        history_out=str(tmp_path / "history.json"),
        curve_out=str(tmp_path / "curve.png"),
        config_out=str(tmp_path / "cfg.json"),
    )
    summary = train_contrastive_encoder(cfg)
    assert weights_out.is_file()
    assert (tmp_path / "curve.png").is_file()
    assert len(summary["history"]) == 2

    img = np.full((128, 128, 3), 210, dtype=np.uint8)
    base_vec, base_tag = encode_logo_image(
        img, use_pretrained=False, encoder_mode="baseline", siamese_weights_path=weights_out
    )
    fine_vec, fine_tag = encode_logo_image(
        img, use_pretrained=False, encoder_mode="fine_tuned", siamese_weights_path=weights_out
    )
    assert base_vec.shape == (EMBEDDING_DIM,)
    assert fine_vec.shape == (EMBEDDING_DIM,)
    assert base_tag == "descriptor:hsv_sobel_512d"
    assert fine_tag.startswith("siamese_triplet:")
    assert not np.allclose(base_vec, fine_vec)

    # Switching config inside Flask app triggers automatic DB vector & index rebuild
    with app.app_context():
        invalidate_trademark_index_cache()
        app.config["EMBEDDING_ENCODER_MODE"] = "baseline"
        get_or_build_trademark_index()
        tm_before = bytes_to_vector(Trademark.query.first().embedding_vector)

        app.config["EMBEDDING_ENCODER_MODE"] = "fine_tuned"
        app.config["SIAMESE_WEIGHTS_PATH"] = str(weights_out)
        get_or_build_trademark_index()
        tm_after = bytes_to_vector(Trademark.query.first().embedding_vector)

        assert not np.allclose(tm_before, tm_after)
        marker = Path(app.instance_path) / "active_encoder.txt"
        assert marker.is_file()
        assert marker.read_text(encoding="utf-8").startswith("fine_tuned:")
