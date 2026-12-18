"""Stage B embedding retrieval evaluation: Recall@1, Recall@5, Recall@10, and mAP."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ai.embeddings.encoder import encode_logo_image
from ai.embeddings.index import TrademarkVectorIndex


def compute_retrieval_metrics(
    gallery_items: list[tuple[int, str, np.ndarray]],
    query_items: list[tuple[str, np.ndarray]],
    use_pretrained: bool = False,
    encoder_mode: str = "baseline",
    siamese_weights_path: str | Path = "data/weights/siamese_triplet.pt",
) -> dict:
    """
    Compute Recall@1, Recall@5, Recall@10, mAP, and CPU query latency.

    gallery_items: [(item_id, brand_label, rgb_image), ...]
    query_items: [(brand_label, rgb_image), ...] (must be disjoint from gallery images)
    """
    t0 = time.perf_counter()
    gallery_vecs = []
    id_to_brand: dict[int, str] = {}
    gallery_ids: list[int] = []

    for gid, brand, img in gallery_items:
        vec, encoder_tag = encode_logo_image(
            img,
            use_pretrained=use_pretrained,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights_path,
        )
        gallery_vecs.append(vec)
        gallery_ids.append(gid)
        id_to_brand[gid] = brand

    index = TrademarkVectorIndex(gallery_ids, np.stack(gallery_vecs, axis=0))

    r1, r5, r10 = 0, 0, 0
    aps: list[float] = []
    q_latencies_ms: list[float] = []

    for q_brand, q_img in query_items:
        qt0 = time.perf_counter()
        q_vec, _ = encode_logo_image(
            q_img,
            use_pretrained=use_pretrained,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights_path,
        )
        hits = index.search_top_k(q_vec, k=min(10, len(gallery_ids)))
        q_latencies_ms.append((time.perf_counter() - qt0) * 1000.0)

        ranked_brands = [id_to_brand[tid] for tid, _ in hits]
        if ranked_brands and ranked_brands[0] == q_brand:
            r1 += 1
        if q_brand in ranked_brands[:5]:
            r5 += 1
        if q_brand in ranked_brands[:10]:
            r10 += 1

        # Average precision for this query
        rel_hits = 0
        prec_sum = 0.0
        for rank_idx, b in enumerate(ranked_brands, start=1):
            if b == q_brand:
                rel_hits += 1
                prec_sum += rel_hits / rank_idx
        aps.append(prec_sum / max(rel_hits, 1) if rel_hits > 0 else 0.0)

    n_q = max(len(query_items), 1)
    return {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "encoder": encoder_tag if gallery_items else "none",
        "gallery_size": len(gallery_items),
        "query_count": len(query_items),
        "recall_at_1": round(r1 / n_q, 4),
        "recall_at_5": round(r5 / n_q, 4),
        "recall_at_10": round(r10 / n_q, 4),
        "mAP": round(float(np.mean(aps)) if aps else 0.0, 4),
        "mean_query_ms": round(float(np.mean(q_latencies_ms)) if q_latencies_ms else 0.0, 2),
        "total_eval_s": round(time.perf_counter() - t0, 3),
    }


def save_retrieval_report(report: dict, out_path: Path = Path("data/artifacts/retrieval_metrics.json")) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out_path
