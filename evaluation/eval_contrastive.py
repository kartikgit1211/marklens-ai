"""Phase 8A evaluation: compare Baseline vs Fine-Tuned Siamese encoder on the exact same held-out set."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from app import create_app
from app.models import Trademark
from app.services.pipeline_service import resolve_trademark_image_path
from evaluation.eval_retrieval import compute_retrieval_metrics
from evaluation.eval_robustness import TRANSFORMS


def _run_suite_for_mode(
    gallery: list[tuple[int, str, np.ndarray]],
    eval_queries: list[tuple[str, np.ndarray]],
    encoder_mode: str,
    siamese_weights: Path,
) -> dict:
    overall = compute_retrieval_metrics(
        gallery,
        eval_queries,
        use_pretrained=False,
        encoder_mode=encoder_mode,
        siamese_weights_path=siamese_weights,
    )
    per_transform = {}
    for name, fn in TRANSFORMS.items():
        t_queries = [(brand, fn(img)) for _, brand, img in gallery]
        m = compute_retrieval_metrics(
            gallery,
            t_queries,
            use_pretrained=False,
            encoder_mode=encoder_mode,
            siamese_weights_path=siamese_weights,
        )
        per_transform[name] = {
            "recall_at_1": m["recall_at_1"],
            "recall_at_5": m["recall_at_5"],
            "mAP": m["mAP"],
            "mean_query_ms": m["mean_query_ms"],
        }
    return {"overall": overall, "per_transform": per_transform}


def run_contrastive_comparison(
    siamese_weights: Path = Path("data/weights/siamese_triplet.pt"),
    out_json: Path = Path("docs/CONTRASTIVE_EXPERIMENT_RESULTS.json"),
) -> dict:
    """Evaluate baseline vs fine-tuned on the exact same 10-brand held-out catalog & queries."""
    if not siamese_weights.is_file():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint '{siamese_weights}' not found. Run 'python -m training.train_contrastive' first."
        )

    app = create_app("development")
    with app.app_context():
        trademarks = Trademark.query.order_by(Trademark.id.asc()).all()
        app_root = Path(app.root_path).parent
        gallery: list[tuple[int, str, np.ndarray]] = []
        for tm in trademarks:
            p = resolve_trademark_image_path(tm, app_root)
            if p is None:
                continue
            gallery.append((tm.id, tm.brand_name, np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)))

    # Identical held-out query set as scripts/run_benchmarks.py (JPEG q75 + 15deg rotation)
    eval_queries: list[tuple[str, np.ndarray]] = []
    for _, brand, img in gallery:
        eval_queries.append((brand, TRANSFORMS["duplicate_jpeg_q75"](img)))
        eval_queries.append((brand, TRANSFORMS["rotate_15deg"](img)))

    baseline_res = _run_suite_for_mode(gallery, eval_queries, "baseline", siamese_weights)
    finetuned_res = _run_suite_for_mode(gallery, eval_queries, "fine_tuned", siamese_weights)

    b_ov = baseline_res["overall"]
    f_ov = finetuned_res["overall"]
    deltas = {
        "recall_at_1_delta": round(f_ov["recall_at_1"] - b_ov["recall_at_1"], 4),
        "recall_at_5_delta": round(f_ov["recall_at_5"] - b_ov["recall_at_5"], 4),
        "recall_at_10_delta": round(f_ov["recall_at_10"] - b_ov["recall_at_10"], 4),
        "mAP_delta": round(f_ov["mAP"] - b_ov["mAP"], 4),
        "mean_query_ms_delta": round(f_ov["mean_query_ms"] - b_ov["mean_query_ms"], 2),
    }

    payload = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "held_out_gallery_size": len(gallery),
        "held_out_query_count": len(eval_queries),
        "baseline": baseline_res,
        "fine_tuned": finetuned_res,
        "deltas_finetuned_minus_baseline": deltas,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path("data/artifacts/contrastive_comparison.json").parent.mkdir(parents=True, exist_ok=True)
    Path("data/artifacts/contrastive_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline vs Phase 8A fine-tuned encoder.")
    parser.add_argument("--weights", type=Path, default=Path("data/weights/siamese_triplet.pt"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/CONTRASTIVE_EXPERIMENT_RESULTS.json")
    )
    args = parser.parse_args()
    res = run_contrastive_comparison(args.weights, args.out)
    print(json.dumps({"baseline": res["baseline"]["overall"], "fine_tuned": res["fine_tuned"]["overall"], "deltas": res["deltas_finetuned_minus_baseline"]}, indent=2))


if __name__ == "__main__":
    main()
