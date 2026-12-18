"""Run honest baseline benchmarks on the synthetic sample catalog and record real numbers."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from app import create_app
from app.models import Trademark
from app.services.pipeline_service import resolve_trademark_image_path
from evaluation.eval_detection import evaluate_detection
from evaluation.eval_retrieval import compute_retrieval_metrics, save_retrieval_report
from evaluation.eval_robustness import run_robustness_suite


def main() -> None:
    app = create_app("development")
    with app.app_context():
        t0 = time.perf_counter()
        trademarks = Trademark.query.order_by(Trademark.id.asc()).all()
        app_root = Path(app.root_path).parent

        gallery: list[tuple[int, str, np.ndarray]] = []
        emb_bytes_total = 0
        for tm in trademarks:
            p = resolve_trademark_image_path(tm, app_root)
            if p is None:
                continue
            rgb = np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
            gallery.append((tm.id, tm.brand_name, rgb))
            if tm.embedding_vector:
                emb_bytes_total += len(tm.embedding_vector)

        # Evaluate Stage A detection honestly (no fabricated mAP if weights absent)
        det_report = evaluate_detection(
            Path(app.config.get("YOLO_WEIGHTS_PATH", "data/weights/yolov8_logo.pt")),
            Path("data/yolo_logo/logo_dataset.yaml"),
            out_json=Path("data/artifacts/detection_metrics.json"),
        )

        # Evaluate Stage B retrieval using perturbed queries (disjoint transforms of sample marks)
        # Note: clearly labelled SYNTHETIC_GALLERY_SELF_QUERY in artifact
        robustness = run_robustness_suite(
            gallery,
            use_pretrained=False,
            out_path=Path("data/artifacts/robustness_metrics.json"),
        )

        # Overall retrieval metrics using a realistic mild-transform query set (JPEG q75 + 15deg rot)
        from evaluation.eval_robustness import TRANSFORMS

        eval_queries = []
        for _, brand, img in gallery:
            eval_queries.append((brand, TRANSFORMS["duplicate_jpeg_q75"](img)))
            eval_queries.append((brand, TRANSFORMS["rotate_15deg"](img)))

        retrieval = compute_retrieval_metrics(gallery, eval_queries, use_pretrained=False)
        retrieval["benchmark_scope"] = "SYNTHETIC_SAMPLE_GALLERY_PERTURBED_QUERIES"
        retrieval["embedding_index_bytes"] = emb_bytes_total
        save_retrieval_report(retrieval, Path("data/artifacts/retrieval_metrics.json"))

        summary = {
            "generated_at": datetime.now(UTC).isoformat(),
            "benchmark_wall_s": round(time.perf_counter() - t0, 3),
            "detection": det_report,
            "retrieval": retrieval,
            "robustness": robustness,
        }
        docs_out = Path("docs/BENCHMARK_RESULTS.json")
        docs_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
