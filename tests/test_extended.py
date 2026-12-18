"""Evaluation & robustness metric helper tests (no fabricated metrics)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from evaluation.eval_detection import evaluate_detection
from evaluation.eval_retrieval import compute_retrieval_metrics
from evaluation.eval_robustness import run_robustness_suite


def test_eval_detection_reports_honest_missing_weights(tmp_path: Path):
    out_json = tmp_path / "det_metrics.json"
    res = evaluate_detection(
        weights_path=tmp_path / "missing_yolo.pt",
        data_yaml=tmp_path / "missing.yaml",
        out_json=out_json,
    )
    assert res["status"] == "model_not_trained"
    assert res["mAP50"] is None
    assert out_json.is_file()


def test_retrieval_and_robustness_metrics_real_computation(tmp_path: Path):
    rng = np.random.default_rng(42)
    gallery = [
        (i, f"Brand{i}", rng.integers(0, 255, (96, 96, 3), dtype=np.uint8))
        for i in range(1, 5)
    ]
    queries = [(b, im.copy()) for _, b, im in gallery]

    metrics = compute_retrieval_metrics(gallery, queries, use_pretrained=False)
    assert metrics["recall_at_1"] == 1.0
    assert metrics["recall_at_5"] == 1.0
    assert metrics["mAP"] == 1.0

    rob_out = tmp_path / "rob.json"
    rob = run_robustness_suite(gallery, use_pretrained=False, out_path=rob_out)
    assert "duplicate_jpeg_q75" in rob
    assert "rotate_45deg" in rob
    assert rob_out.is_file()
