"""Stage A held-out detection evaluation (mAP@0.5, mAP@0.5:0.95, and CPU latency)."""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def evaluate_detection(
    weights_path: Path,
    data_yaml: Path,
    out_json: Path = Path("data/artifacts/detection_metrics.json"),
) -> dict:
    """Evaluate trained YOLOv8 logo detector on held-out test split."""
    if not weights_path.is_file():
        payload = {
            "status": "model_not_trained",
            "message": f"Weights '{weights_path}' not found; running in DEMO MODE without fabricated mAP.",
            "mAP50": None,
            "mAP50_95": None,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    metrics = model.val(data=str(data_yaml), split="test", verbose=False)

    # Measure real CPU inference latency on synthetic dummy frame
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    for _ in range(5):
        model.predict(dummy, verbose=False)
    avg_ms = round(((time.perf_counter() - t0) / 5.0) * 1000.0, 2)

    payload = {
        "status": "evaluated",
        "evaluated_at": datetime.now(UTC).isoformat(),
        "weights": str(weights_path),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "cpu_inference_ms": avg_ms,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 1-class logo detector.")
    parser.add_argument("--weights", type=Path, default=Path("data/weights/yolov8_logo.pt"))
    parser.add_argument("--data-yaml", type=Path, default=Path("data/yolo_logo/logo_dataset.yaml"))
    parser.add_argument("--out", type=Path, default=Path("data/artifacts/detection_metrics.json"))
    args = parser.parse_args()
    print(json.dumps(evaluate_detection(args.weights, args.data_yaml, args.out), indent=2))


if __name__ == "__main__":
    main()
