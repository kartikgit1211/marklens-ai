"""Phase 8B: Measure real end-to-end /webcam/detect latency and achievable FPS on local CPU."""

from __future__ import annotations

import argparse
import io
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app import create_app


def _make_sample_webcam_jpeg() -> bytes:
    im = Image.new("RGB", (640, 480), (240, 244, 248))
    d = ImageDraw.Draw(im)
    d.rectangle([180, 120, 460, 360], fill=(34, 211, 238), outline=(18, 26, 51), width=5)
    d.ellipse([260, 180, 380, 300], fill=(109, 63, 224))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def measure_webcam_latency(num_frames: int = 20, out_path: Path = Path("docs/WEBCAM_BENCHMARK_RESULTS.json")) -> dict:
    """Measure end-to-end HTTP + Stage A + Stage B latency for 640x480 webcam JPEG frames."""
    app = create_app("development")
    app.config["WEBCAM_RATE_LIMIT"] = "600 per minute"
    client = app.test_client()

    # Authenticate using seeded demo analyst
    login_page = client.get("/auth/login")
    m = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', login_page.data.decode("utf-8"))
    csrf = m.group(1) if m else ""
    resp = client.post(
        "/auth/login",
        data={"email": "demo.user@marklens.ai", "password": "DemoUser123!", "csrf_token": csrf},
        follow_redirects=False,
    )
    assert resp.status_code in (302, 200), "Failed to authenticate demo.user@marklens.ai for benchmark"

    page = client.get("/webcam/")
    m2 = re.search(r'id="webcamCsrfToken"\s+value="([^"]+)"', page.data.decode("utf-8"))
    cam_csrf = m2.group(1) if m2 else csrf

    jpeg_bytes = _make_sample_webcam_jpeg()

    # Warm-up frame (loads cached index into memory)
    client.post(
        "/webcam/detect",
        headers={"X-CSRFToken": cam_csrf},
        data={"frame": (io.BytesIO(jpeg_bytes), "warmup.jpg")},
        content_type="multipart/form-data",
    )

    e2e_latencies_ms: list[float] = []
    server_latencies_ms: list[float] = []
    for _ in range(num_frames):
        t0 = time.perf_counter()
        r = client.post(
            "/webcam/detect",
            headers={"X-CSRFToken": cam_csrf},
            data={"frame": (io.BytesIO(jpeg_bytes), "frame.jpg")},
            content_type="multipart/form-data",
        )
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        assert r.status_code == 200, f"Unexpected status {r.status_code}: {r.data}"
        payload = r.get_json()
        e2e_latencies_ms.append(e2e_ms)
        server_latencies_ms.append(float(payload["inference_ms"]))

    mean_e2e = float(np.mean(e2e_latencies_ms))
    p95_e2e = float(np.percentile(e2e_latencies_ms, 95))
    mean_srv = float(np.mean(server_latencies_ms))
    achievable_fps = round(1000.0 / max(mean_e2e, 1e-6), 2)

    summary = {
        "evaluated_at": datetime.now(UTC).isoformat(),
        "frames_measured": num_frames,
        "frame_resolution": "640x480",
        "frame_bytes": len(jpeg_bytes),
        "encoder_mode": app.config.get("EMBEDDING_ENCODER_MODE", "baseline"),
        "demo_mode": True,
        "mean_e2e_ms": round(mean_e2e, 2),
        "p95_e2e_ms": round(p95_e2e, 2),
        "min_e2e_ms": round(float(np.min(e2e_latencies_ms)), 2),
        "max_e2e_ms": round(float(np.max(e2e_latencies_ms)), 2),
        "mean_server_inference_ms": round(mean_srv, 2),
        "achievable_max_fps": achievable_fps,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 8B live webcam latency.")
    parser.add_argument("--frames", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(measure_webcam_latency(num_frames=args.frames), indent=2))


if __name__ == "__main__":
    main()
