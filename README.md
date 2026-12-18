# MARKLENS AI — Trademark Detection & Similarity Analysis System

A two-stage computer vision and multi-signal similarity screening platform built with Flask, YOLOv8, CLIP visual embeddings, EasyOCR/Tesseract text matching, and WIPO Nice Classification (classes 1–45).

> **Academic & Non-Legal Notice:** This project is a final-year CS/IT engineering academic demonstration. Similarity scores are **technical indicators only — NOT legal infringement determinations or legal advice**.
>
> **YOLOv8 Licensing Notice:** Stage A object localisation integrates `ultralytics` (YOLOv8), which is distributed under the **AGPL-3.0** license (or commercial license from Ultralytics). See `docs/DATASETS.md` and `docs/SYSTEM_ARCHITECTURE.md` for dataset and third-party notices.

---

## Architecture Overview

1. **Stage A — Logo Localisation (`ai/detection/detector.py`)**
   - Uses a single-class `"logo"` YOLOv8 detector when trained weights are present (`data/weights/yolov8_logo.pt`).
   - When trained weights are not available, switches automatically to an explicit **DEMO MODE** deterministic OpenCV contour fallback and renders persistent **Demo mode** warnings across the UI and PDF reports.
2. **Stage B — Multi-Signal Retrieval & Similarity (`ai/embeddings/`, `ai/ocr/`, `ai/scoring/`)**
   - **Visual similarity (55% default weight):** 512-D L2-normalized CLIP (`openai/clip-vit-base-patch32`) image embeddings (or deterministic offline visual descriptors when offline), searched via FAISS cosine similarity on Linux/macOS and exact NumPy dot-product on Windows.
   - **Text similarity (30% default weight):** EasyOCR (with Tesseract fallback) + `rapidfuzz` fuzzy token ratio + `jellyfish` Metaphone phonetic matching.
   - **Class overlap (15% default weight):** WIPO Nice Classification (1–45) Jaccard overlap against category-mapped registered marks.
   - **Similarity Bands:** `< 40%` **Low** (green), `40% – 70%` **Moderate** (amber), `> 70%` **High** (red) — rendered with text pills and percentages.
3. **Security & Isolation (`app/routes/`, `app/services/upload_guard.py`)**
   - Argon2id password hashing, Flask-WTF CSRF protection, Flask-Limiter rate limits, strict per-user ownership isolation on uploads/crops/PDFs, magic-byte validation + Pillow re-encoding with EXIF stripping, private `instance/` file storage, and immutable `audit_log` entries.

---

## Clean-Checkout Quick Start

```powershell
# 1. Clone and enter repository
git clone https://github.com/kartikgit1211/marklens-ai.git
cd marklens-ai

# 2. Create and activate Python 3.11+ virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Copy environment configuration
Copy-Item .env.example .env

# 5. Initialize SQLite database migrations and seed SAMPLE trademarks + demo users
$env:FLASK_APP = "run.py"
flask db upgrade
python -m scripts.seed_trademarks

# 6. Run tests and linter
ruff check .
pytest -v

# 7. Launch development server
python run.py
```

Open `http://127.0.0.1:5000` in your browser.

### Seeded Demo Accounts (Local / Academic Demo Only)
- **Standard User:** `demo.user@marklens.ai` / `DemoUser123!`
- **Administrator:** `demo.admin@marklens.ai` / `DemoAdmin123!`

All seeded trademark records (`SAMPLE-TM-0001` through `SAMPLE-TM-0010`) use synthetic geometric placeholder shapes (`is_sample=True`) and synthetic registration numbers.

---

## Docker Setup

```bash
docker build -t marklens-ai .
docker run -p 5000:5000 -e SECRET_KEY=change-me -e DATABASE_URL=sqlite:////app/instance/marklens.db marklens-ai
```

---

## Key Environment Variables (`.env.example`)

| Variable | Purpose | Default |
|---|---|---|
| `FLASK_ENV` | `development`, `testing`, or `production` | `development` |
| `SECRET_KEY` | Flask session & CSRF signing key | dev fallback (required in prod) |
| `DATABASE_URL` | Optional SQLAlchemy DB connection URI (defaults to `instance/marklens.db`) | SQLite in `instance/` |
| `YOLO_WEIGHTS_PATH` | Path to trained 1-class logo detector `.pt` file | `data/weights/yolov8_logo.pt` |
| `USE_PRETRAINED_ENCODER` | `1` for CLIP ViT-B/32, `0` for deterministic offline descriptor | `1` |
| `EMBEDDING_ENCODER_MODE` | Stage B encoder selector (`baseline` default or `fine_tuned` Phase 8A) | `baseline` |
| `SIAMESE_WEIGHTS_PATH` | Checkpoint path for Phase 8A Triplet-trained Siamese encoder | `data/weights/siamese_triplet.pt` |
| `USE_EASYOCR` | `1` to enable EasyOCR + Tesseract fallback | `1` |
| `SIMILARITY_WEIGHT_VISUAL` | Weight for embedding cosine similarity | `0.55` |
| `SIMILARITY_WEIGHT_TEXT` | Weight for fuzzy + phonetic OCR similarity | `0.30` |
| `SIMILARITY_WEIGHT_CLASS` | Weight for Nice-class overlap | `0.15` |

---

## Reproducing Benchmarks & Phase 8A Experiment

```powershell
# Baseline retrieval & robustness benchmark (writes docs/BENCHMARK_RESULTS.json)
python -m scripts.run_benchmarks

# Phase 8A: Triplet-loss Siamese training + baseline vs. fine-tuned comparison
python -m training.train_contrastive --epochs 22 --seed 42
python -m evaluation.eval_contrastive

# Rebuild cached trademark vectors + FAISS/NumPy index after switching encoder mode
python -m scripts.build_index --encoder-mode fine_tuned
# Phase 8B: Live webcam end-to-end latency benchmark (writes docs/WEBCAM_BENCHMARK_RESULTS.json)
python -m evaluation.eval_webcam --frames 20

# Phase 8C: Multilingual Devanagari/Latin OCR benchmark (writes docs/OCR_MULTILINGUAL_RESULTS.json)
python -m evaluation.eval_multilingual_ocr
```

---

## Documentation Index

- `docs/SYSTEM_ARCHITECTURE.md` — Architecture & clean module separation
- `docs/AI_PIPELINE.md` — Two-stage pipeline, weights, thresholding, DEMO MODE
- `docs/DATASETS.md` — Public dataset licensing ledger (`verify before use`)
- `docs/DATABASE_DESIGN.md` — Schema & ER diagram
- `docs/EVALUATION_PLAN.md`, `docs/BENCHMARK_RESULTS.json`, `docs/CONTRASTIVE_EXPERIMENT_RESULTS.json`, `docs/WEBCAM_BENCHMARK_RESULTS.json` & `docs/OCR_MULTILINGUAL_RESULTS.json` — Real measured metrics
- `docs/TESTING_STRATEGY.md` — Test categories & CI checks
- `docs/PROJECT_REPORT.md` — Complete academic project report, diagrams & 30 Viva Q&As
