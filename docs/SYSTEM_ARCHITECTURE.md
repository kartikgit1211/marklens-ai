# MARKLENS AI — System Architecture

## 1. Architectural Principles
- **Strict Separation of Concerns:** All ML/CV inference, embedding extraction, OCR, similarity scoring, and vector search live inside `ai/` with **zero Flask imports**. Flask blueprints (`app/routes/`) remain thin controllers delegating to `app/services/` and `ai/`.
- **Two-Stage Detection & Retrieval:** Stage A (`YOLOv8`) localizes logo regions as a single class (`"logo"`), rather than attempting 1,000+ brand classes inside an object detector. Stage B extracts visual embeddings (`CLIP` or `DINOv2`) and queries a precomputed vector index (`FAISS` / NumPy cosine fallback) for nearest-neighbor brand identification and top-5 trademark similarity ranking.
- **Lazy, Cached Model Loading:** Heavy models (YOLO weights, image encoder, EasyOCR reader, FAISS index) load once per worker via lazy singleton caches—never per HTTP request.
- **Backend-Only Scoring & Authorization:** Frontend JS handles upload previews, canvas bounding-box rendering, blend-slider visualization, and Chart.js charts. All scoring, thresholds, Nice-class overlaps, and ownership checks execute server-side.

---

## 2. System & Module Diagram

```mermaid
flowchart LR
    Client["Browser UI (Bootstrap 5, Canvas, Chart.js)"] -->|"HTTPS + CSRF + Session"| Flask["Flask App Factory (Login, Limiter, CSRFProtect)"]
    Flask --> Routes["Thin Blueprints: auth / analysis / trademarks / admin"]
    Routes --> Services["app/services/: upload_guard, analysis_pipeline, similarity_service, pdf_service, audit_service"]
    Services --> AI["ai/ (Pure Python, No Flask Imports)"]

    subgraph AI_Modules["ai/ Pipeline Modules"]
        Det["ai/detection/: YOLOv8 1-class 'logo' detector"]
        Emb["ai/embeddings/: CLIP / DINOv2 encoder + FAISS index"]
        OCR["ai/ocr/: EasyOCR / Tesseract fallback + rapidfuzz + Metaphone"]
        Sim["ai/similarity/: Nice-class lookup (1-45) + composite scorer"]
    end

    Det --> Emb
    Det --> OCR
    Emb --> Sim
    OCR --> Sim

    Services --> DB[("SQLite / MySQL via SQLAlchemy ORM")]
    Services --> Storage["instance/uploads/ & instance/crops/ (Private, EXIF-stripped)"]
    Services --> PDF["ReportLab PDF Generator"]
```

---

## 3. Repository Structure

```text
marklens-ai/
├── app/
│   ├── __init__.py                 # Flask application factory & error handlers
│   ├── extensions.py               # SQLAlchemy, Migrate, LoginManager, CSRF, Limiter
│   ├── models/                     # users, trademarks, uploads, detections, similarity, history, audit
│   ├── routes/                     # thin blueprints (auth, main, upload/results, trademarks, admin)
│   ├── services/                   # orchestration, upload sanitization, audit, PDF report builder
│   ├── templates/                  # Dark-theme Jinja2 templates (Space Grotesk + Inter)
│   └── static/                     # tokens.css, main.css, canvas bbox viewer, blend slider
├── ai/
│   ├── detection/                  # YOLOv8 single-class logo detector + demo/untrained fallback
│   ├── embeddings/                 # CLIP/DINOv2 feature extractor & FAISS vector index
│   ├── ocr/                        # EasyOCR (+ Tesseract fallback), rapidfuzz, phonetic matching
│   ├── similarity/                 # Nice-class lookup (1-45) & weighted composite similarity
│   └── scoring/                    # Band classification (Low <40%, Moderate 40-70%, High >70%)
├── training/                       # Reproducible YOLOv8 training & brand-split scripts
├── evaluation/                     # Detection mAP, retrieval Recall@k/mAP, robustness benchmarks
├── scripts/                        # Synthetic trademark seeder, index builder, dataset prep
├── data/                           # Git-ignored datasets & downloaded weights
├── docs/                           # Architecture, AI pipeline, datasets, DB, eval, testing, roadmap
├── tests/                          # pytest unit, integration, security, and evaluation suites
├── config.py                       # Dev / Test / Prod configs + configurable similarity weights
├── requirements.txt                # Pinned Python 3.11+ dependencies
├── .env.example                    # Environment variable template (never commit .env)
├── Dockerfile
├── README.md
└── PROJECT_STATUS.md
```
