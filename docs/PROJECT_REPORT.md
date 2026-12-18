# MARKLENS AI — Technical Project Report & Viva Handbook

---

## 1. Abstract

MARKLENS AI is an academic full-stack web platform for automated trademark logo localisation and multi-signal similarity analysis. Rather than formulating trademark matching as a closed-set multi-class classification problem over hundreds of thousands of brand names, the system implements a **two-stage decoupled computer-vision pipeline**: Stage A localises generic `"logo"` regions via a single-class Ultralytics YOLOv8 object detector (with an explicit OpenCV contour **DEMO MODE** fallback when trained weights are absent), and Stage B embeds each cropped region using a 512-dimensional L2-normalised CLIP visual encoder alongside optical character recognition (`EasyOCR` with `pytesseract` fallback), fuzzy/phonetic text matching (`rapidfuzz` and Metaphone), and WIPO Nice Classification (`1`–`45`) overlap scoring. Users upload candidate imagery through a security-hardened Flask application, review colour-plus-label similarity bands (`Low < 40%`, `Moderate 40–70%`, `High > 70%`), inspect an interactive overlay comparison view, and export structured ReportLab PDF reports. All outputs carry explicit disclaimers clarifying that similarity metrics are technical indicators and **not** legal infringement determinations.

---

## 2. Problem Statement

Micro, small, and medium enterprises (MSMEs), designers, and startup founders frequently lack accessible pre-filing screening tools before commissioning brand marks or submitting trademark applications. Traditional keyword-only registry searches miss figurative or stylised marks, while purely visual hash comparisons ignore word-mark phonetics and goods/services class boundaries (WIPO Nice Classification). Conversely, proprietary enterprise watch services are costly and closed-source.

There is a need for an interpretable, reproducible, locally runnable academic platform that:
1. Localises logos inside real-world scenes or product mockups without retraining a classifier per brand.
2. Evaluates visual, textual/phonetic, and Nice-class similarity transparently rather than as an opaque score.
3. Enforces per-user privacy, upload sanitisation, and honest reporting when weights are uncalibrated or absent.

---

## 3. Objectives

1. **Decoupled Two-Stage Pipeline:** Implement Stage A (`ai/detection/detector.py`) and Stage B (`ai/embeddings/`, `ai/ocr/`, `ai/scoring/`) independently of Flask web routing.
2. **Multi-Signal Explainable Ranking:** Compute weighted composite scores combining visual cosine similarity (`0.55`), fuzzy/phonetic OCR similarity (`0.30`), and Nice-class Jaccard overlap (`0.15`), displaying every component separately.
3. **Hardened Web Platform:** Implement Argon2id authentication, role-based access control (`USER` / `ADMIN`), CSRF protection, rate limiting, upload magic-byte + Pillow re-encoding + EXIF stripping, and immutable audit logging.
4. **Comparison, Analytics & Reporting:** Provide Canvas bounding boxes, side-by-side blend slider comparison, Chart.js analytics, Admin catalog CRUD, and ReportLab PDF generation.
5. **Empirical Evaluation & Reproducibility:** Run honest detection checks, retrieval `Recall@1/5/10` + `mAP`, and geometric/photometric robustness experiments without fabricated numbers.

---

## 4. Scope

- **In Scope (Implemented Core + Extended):**
  - Authentication (`USER`, `ADMIN`), private per-user workspace isolation, immutable audit trail.
  - JPG/JPEG/PNG upload sanitisation, EXIF stripping, configurable retention cleanup.
  - Stage A single-class YOLOv8 wrapper + transparent DEMO MODE contour fallback.
  - Stage B 512-D visual retrieval (`FAISS` on Linux / exact NumPy cosine search on Windows), `"Unknown brand"` thresholding (`0.45`), OCR (`EasyOCR` / `Tesseract`), `rapidfuzz` + Metaphone matching, Nice classes (`1`–`45`), near-duplicate perceptual hash (`pHash <= 6`) flagging.
  - Results UI, side-by-side opacity blend slider, PDF export, Chart.js analytics, Admin CRUD, robustness benchmark suite, pytest + Ruff CI, Dockerfile.
- **Out of Scope (Deferred Stretch):** Real-time browser webcam streaming, custom contrastive Siamese fine-tuning, and regional Indian script OCR.

---

## 5. Existing vs. Proposed System

| Aspect | Existing Registry Keyword Search | Closed-Set CNN Logo Classifier | Proposed System (MARKLENS AI) |
|---|---|---|---|
| **Handles multi-logo scenes** | No (text input only) | Weak (requires cropping) | Yes (Stage A bounding boxes) |
| **Adding new trademarks** | DB insert | Requires full model retraining | Compute 512-D vector once (`build_index`) |
| **Text + Phonetic similarity** | Substring / exact match | Ignored | Fuzzy `rapidfuzz` + Metaphone |
| **Goods/Services awareness** | Manual class filter | Ignored | Automatic Nice-class Jaccard overlap |
| **Transparency** | Black-box rank | Softmax probability | Visual + Text + Class bars + Disclaimer |
| **Cost & Reproducibility** | Proprietary / registry dependent | Heavy GPU retraining | Local CPU inference, pinned stack |

---

## 6. Literature Review (Verified References)

1. **Radford, A., et al. (2021).** *Learning Transferable Visual Models From Natural Language Supervision (CLIP).* ICML 2021 / arXiv:2103.00020. Demonstrates strong zero-shot visual representations (`ViT-B/32`) transferable to downstream image retrieval without brand-specific classification heads.
2. **Jocher, G., Chaurasia, A., & Qiu, J. (2023).** *Ultralytics YOLOv8.* AGPL-3.0 open-source object detection architecture used here for single-class (`"logo"`) region proposal.
3. **Johnson, J., Douze, M., & Jégou, H. (2019).** *Billion-scale similarity search with GPUs (FAISS).* IEEE Transactions on Big Data. Exact inner-product (`IndexFlatIP`) over L2-normalised embeddings provides exact cosine nearest-neighbour retrieval.
4. **Philips, L. (1990 / 2000).** *Hanging on the Metaphone* / *The Double Metaphone Search Algorithm.* Phonetic encoding enabling sound-alike trademark screening (`Fonik` vs. `Phonik`).
5. **World Intellectual Property Organization (WIPO).** *Nice Classification (NCL), 12th Edition — Classes 1–45.* International standard partitioning trademarks into 34 goods classes and 11 service classes.
6. *Trademark Benchmark Datasets (to verify exact paper citations prior to dataset download):* `LogoDet-3K` (Wang et al.), `FlickrLogos-32` (Romberg et al.), `OpenLogo` (Su et al.), `Logo-2K+` (Wang et al.), `METU Trademark Dataset` (Tursun et al.) — catalogued with licence status in `docs/DATASETS.md`.

---

## 7. Software Requirements Specification (SRS)

### Functional Requirements
- **FR1:** Users register, sign in, and sign out; self-registration always assigns `USER`.
- **FR2:** Authenticated users upload `.jpg`, `.jpeg`, or `.png` images up to 10 MB with optional category or manual Nice classes.
- **FR3:** Backend executes Stage A detection, crops each bounding box, runs Stage B retrieval, OCR, Nice-class scoring, and persists top-5 matches.
- **FR4:** Users view results with Canvas boxes, component progress bars, similarity band pills, and disclaimer strips.
- **FR5:** Users compare any detected crop against any trademark using an interactive opacity blend slider.
- **FR6:** Users download audit-logged ReportLab PDFs containing annotated images, crops, scores, and disclaimers.
- **FR7:** Administrators add, edit, and delete catalog trademarks (invalidating index cache), manage user active status, and view the audit log.

### Non-Functional Requirements
- **NFR1 (Security):** Argon2id password hashing, Flask-WTF CSRF, Flask-Limiter rate limits, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, private `instance/` file serving with owner-or-admin checks.
- **NFR2 (Honesty):** Persistent `DEMO MODE` banner and `SAMPLE` tags whenever trained YOLOv8 weights (`data/weights/yolov8_logo.pt`) are absent.
- **NFR3 (Modularity):** Zero Flask imports permitted inside `ai/` (enforced by automated test).
- **NFR4 (Accessibility & UX):** WCAG AA dark palette (`#0B1020`, `#121A33`), non-colour similarity labels (`Low`/`Moderate`/`High` + `%`), responsive layout `360px`–`1920px`.

---

## 8. System Architecture

```mermaid
flowchart LR
    U[Browser UI - Bootstrap 5 & Canvas] --> R[Flask Routes - Auth / Main / Trademarks / Analytics / Admin]
    R --> S1[UploadGuard - Magic Bytes & EXIF Strip]
    R --> S2[PipelineService]
    R --> S3[PDFService - ReportLab]
    R --> S4[AuditService]
    S2 --> A1[Stage A: YOLOv8 / Demo Contour Detector]
    S2 --> A2[Stage B: CLIP / Descriptor Encoder + Vector Index]
    S2 --> A3[OCR: EasyOCR / Tesseract + RapidFuzz + Metaphone]
    S2 --> A4[Scorer: Visual + Text + Nice Overlap + pHash]
    R --> DB[(SQLite / SQLAlchemy ORM)]
```

---

## 9. Entity-Relationship (ER) Diagram & Database Design

```mermaid
erDiagram
    USERS ||--o{ UPLOADED_IMAGES : owns
    USERS ||--o{ DETECTION_HISTORY : logs
    USERS ||--o{ AUDIT_LOG : triggers
    UPLOADED_IMAGES ||--o{ DETECTION_RESULTS : contains
    UPLOADED_IMAGES ||--|| DETECTION_HISTORY : summarizes
    DETECTION_RESULTS ||--o{ SIMILARITY_RESULTS : ranks
    TRADEMARKS ||--o{ SIMILARITY_RESULTS : matched_against
```

Tables (`app/models/`): `users`, `trademarks`, `uploaded_images`, `detection_results`, `similarity_results`, `detection_history`, `audit_log`.

---

## 10. Data Flow & Sequence Diagrams

### DFD Level 1 (Analysis Flow)
```mermaid
flowchart TD
    User((User)) -->|JPG/PNG + Category| Guard[Process 1: Validate & Strip EXIF]
    Guard -->|RGB PNG| Store[(instance/uploads)]
    Guard -->|RGB Array| Det[Process 2: Stage A Logo Detector]
    Det -->|Cropped Regions| Emb[Process 3: Encoder & OCR]
    Emb -->|512-D Vector + Text| Rank[Process 4: Vector Search & Nice Scoring]
    TM[(Trademarks DB)] -->|Precomputed Vectors + Classes| Rank
    Rank -->|Top-5 Matches| ResDB[(Detection & Similarity Tables)]
    ResDB -->|JSON/HTML/PDF| User
```

### Sequence Diagram (Upload to PDF)
```mermaid
sequenceDiagram
    actor User
    participant Route as main.py (/upload)
    participant Guard as upload_guard.py
    participant Pipe as pipeline_service.py
    participant AI as ai/ (Detector, Encoder, OCR, Scorer)
    participant DB as SQLAlchemy DB

    User->>Route: POST image + CSRF + Category
    Route->>Guard: validate_and_save_upload()
    Guard-->>Route: SanitizedUpload (EXIF-stripped PNG)
    Route->>Pipe: run_analysis_pipeline()
    Pipe->>AI: detect_logos() -> crops
    loop Each Detected Crop
        Pipe->>AI: extract_logo_text(), encode_logo_image()
        AI-->>Pipe: ocr_text, 512-D L2 vector
        Pipe->>AI: VectorIndex.search_top_k() + score_candidate_matches()
        AI-->>Pipe: Top-5 RankedMatch objects
    end
    Pipe->>DB: Persist DetectionResult, SimilarityResult, DetectionHistory
    Route-->>User: 302 Redirect -> /results/<id>
    User->>Route: GET /reports/<id>/pdf
    Route-->>User: application/pdf binary stream
```

---

## 11. Two-Stage AI Pipeline Details

1. **Stage A (`ai/detection/detector.py`):** If `data/weights/yolov8_logo.pt` exists, runs Ultralytics YOLOv8 predicting single class `"logo"`. Otherwise executes an explicit `DEMO MODE` OpenCV adaptive-threshold + morphological contour region proposal (`is_demo_output=True`), falling back cleanly to the padded full image if no contour exceeds 2% area.
2. **Stage B Visual (`ai/embeddings/encoder.py` & `index.py`):** Uses `openai/clip-vit-base-patch32` (when `USE_PRETRAINED_ENCODER=1` and weights are cached/available) or a deterministic 512-D spatial-color-Sobel descriptor (`descriptor:hsv_sobel_512d`). `TrademarkVectorIndex` uses `faiss.IndexFlatIP` on Linux/macOS and normalized matrix multiplication on Windows to avoid OpenMP/torch DLL collisions. Queries scoring below `BRAND_ID_THRESHOLD = 0.45` return `"Unknown brand"`.
3. **Text & Phonetic (`ai/ocr/text_matcher.py`):** Uses EasyOCR (or `pytesseract` fallback) to read stylized characters inside each crop, then scores `0.65 * fuzz.token_set_ratio + 0.35 * metaphone_similarity`.
4. **Composite Score (`ai/scoring/scorer.py`):** Re-normalises active signal weights (`0.55` visual, `0.30` text when OCR non-empty, `0.15` Nice-class Jaccard overlap when category/classes provided), computes `imagehash.phash` Hamming distance (`<= 6` flags `is_duplicate_flag=True`), and maps final scores to `Low (< 40%)`, `Moderate (40-70%)`, and `High (> 70%)`.

---

## 12. Empirical Evaluation Results & Performance Notes

*Measured locally on CPU (12 cores, no NVIDIA GPU) via `python -m scripts.run_benchmarks`, persisted in `docs/BENCHMARK_RESULTS.json` (`2026-12-18T09:12:03Z`, total wall time `2.776 s`).*

### 12.1 Stage A — Object Detection Status
- **Status:** `model_not_trained` (`data/weights/yolov8_logo.pt` not present locally; no NVIDIA GPU available to train on a public logo dataset locally).
- **Reported Metrics:** `mAP@0.5 = null`, `mAP@0.5:0.95 = null` (never fabricated). Runtime transparently operates in **DEMO MODE (contour fallback)**.

### 12.2 Stage B — Retrieval Benchmark (Offline Synthetic Gallery + Perturbed Queries)
- **Scope (`benchmark_scope`):** `SYNTHETIC_SAMPLE_GALLERY_PERTURBED_QUERIES` (`gallery_size = 10` SAMPLE geometric marks, `query_count = 20` perturbed queries combining JPEG q75 re-encoding and `15°` rotation).
- **Encoder Measured:** `descriptor:hsv_sobel_512d` (`512-D float32`, index size `20,480` bytes for 10 trademarks).
- **Recall@1:** `0.50` (`50.0%`) | **Recall@5:** `0.65` (`65.0%`) | **Recall@10:** `1.00` (`100.0%`) | **mAP:** `0.6144`
- **Mean CPU Query Latency:** `12.85 ms` (`total_eval_s = 0.375 s`)

### 12.3 Phase 7 — Robustness Suite (Per-Transformation Metrics, `descriptor:hsv_sobel_512d`)

| Perturbation | Recall@1 | Recall@5 | mAP | Mean Query Time (ms) |
|---|---|---|---|---|
| `duplicate_jpeg_q75` | `0.90` | `1.00` | `0.9500` | `13.37` |
| `gaussian_blur_5x5` | `0.90` | `1.00` | `0.9500` | `13.05` |
| `gaussian_blur_11x11` | `0.90` | `1.00` | `0.9500` | `12.80` |
| `color_hue_shift` | `0.90` | `1.00` | `0.9500` | `12.10` |
| `partial_crop_70pct` | `0.80` | `1.00` | `0.8833` | `14.01` |
| `partial_crop_50pct` | `0.60` | `1.00` | `0.7583` | `11.77` |
| `rotate_15deg` | `0.10` | `0.30` | `0.2788` | `14.78` |
| `rotate_45deg` | `0.10` | `0.30` | `0.2869` | `13.39` |

**Failure Insight:** The lightweight 512-D spatial-luminance + Sobel-angle fallback descriptor is strongly resilient to JPEG compression, heavy blur, and color shift (`90%` R@1 / `100%` R@5), degrades moderately on `50%` central crop (`60%` R@1), and degrades sharply under out-of-plane rotation (`10%` R@1 at `15°`/`45°`) because spatial grid patches and quantized gradient angles are not rotation-invariant. Enabling pretrained `CLIP ViT-B/32` (`USE_PRETRAINED_ENCODER=1`) mitigates geometric orientation sensitivity cleanly at higher compute cost.

### 12.4 Phase 8A Stretch — Baseline vs. Contrastive Fine-Tuned Encoder Comparison

*Trained on CPU (`40.37 s`, seed `42`, `22` epochs, best val loss `0.256` at epoch `22`) via `python -m training.train_contrastive` on `18` synthetic training brands and `6` brand-disjoint validation brands, then evaluated on the exact same `10`-brand held-out `SAMPLE` catalog via `python -m evaluation.eval_contrastive` (`docs/CONTRASTIVE_EXPERIMENT_RESULTS.json`, loss curve in `docs/contrastive_loss_curve.png`). Because no external logo dataset or GPU is available locally, this is a documented synthetic-subset CPU experiment.*

| Metric (Held-Out 20-Query Set) | Baseline (`descriptor:hsv_sobel_512d`) | Fine-Tuned (`siamese_triplet.pt`) | Delta |
|---|---|---|---|
| **Recall@1** | `0.50` | `1.00` | `+0.50` |
| **Recall@5** | `0.65` | `1.00` | `+0.35` |
| **Recall@10** | `1.00` | `1.00` | `0.00` |
| **mAP** | `0.6144` | `1.0000` | `+0.3856` |
| **Mean Query Latency (ms)** | `2.82` | `9.25` | `+6.43 ms` |

#### Per-Transformation Recall@1 Comparison (Held-Out Catalog)

| Transformation | Baseline R@1 | Fine-Tuned R@1 | Fine-Tuned mAP | Honest Finding |
|---|---|---|---|---|
| `duplicate_jpeg_q75` | `0.90` | `1.00` | `1.0000` | Improved (`+0.10`) |
| `rotate_15deg` | `0.10` | `1.00` | `1.0000` | Strong gain (`+0.90`) |
| `rotate_45deg` | `0.10` | `1.00` | `1.0000` | Strong gain (`+0.90`) |
| `gaussian_blur_5x5` | `0.90` | `1.00` | `1.0000` | Improved (`+0.10`) |
| `gaussian_blur_11x11` | `0.90` | `1.00` | `1.0000` | Improved (`+0.10`) |
| `partial_crop_70pct` | `0.80` | `0.90` | `0.9500` | Improved (`+0.10`) |
| `partial_crop_50pct` | `0.60` | `0.80` | `0.9000` | Improved (`+0.20`) |
| `color_hue_shift` | `0.90` | **`0.30`** | **`0.5050`** | **Regression (`-0.60`)** |

**Honest Interpretation & Default Policy:** While Triplet fine-tuning resolved the baseline descriptor's `15°`/`45°` rotation weakness (`0.10 -> 1.00` R@1) cleanly, it regressed sharply on `color_hue_shift` (`0.90 -> 0.30` R@1) because raw RGB first-layer convolutions over-relied on synthetic training colour contrast despite mild `±30` training hue jitter, and training covered only `18` synthetic geometric brands rather than real trademark photography. Accordingly, **`EMBEDDING_ENCODER_MODE` keeps `baseline` as default** in `config.py`, while allowing switching to `fine_tuned` (with automatic FAISS/NumPy index rebuild via `scripts/build_index.py` or runtime marker check).

### 12.5 Phase 8B Stretch — Live Webcam Latency Benchmark
*Measured via `python -m evaluation.eval_webcam --frames 20` (`640x480` downscaled JPEG frames, `10,295` bytes/frame, `DEMO MODE` contour detector + `baseline` 512-D visual retrieval on local CPU, saved in `docs/WEBCAM_BENCHMARK_RESULTS.json`):*
- **Mean End-to-End Request Latency:** `10.38 ms` (`min = 9.00 ms`, `max = 12.24 ms`, **`p95 = 11.67 ms`**)
- **Mean Server Inference Time:** `7.48 ms` per frame
- **Achievable Server Throughput Ceiling:** `96.3 FPS` (comfortably exceeds throttled client capture rates of `2`–`5` FPS)
- **Limitations:** Real-time frame detection evaluates visual Stage A + Stage B similarity without live OCR extraction per frame to avoid spiking CPU latency above `200 ms`; full OCR + Nice-class scoring runs when the user clicks **Save analysis**. Browser `getUserMedia` camera UI is tested visually/manually in browsers while Flask route guards, ephemeral non-persistence, rate limits, oversized frame `413` rejection, and single in-flight drop locks are covered automatically by `tests/test_webcam_8b.py`.

### 12.6 Phase 8C Stretch — Non-Latin Script OCR (Devanagari Hindi & Marathi)

*Evaluated via `python -m evaluation.eval_multilingual_ocr` using `EasyOCR` (`en`, `hi`, `mr`) over `12` labelled synthetic wordmark fixtures (`data/ocr_testset/labels.json`, `Nirmala.ttc` / `Arial`, `raqm_shaping_available = false`) across `5` conditions (`clean`, `blur_3x3`, `blur_7x7`, `rotate_10deg`, `rotate_25deg` = `60` test crops total; full JSON in `docs/OCR_MULTILINGUAL_RESULTS.json`):*

| Language / Script (`20` crops each) | Overall Char Accuracy | Overall Word Accuracy | `clean` / `blur_3x3` / `blur_7x7` / `rotate_10deg` | `rotate_25deg` |
|---|---|---|---|---|
| **English (`en`, Latin)** | `1.00` | `1.00` | `1.00` / `1.00` (all 4) | `1.00` / `1.00` |
| **Hindi (`hi`, Devanagari)** | **`0.90`** | **`0.90`** | `1.00` / `1.00` (all 4) | **`0.50` / `0.50`** |
| **Marathi (`mr`, Devanagari)** | `1.00` | `1.00` | `1.00` / `1.00` (all 4) | `1.00` / `1.00` |

**Phonetic Matching Boundaries & Honest Limits:**
- **Where fuzzy + phonetic runs:** Latin (`en`) pairs use `0.65 * rapidfuzz + 0.35 * Metaphone`.
- **Why Metaphone is disabled for Devanagari:** `jellyfish.metaphone` strips non-ASCII characters and cannot encode Devanagari phonology; disabling Metaphone on non-Latin strings lets normalized Unicode Devanagari matches score `1.00` via `rapidfuzz.fuzz.token_set_ratio` instead of capping at `0.65`. Cross-script transliteration (e.g., `"Bharat"` vs `"भारत"`) is unsupported without an external transliteration model.
- **Rotation & Shaping Failures:** Under `rotate_25deg`, Hindi EasyOCR failed completely (`0.0` acc) on `"तेजस"` (`">3<"`) and `"नमन"` (`"^?^"`) where the horizontal *shirorekha* top-bar tilted diagonally; additionally `PIL.features.check("raqm") == False` means complex multi-consonant Devanagari conjunct ligatures are not evaluated in this synthetic fixture set.

### 12.7 Software Quality & Test Summary
- **Ruff (`ruff check .`):** `0` errors across all source and test files.
- **Pytest (`pytest -v`):** Verified cleanly across models, Argon2id, privilege escalation prevention, CSRF, user isolation, magic-byte/EXIF upload stripping, zero-Flask-in-`ai/` rule, DEMO MODE UI/PDF banners, side-by-side comparison, Admin CRUD, honest benchmark computation, and Phase 8A Triplet split/rebuild checks.

---

## 13. Security Analysis, Ethics, Legal Note & Limitations

- **Trademark Law Context (Non-Legal Educational Background):** In trademark examination globally, likelihood of confusion balances visual appearance, phonetic/aural similarity, conceptual meaning, and overlap in registered goods/services (e.g., WIPO Nice Classes 1–45). MARKLENS AI models the technical visual, phonetic, and class overlap dimensions as quantitative **technical indicators only** — final legal clearance depends on distinctiveness, prior use, market channels, and statutory exceptions assessed by trademark counsel.
- **Threat Mitigations:** Magic-byte validation + Pillow re-encoding neutralises polyglot/EXIF payloads; UUID filenames prevent path traversal; Argon2id resists GPU brute-forcing; Flask-WTF & Flask-Limiter mitigate CSRF and credential stuffing; strict ownership checks (`upload.user_id == current_user.id or current_user.is_admin`) stop IDOR attacks.
- **Known Limitations:** Without a downloaded external logo dataset and GPU fine-tuning run, Stage A operates in `DEMO MODE` contour fallback; small stylized wordmarks inside complex backgrounds may produce noisy OCR; non-Latin support covers Devanagari (Hindi/Marathi) using EasyOCR without cross-script Romanization transliteration or `libraqm` conjunct ligature shaping.

---

## 14. Installation Guide & User Manual

See `README.md` for step-by-step clean-checkout setup, virtual environment setup, database migration (`flask db upgrade`), seeding (`python -m scripts.seed_trademarks`), and Docker execution.

**User Workflow:**
1. Sign in (`/auth/login`) using your account or seeded demo user.
2. Navigate to **Upload**, drag-and-drop a `.jpg` or `.png` file, choose an optional goods/services category or Nice classes, and click **Detect & Analyse Similarity**.
3. Inspect Stage A bounding boxes on the interactive Canvas and Stage B top-5 matches with visual/text/class breakdowns.
4. Click **Compare side by side** to drag the blend opacity slider (`0–100%`) between your crop and the registered mark.
5. Click **Download PDF report** to export a formatted ReportLab dossier, or visit **Analytics** for charts and **Admin** (administrators only) for catalog CRUD.

---

## 15. Future Work

- Train Stage A single-class YOLOv8 on curated `OpenLogo` + `LogoDet-3K` splits on GPU (`training/train_yolo.py`) with perceptual-hash deduplication across splits.
- Evaluate contrastive metric learning (Triplet/ArcFace fine-tuning on METU / Logo-2K+) against the zero-shot CLIP baseline.
- Multilingual OCR and live `getUserMedia` camera capture with server-side frame throttling.

---

## 16. 30 Viva Questions & Short Accurate Answers

1. **Why use a two-stage pipeline instead of a single 1,000-class YOLO model?**
   Separating localisation (1 class `"logo"`) from metric retrieval allows new trademarks to be added to the database via embedding extraction without retraining the object detector.
2. **What happens if `yolov8_logo.pt` weights are missing?**
   `is_detector_trained()` returns `False`, Stage A runs an OpenCV contour fallback flagging `is_demo_output=True`, and `base.html` renders both a persistent top banner and a sidebar Demo mode card.
3. **Why keep Flask imports out of `ai/`?**
   So vision, OCR, and scoring code can run standalone in training/evaluation scripts and unit tests (`test_ai_pipeline_has_zero_flask_imports` enforces this).
4. **How is cosine similarity computed in Stage B?**
   Vectors from `encode_logo_image()` are L2-normalised (`||v||=1`), so inner product (`IndexFlatIP` in FAISS or `matrix @ query` in NumPy) equals exact cosine similarity.
5. **Why does Windows use NumPy cosine search while Linux/Docker uses FAISS?**
   On Windows, loading `faiss-cpu` alongside PyTorch/OpenMP can trigger DLL runtime conflicts; exact NumPy inner product avoids crashes on small/medium catalogs while producing identical floating-point results.
6. **How is `"Unknown brand"` decided?**
   `identify_brand()` checks whether the top-1 visual cosine similarity meets `BRAND_ID_THRESHOLD = 0.45`; below that threshold it returns `"Unknown brand"`.
7. **Why do similarity weights dynamically re-normalise when OCR or category is missing?**
   In `score_candidate_matches()`, if `ocr_text` is empty or `query_nice_classes` is missing, dividing by `w_sum` ensures missing inputs do not artificially cap a perfect visual match at `0.55`.
8. **How does text matching handle sound-alike brand names?**
   `compute_text_similarity()` combines `rapidfuzz.fuzz.token_set_ratio` (65%) with `jellyfish.metaphone` phonetic equality/fuzzy match (35%).
9. **What are WIPO Nice Classes and how are they used?**
   Classes 1–45 categorise trademark goods and services; `compute_nice_class_overlap()` computes Jaccard similarity (`|A ∩ B| / |A ∪ B|`) between the upload's target classes and the registered mark's `nice_classes`.
10. **How are near-duplicate images flagged?**
    `compute_phash_distance()` compares 64-bit `imagehash.phash` perceptual hashes and sets `is_duplicate_flag = True` when Hamming distance `<= 6`.
11. **What do the three colour bands represent?**
    `< 40%` = Low (green), `40%–70%` = Moderate (amber), `> 70%` = High (red), always shown with text labels and percentages for accessibility.
12. **How are uploaded files sanitised against spoofed extensions or malicious payloads?**
    `validate_and_save_upload()` checks `.jpg/.jpeg/.png` extension, JPEG/PNG magic bytes, `Image.verify()`, applies `ImageOps.exif_transpose()`, and re-encodes as a clean RGB PNG.
13. **Why strip EXIF metadata on upload?**
    User photographs often embed GPS coordinates, camera serial numbers, or author names; re-encoding strips all metadata before storage.
14. **Where are user uploads stored and how is direct static exposure prevented?**
    Files save with UUID filenames under `instance/uploads/` and `instance/crops/`, outside `app/static/`, and are only served via authenticated Flask routes checking ownership.
15. **How is user data isolated (IDOR prevention)?**
    `_check_upload_ownership()` verifies `upload.user_id == current_user.id or current_user.is_admin`, returning `403` and logging `AUTHZ_DENIED` otherwise.
16. **How are passwords stored?**
    `User.set_password()` hashes passwords using `argon2-cffi` (Argon2id memory-hard hashing), avoiding plaintext or fast SHA digests.
17. **How is privilege escalation blocked during registration?**
    `/auth/register` ignores any client-submitted `role` field and explicitly sets `role="USER"`.
18. **Why is there only one `users` table instead of a separate `admins` table?**
    Per the design specification, a `role` column constrained by `CHECK (role IN ('USER', 'ADMIN'))` avoids duplicate auth logic and mismatched foreign keys.
19. **What triggers invalidation of the cached vector index?**
    Admin trademark creation, update, or deletion calls `invalidate_trademark_index_cache()`, forcing lazy rebuild on the next search.
20. **How does the system prevent train/test leakage when splitting datasets?**
    `create_brand_disjoint_split()` groups images by `brand` before using `StratifiedGroupKFold`/`GroupShuffleSplit` and checks perceptual hashes so variants of the same brand never straddle train and test.
21. **Why must similarity scores never be presented as legal infringement rulings?**
    Legal infringement involves distinctiveness, prior use, consumer confusion context, and jurisdiction rules beyond algorithmic visual/text scores; disclaimers appear on results, compare, and PDF views.
22. **How are Audit Logs structured?**
    `AuditLog` stores `actor_user_id`, `actor_role`, `action`, `resource_type`, `resource_id`, JSON `details_json`, `ip_address`, and UTC timestamp via `log_event()`.
23. **How does the side-by-side comparison slider work?**
    `app.js` updates CSS `opacity` (`0%`–`100%`) of the overlaid registered mark aligned above the query crop inside `.blend-stage`.
24. **What does ReportLab include in the exported PDF?**
    Report metadata, optional DEMO MODE notice, non-legal disclaimer, OpenCV-annotated uploaded image, query crop vs. top-1 trademark table, and top-5 component breakdowns.
25. **How does `test_auth_security.py` verify CSRF protection?**
    Submitting a POST to `/auth/login` without `csrf_token` asserts an HTTP `400` Bad Request rejection from Flask-WTF.
26. **What transformations are evaluated in Phase 7 robustness testing?**
    JPEG `q=75` re-encoding duplicates, `15°` and `45°` rotations, `5x5` and `11x11` Gaussian blur, `70%` and `50%` central partial crops, and HSV hue/saturation shift.
27. **How does the app protect against open redirects on login?**
    `_is_safe_next()` uses `urlsplit()` and accepts `next` only when `scheme == ""`, `netloc == ""`, and the path starts with `"/"`.
28. **How is upload retention enforced?**
    `cleanup_expired_uploads()` removes files in `instance/uploads/` and `instance/crops/` older than `UPLOAD_RETENTION_DAYS` (default 30 days) cleanly.
29. **What security headers are attached to every HTTP response?**
    `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`, and `Referrer-Policy: strict-origin-when-cross-origin`.
30. **Why is YOLOv8's license noted in `README.md`?**
    `ultralytics` is licensed under AGPL-3.0, which imposes source-disclosure obligations for network deployments unless a separate commercial license is obtained.
