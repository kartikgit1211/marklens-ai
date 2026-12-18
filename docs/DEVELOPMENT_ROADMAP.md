# MARKLENS AI — Feasibility, Security, Roadmap & Risk Plan

## 1. Feasibility Analysis (Time & Hardware)
- **Assumed Project Parameters (placeholders kept in prompt):**
  - Degree/Department: Final-year B.Tech CSE / MCA major project.
  - Time Available: ~10–12 weeks (3 months).
  - Observed Local Hardware: `Python 3.12.4`, `12` CPU cores, **no NVIDIA GPU (`nvidia-smi` not detected)** on the local machine.
- **Hardware Feasibility Verdict:**
  - **Local CPU (`12` cores):** Fully sufficient for Flask web serving, SQLite/SQLAlchemy, YOLOv8n inference (~50–150 ms/image on CPU), CLIP/DINOv2 single-crop embedding (~80–250 ms/crop on CPU), FAISS/NumPy top-5 search (<5 ms), EasyOCR/Tesseract, ReportLab PDF generation, and `pytest`.
  - **Model Fine-Tuning (Phase 3):** Training YOLOv8 on thousands of LogoDet-3K / OpenLogo images on CPU alone would take days and is infeasible locally. **Plan:** Execute YOLOv8 fine-tuning (`training/train_yolo.py`) on free **Google Colab / Kaggle T4 GPU** (~1–2 hours), download the checkpoint + real `evaluation/` JSON metrics, and run inference on local CPU. Until weights are placed locally, the app operates in clearly labelled **DEMO MODE**.

---

## 2. Security Plan
- **Authentication & Passwords:** `argon2-cffi` (or `bcrypt`) password hashing, Flask-Login session cookies (`HttpOnly`, `SameSite=Lax`, `Secure` in prod), `USER` / `ADMIN` role enforcement.
- **Request Protection:** `Flask-WTF` CSRF tokens on all state-changing forms/endpoints, `Flask-Limiter` rate limiting on login/register/upload/API routes.
- **Upload Hardening:** Extension allowlist (`jpg`, `jpeg`, `png`), magic-byte + Pillow image verification (`img.verify()`), max file size cap, UUID filenames stored outside `static/` (`instance/uploads/`), full image re-encoding to strip EXIF/embedded payloads.
- **Authorization & Audit:** Every upload, result, comparison, and PDF route verifies `upload.user_id == current_user.id` (or `ADMIN`). Security & CRUD events are recorded in `audit_log`.
- **Secrets & Data Hygiene:** `.env` git-ignored; `.env.example` committed; no raw dataset images or real brand credentials committed.

---

## 3. Phased Development Roadmap (~12-Week Estimate)

| Phase | Scope Tier | Key Deliverables | Est. Effort |
| :--- | :--- | :--- | :--- |
| **Phase 1: Foundation & DB** | CORE | Repo skeleton, configs, app factory, 7 DB tables, migrations, synthetic sample seeder, `DATASETS.md` | 1 week |
| **Phase 2: Auth, Security & Upload** | CORE | Register/login/logout, Argon2/bcrypt, RBAC, ownership guards, CSRF, limiter, EXIF-stripped drag-and-drop upload, tests | 1.5 weeks |
| **Phase 3: Logo Detection** | CORE | Brand-split dataset prep, YOLOv8 1-class `"logo"` training/eval script, cached inference + DEMO MODE fallback | 2 weeks |
| **Phase 4: Embedding Search & Similarity** | CORE | CLIP/DINOv2 encoder, FAISS index builder, top-5 retrieval, `"Unknown brand"` threshold, `Recall@k`/mAP eval, color bands | 1.5 weeks |
| **Phase 5: Results, Compare & PDF** | CORE | Dark-theme Canvas bbox UI, side-by-side blend slider, ReportLab PDF report, disclaimer strip, tests | 1.5 weeks |
| **Phase 6: Text, Nice Class & Analytics** | EXTENDED | EasyOCR/Tesseract, rapidfuzz + Metaphone, Nice-class lookup, Chart.js analytics dashboard, Admin CRUD | 1.5 weeks |
| **Phase 7: Robustness Evaluation** | EXTENDED | Perturbation suite (rotation, blur, crop, color, duplicates) + per-transform retrieval/detection metrics | 1 week |
| **Phase 8: Stretch *(Optional)*** | STRETCH | `getUserMedia` webcam with frame throttling, multilingual OCR, contrastive fine-tuning comparison | 1 week (if approved) |
| **Phase 9: Quality & Deployment** | CORE | Clean-checkout install check, Ruff, CI workflow, latency/memory benchmarks, `Dockerfile` | 0.5 week |
| **Phase 10: Documentation & Viva** | CORE | Full 20+ section engineering report, SRS, UML/DFD/ER, user manual, 30 viva Q&As (real numbers only) | 1 week |

---

## 4. Risks, Mitigations & Assumptions

| Risk | Mitigation |
| :--- | :--- |
| No local NVIDIA GPU for YOLOv8 training | Offload training to Colab/Kaggle T4 GPU; ship honest **DEMO MODE** banner when weights are absent |
| Dataset licence ambiguity or brand overlap | Verify every upstream dataset licence before download (`docs/DATASETS.md`); split strictly by brand + pHash |
| YOLOv8 AGPL-3.0 licence implications | Document AGPL-3.0 clearly in `README.md` for academic open-source compliance |
| EasyOCR / CLIP download size & cold-start latency | Cache models once via lazy singleton (`@lru_cache`), keep Tesseract fallback, measure & report real CPU times |
| Users interpreting % scores as legal infringement | Display permanent legal disclaimer on results, comparison, and every PDF report |

**Explicit Assumptions:**
- Target project directory is `c:\Users\Kartik\.gemini\marklens-ai`.
- Project assumes ~3 months (12 weeks) academic timeline, Python 3.11+ (`3.12.4` installed locally), SQLite default DB, and free Colab/Kaggle GPU for Phase 3 training if large datasets like LogoDet-3K are used.
- Phase 8 (Stretch) will only be implemented if you explicitly approve it after Core/Extended phases pass.
