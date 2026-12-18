# MARKLENS AI — Testing Strategy

All automated tests run via `pytest` with isolated temporary SQLite databases and temporary `instance/` upload paths, keeping software testing strictly separated from ML benchmark evaluation.

---

## 1. Test Categories
1. **Database & Seed Integrity (`tests/test_models.py`):**
   - Schema constraints, foreign-key cascades, `users.role` (`USER`/`ADMIN`), Nice-class mapping lookup (`1`–`45`), and synthetic sample trademark seeding (`is_sample=True`).
2. **Authentication, Security & Ownership (`tests/test_auth_security.py`):**
   - Password hashing (`argon2`/`bcrypt`), login/logout, CSRF rejection (`400`) on POST without token, rate limiting (`429`), role enforcement (`USER` denied from `/admin/*` with `403`), and **strict ownership checks** (User B cannot view, compare, download PDF, or delete User A's uploads).
   - Audit log generation on login, upload, deletion, and denied access.
3. **Upload Validation & Sanitization (`tests/test_uploads.py`):**
   - Accept valid JPG/JPEG/PNG; reject disallowed extensions (`.exe`, `.svg`, `.pdf`), spoofed magic bytes/MIME types, corrupt images, and oversized payloads.
   - Verify EXIF metadata stripping via re-encoding and private UUID filenames under `instance/uploads/`.
4. **AI Pipeline Contracts (`tests/test_ai_pipeline.py`):**
   - Stage A returns structured bounding boxes `[x1, y1, x2, y2]` and confidence in `[0, 1]` (plus explicit `is_demo` flag when weights are absent).
   - Stage B returns L2-normalized embeddings, top-5 ranked matches, `"Unknown brand"` below confidence threshold, and separated `(visual, text, class)` components + valid band (`Low`/`Moderate`/`High`).
   - Verify `ai/` modules import zero Flask symbols.
5. **UI, Comparison & PDF Report (`tests/test_reports_ui.py`):**
   - Results page renders disclaimer strip, bounding box JSON, and top-5 matches.
   - Side-by-side comparison page returns `200` for owner and `403`/`404` for others.
   - ReportLab PDF endpoint returns valid `%PDF-` bytes containing disclaimer text and `DEMO MODE` notice when applicable.
6. **Extended Features (`tests/test_extended.py` — Phase 6 & 7):**
   - RapidFuzz + Metaphone phonetic matching, Nice-class Jaccard overlap, Admin CRUD with audit logs, and deterministic robustness image transforms.

## 2. Code Quality Gates
- **Linter:** `ruff check` must pass with 0 errors before moving between phases.
- **Test Gate:** `pytest -v` must pass 100% before starting the next phase (Rule 3.9).
