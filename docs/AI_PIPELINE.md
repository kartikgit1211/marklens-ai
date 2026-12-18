# MARKLENS AI — Two-Stage AI Pipeline Design

> **Legal & Scope Disclaimer:** All similarity scores and brand identifications are **technical indicators only**, NOT legal infringement determinations and NOT legal advice.

---

## 1. Why Two Stages Instead of One End-to-End Classifier
Trying to train YOLOv8 on 1,000+ trademark classes directly is brittle, fails whenever a new trademark is added to the database, and requires retraining the entire detector to register one new mark. Separating **Stage A (class-agnostic localization)** from **Stage B (metric-space embedding retrieval)** allows new trademarks to be indexed immediately by computing one embedding vector without retraining Stage A.

---

## 2. Stage A — Logo Localization (`ai/detection/`)
- **Model:** Ultralytics **YOLOv8** (`yolov8n.pt` / `yolov8s.pt` fine-tuned to 1 class: `logo`).
- **Licence Note:** Ultralytics YOLOv8 is licensed under **AGPL-3.0**. This licence will be documented prominently in `README.md` (and implies open-source obligations for networked distribution unless an enterprise licence is held).
- **Inputs & Outputs:** Accepts arbitrary image resolution and orientation (after EXIF orientation normalization). Returns bounding boxes `[x1, y1, x2, y2]`, confidence scores, and cropped logo PNGs saved privately for Stage B. Supports multi-logo images.
- **No-Fake-AI / Demo Mode Rule:** If fine-tuned trademark/logo detector weights (`data/weights/yolov8_logo.pt`) are absent, the app displays a permanent **DEMO MODE** banner on every page and marks sample outputs as **SAMPLE** rather than fabricating trained detection metrics.

---

## 3. Stage B — Identification & Multi-Signal Similarity (`ai/embeddings/`, `ai/ocr/`, `ai/similarity/`)

### 3.1 Visual Embedding Encoder & Vector Search
- **Recommended Encoder:** **OpenAI CLIP (`ViT-B/32`, MIT Licence)** or **Meta DINOv2 (`vitb14`, Apache-2.0 Licence)** via HuggingFace `transformers` / `open-clip` (final choice locked in Phase 4 based on CPU latency and `Recall@5`; baseline preference: **CLIP ViT-B/32** for strong stylized-logo + typography representation, with DINOv2 compared if time permits).
- **Vector Store:** L2-normalized embeddings indexed in **FAISS (`IndexFlatIP`, exact cosine similarity)**, with a pure NumPy cosine fallback for small databases or Windows DLL compatibility. Trademark embeddings are precomputed and cached at startup / on trademark CRUD updates.
- **Brand Identification & Threshold:** Nearest-neighbor cosine similarity against indexed trademarks. If top similarity falls below a validation-tuned threshold (e.g., `0.45`, finalized in Phase 4), brand identification returns **"Unknown brand"**.

### 3.2 Text & Phonetic Matching (Extended — Phase 6)
- **OCR:** **EasyOCR (Apache-2.0)** primary reader per detected crop, with **Tesseract** fallback if configured.
- **Text Similarity:** Combines `rapidfuzz` token/partial ratio (`0..1`) with **Metaphone** (or Soundex) phonetic similarity (`0..1`) to catch sound-alike wordmarks (e.g., *Kwik* vs *Quick*).

### 3.3 Nice Classification Overlap (`1`–`45`)
- Category labels (`Clothing`, `Electronics`, `Food and beverages`, `Automobile`, `Sports`, `Technology`, `Healthcare`) map deterministically to Nice classes (e.g., `Clothing -> [25]`, `Electronics/Technology -> [9, 42]`, `Food and beverages -> [29, 30, 32]`, `Automobile -> [12]`, `Sports -> [25, 28]`, `Healthcare -> [5, 10, 44]`).
- Class overlap computes Jaccard similarity between the uploaded query's target Nice classes and each candidate trademark's registered Nice classes.

### 3.4 Transparent Composite Similarity Score
All three components are always returned and displayed individually alongside the weighted sum (weights configurable in `config.py`):

$$\text{Score} = w_{\text{vis}} \cdot S_{\text{visual}} + w_{\text{text}} \cdot S_{\text{text}} + w_{\text{class}} \cdot S_{\text{class}}$$

- **Default Weights (Core without OCR/Class vs Full Extended):**
  - Core (Phase 4–5): `w_vis = 1.0`, `w_text = 0.0`, `w_class = 0.0` (with explicit UI note that text/class signals activate in Phase 6).
  - Extended (Phase 6+): `w_vis = 0.55`, `w_text = 0.30`, `w_class = 0.15` (configurable in `config.py`).
- **Similarity Bands (Technical Indicators Only):**
  - **Low (`< 40%`):** Green (`#4ADE80`)
  - **Moderate (`40% – 70%`):** Amber (`#FBBF24`)
  - **High (`> 70%`):** Red (`#F87171`)
