# MARKLENS AI — Evaluation Plan

> **Truthfulness Commitment:** No metric (`mAP`, `Recall@k`, inference latency, or robustness drop) is ever fabricated. All numbers reported in the UI, PDFs, and final report are computed directly by `evaluation/` scripts on held-out splits and saved to JSON artifacts.

---

## 1. Stage A — Logo Detection Metrics (`evaluation/eval_detection.py`)
- **Dataset Split:** Brand-disjoint train / validation / test split (`70% / 15% / 15%`, fixed seed `42`, pHash near-duplicate grouping).
- **Metrics:**
  - `mAP@0.5` and `mAP@0.5:0.95`
  - Precision, Recall, and F1 at operating confidence threshold
  - Mean CPU inference time (ms/image) on local 12-core CPU
- **Hardware Contingency:** If local CPU training is too slow for the chosen dataset size, training executes on free Kaggle/Colab GPU and evaluated weights + `detection_metrics.json` are brought back locally; if no trained weights exist yet, the UI displays **DEMO MODE** rather than inventing metrics.

---

## 2. Stage B — Embedding Retrieval & Similarity Metrics (`evaluation/eval_retrieval.py`)
- **Leakage-Free Protocol:** Gallery = clean reference logos of held-out brands; Queries = real-world scene crops or transformed query logos of those brands (never sharing exact/near-duplicate images between query and gallery).
- **Metrics:**
  - `Recall@1`, `Recall@5`, `Recall@10`
  - Mean Average Precision (`mAP`) across ranked retrieval lists
  - `"Unknown brand"` rejection rate on out-of-gallery negative logos vs known brands across candidate cosine thresholds (`0.35`–`0.75`)
- **Similarity Band Calibration (Technical Indicators Only):**
  - **Low:** `< 40%` (Green `#4ADE80`)
  - **Moderate:** `40% – 70%` (Amber `#FBBF24`)
  - **High:** `> 70%` (Red `#F87171`)

---

## 3. Robustness Evaluation (`evaluation/eval_robustness.py` — Extended Phase 7)
Evaluate both detection and top-5 retrieval degradation across controlled synthetic perturbations on the held-out query set:
1. Rotation (`±15°`, `±45°`, `90°`)
2. Gaussian blur (kernel `5x5`, `11x11`)
3. Partial occlusion / center & corner crops (`70%`, `50%` visible area)
4. Color jitter / grayscale / hue shift
5. Exact & near-duplicate re-encoded inputs (verifying duplicate flagging)

Report per-transformation `Recall@1`, `Recall@5`, and detection rate delta honestly, including failure cases.

---

## 4. Phase 8A Stretch — Contrastive / Siamese Triplet Experiment (`training/train_contrastive.py`, `evaluation/eval_contrastive.py`)
- **Loss & Rationale:** `nn.TripletMarginLoss(margin=0.25, p=2)` with online batch-hard triplet mining over augmented views (rotation, blur, crop, HSV color shift, JPEG re-encoding). Chosen over pairwise Contrastive Loss because relative triplet margins better handle varying inter-brand appearance gaps without forcing one global distance threshold.
- **Leakage-Free Split:** `18` synthetic training brands and `6` synthetic validation brands (`24` total generated in memory), completely disjoint by brand name and visual generator parameters from the `10` held-out catalog `SAMPLE` brands (`docs/CONTRASTIVE_EXPERIMENT_RESULTS.json`).
- **Default Retention Rule:** Baseline (`EMBEDDING_ENCODER_MODE=baseline`) remains default unless fine-tuning outperforms across robustness categories without severe regressions on unseen color shifts or unrepresented domains.
