"""FAISS / NumPy cosine vector search and thresholded brand identification."""

from __future__ import annotations

import os
import sys

import numpy as np

faiss = None
if os.environ.get("USE_FAISS", "0" if sys.platform == "win32" else "1") == "1":
    try:
        import faiss  # type: ignore[no-redef]
    except (ImportError, OSError):
        faiss = None


class TrademarkVectorIndex:
    """Precomputed L2-normalized vector index for nearest-neighbor trademark retrieval."""

    def __init__(self, trademark_ids: list[int], embeddings: np.ndarray):
        self.trademark_ids = list(trademark_ids)
        self._matrix: np.ndarray | None = None
        self._faiss_index = None

        if len(trademark_ids) > 0 and embeddings.size > 0:
            mat = np.asarray(embeddings, dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._matrix = mat / norms
            if faiss is not None:
                self._faiss_index = faiss.IndexFlatIP(self._matrix.shape[1])
                self._faiss_index.add(self._matrix)

    @property
    def size(self) -> int:
        return len(self.trademark_ids)

    def search_top_k(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[int, float]]:
        """Return up to k (trademark_id, cosine_similarity) pairs sorted descending."""
        if self._matrix is None or not self.trademark_ids:
            return []

        q = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        q_norm = float(np.linalg.norm(q))
        if q_norm > 1e-12:
            q = q / q_norm

        top_k = min(max(1, int(k)), len(self.trademark_ids))
        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(q, top_k)
            score_row, idx_row = scores[0], idxs[0]
        else:
            sims = np.dot(self._matrix, q[0])
            idx_row = np.argsort(-sims)[:top_k]
            score_row = sims[idx_row]

        results: list[tuple[int, float]] = []
        for idx, score in zip(idx_row, score_row, strict=True):
            if int(idx) >= 0:
                clamped = max(0.0, min(1.0, float(score)))
                results.append((self.trademark_ids[int(idx)], round(clamped, 4)))
        return results


def identify_brand(
    top_matches: list[tuple[int, str, float]],
    confidence_threshold: float = 0.45,
) -> tuple[str, float]:
    """
    Identify brand from nearest-neighbor retrieval.

    Returns ('Unknown brand', top_score) when top similarity is below threshold.
    """
    if not top_matches:
        return "Unknown brand", 0.0
    _, top_brand, top_score = top_matches[0]
    if float(top_score) < float(confidence_threshold):
        return "Unknown brand", round(float(top_score), 4)
    return top_brand, round(float(top_score), 4)
