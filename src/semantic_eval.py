"""Semantic fidelity scorer using multilingual Sentence-Transformers with TF-IDF fallback."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_SEMANTIC_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class SemanticFidelityScorer:
    """Compute cosine similarity (0.0-1.0) between Indonesian sentence pairs."""

    def __init__(
        self,
        backend: str = "sentence_transformers",
        model_name: str = DEFAULT_SEMANTIC_MODEL,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self._model = None

    def _ensure_model(self):
        if self._model is None and self.backend == "sentence_transformers":
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def score_pairs(self, refs: Sequence[str], preds: Sequence[str]) -> list[float]:
        """Return pairwise cosine similarity scores in [0.0, 1.0]."""
        if len(refs) != len(preds):
            raise ValueError("Panjang referensi dan prediksi harus sama.")
        if not refs:
            return []

        if self.backend == "sentence_transformers":
            model = self._ensure_model()
            emb_refs = model.encode(list(refs), normalize_embeddings=True, convert_to_numpy=True)
            emb_preds = model.encode(list(preds), normalize_embeddings=True, convert_to_numpy=True)
            sims = np.sum(emb_refs * emb_preds, axis=1)
            return [float(np.clip(s, 0.0, 1.0)) for s in sims]

        if self.backend == "lexical_tfidf":
            scores: list[float] = []
            for ref, pred in zip(refs, preds):
                r_text = (ref or "").strip()
                p_text = (pred or "").strip()
                if not r_text or not p_text:
                    scores.append(0.0)
                    continue
                vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
                mat = vec.fit_transform([r_text, p_text])
                sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
                scores.append(float(np.clip(sim, 0.0, 1.0)))
            return scores

        raise ValueError(f"Backend semantik tidak dikenali: {self.backend!r}")

    def score_pair(self, reference: str, prediction: str) -> float:
        return self.score_pairs([reference], [prediction])[0]

    def mean_score(self, refs: Sequence[str], preds: Sequence[str]) -> float:
        scores = self.score_pairs(refs, preds)
        return float(sum(scores) / len(scores)) if scores else 0.0
