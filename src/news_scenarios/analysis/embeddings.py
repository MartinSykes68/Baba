"""Embedding generation using sentence-transformers, with TF-IDF fallback."""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """Generate text embeddings using sentence-transformers models.

    Falls back to TF-IDF + SVD when the transformer model cannot be loaded
    (e.g. no network access to download models).
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", batch_size: int = 64):
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None
        self._fallback = False
        self._tfidf = None
        self._svd = None
        self._fitted = False

    @property
    def model(self):
        """Lazy-load the sentence-transformers model, falling back to TF-IDF."""
        if self._model is None and not self._fallback:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
            except Exception as e:
                logger.warning(
                    f"Cannot load sentence-transformers model '{self.model_name}': {e}. "
                    f"Falling back to TF-IDF + SVD embeddings."
                )
                self._fallback = True
                self._tfidf = TfidfVectorizer(
                    max_features=5000,
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                )
                self._svd = TruncatedSVD(n_components=128, random_state=42)
        return self._model

    def embed(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts."""
        if not texts:
            return []

        # Try transformer model first
        if not self._fallback:
            model = self.model
            if model is not None:
                embeddings = model.encode(
                    texts,
                    batch_size=self.batch_size,
                    show_progress_bar=len(texts) > 100,
                )
                return embeddings.tolist()

        # Fallback: TF-IDF + SVD
        return self._tfidf_embed(texts)

    def _tfidf_embed(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings using TF-IDF + SVD (no network required)."""
        n_components = min(128, len(texts) - 1) if len(texts) > 1 else 1

        if not self._fitted or len(texts) > 10:
            # Re-fit on the full corpus for better representations
            self._tfidf = TfidfVectorizer(
                max_features=5000,
                stop_words="english",
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            tfidf_matrix = self._tfidf.fit_transform(texts)
            reduced = self._svd.fit_transform(tfidf_matrix)
            self._fitted = True
        else:
            tfidf_matrix = self._tfidf.transform(texts)
            reduced = self._svd.transform(tfidf_matrix)

        # L2 normalise for cosine similarity
        norms = np.linalg.norm(reduced, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalised = reduced / norms
        return normalised.tolist()

    def compute_centroid(self, embeddings: list[list[float]]) -> list[float]:
        """Compute the centroid (mean) of a set of embeddings."""
        if not embeddings:
            return []
        arr = np.array(embeddings)
        centroid = np.mean(arr, axis=0)
        # Normalize to unit length for cosine similarity
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm
        return centroid.tolist()

    def cosine_similarity(self, a: list[float], b: list[float]) -> float:
        """Compute cosine similarity between two vectors."""
        a_arr = np.array(a)
        b_arr = np.array(b)
        # Pad to same length if needed (fallback may produce different dims)
        if len(a_arr) != len(b_arr):
            max_len = max(len(a_arr), len(b_arr))
            a_arr = np.pad(a_arr, (0, max_len - len(a_arr)))
            b_arr = np.pad(b_arr, (0, max_len - len(b_arr)))
        dot = np.dot(a_arr, b_arr)
        norm_a = np.linalg.norm(a_arr)
        norm_b = np.linalg.norm(b_arr)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(dot / (norm_a * norm_b))
