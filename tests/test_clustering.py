"""Tests for the embedding and clustering modules."""

import numpy as np
import pytest

from news_scenarios.analysis.embeddings import EmbeddingEngine


class TestEmbeddingEngine:
    def test_compute_centroid(self):
        engine = EmbeddingEngine.__new__(EmbeddingEngine)
        engine.model_name = "test"
        engine.batch_size = 64
        engine._model = None

        embeddings = [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
        centroid = engine.compute_centroid(embeddings)
        assert len(centroid) == 3
        # Centroid should be normalised
        norm = np.linalg.norm(centroid)
        assert norm == pytest.approx(1.0, rel=0.01)

    def test_compute_centroid_empty(self):
        engine = EmbeddingEngine.__new__(EmbeddingEngine)
        engine.model_name = "test"
        engine.batch_size = 64
        engine._model = None

        centroid = engine.compute_centroid([])
        assert centroid == []

    def test_cosine_similarity_identical(self):
        engine = EmbeddingEngine.__new__(EmbeddingEngine)
        engine.model_name = "test"
        engine.batch_size = 64
        engine._model = None

        a = [1.0, 0.0, 0.0]
        similarity = engine.cosine_similarity(a, a)
        assert similarity == pytest.approx(1.0)

    def test_cosine_similarity_orthogonal(self):
        engine = EmbeddingEngine.__new__(EmbeddingEngine)
        engine.model_name = "test"
        engine.batch_size = 64
        engine._model = None

        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        similarity = engine.cosine_similarity(a, b)
        assert similarity == pytest.approx(0.0)
