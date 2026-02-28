"""ChromaDB vector store for article embeddings and cluster centroids."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import chromadb
import numpy as np


class VectorStore:
    """ChromaDB-backed vector store for semantic search and clustering."""

    def __init__(self, persist_path: str = "data/chromadb"):
        persist_dir = Path(persist_path)
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.articles = self.client.get_or_create_collection(
            name="article_embeddings",
            metadata={"hnsw:space": "cosine"},
        )
        self.centroids = self.client.get_or_create_collection(
            name="cluster_centroids",
            metadata={"hnsw:space": "cosine"},
        )

    def add_article_embedding(
        self,
        article_id: str,
        embedding: list[float],
        metadata: Optional[dict] = None,
    ):
        """Store an article's embedding vector."""
        self.articles.upsert(
            ids=[article_id],
            embeddings=[embedding],
            metadatas=[metadata or {}],
        )

    def add_article_embeddings_batch(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: Optional[list[dict]] = None,
    ):
        """Store multiple article embeddings in batch."""
        if not ids:
            return
        self.articles.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas or [{} for _ in ids],
        )

    def get_article_embeddings(
        self, article_ids: Optional[list[str]] = None
    ) -> dict[str, list[float]]:
        """Retrieve embeddings for given article IDs or all articles."""
        if article_ids:
            result = self.articles.get(ids=article_ids, include=["embeddings"])
        else:
            result = self.articles.get(include=["embeddings"])

        if not result["ids"]:
            return {}
        return dict(zip(result["ids"], result["embeddings"]))

    def get_all_article_data(self) -> tuple[list[str], list[list[float]], list[dict]]:
        """Retrieve all article IDs, embeddings, and metadata."""
        result = self.articles.get(include=["embeddings", "metadatas"])
        return result["ids"], result["embeddings"] or [], result["metadatas"] or []

    def query_similar_articles(
        self,
        embedding: list[float],
        n_results: int = 10,
        where: Optional[dict] = None,
    ) -> list[tuple[str, float]]:
        """Find articles most similar to a given embedding."""
        kwargs = {
            "query_embeddings": [embedding],
            "n_results": n_results,
        }
        if where:
            kwargs["where"] = where
        result = self.articles.query(**kwargs)
        if not result["ids"] or not result["ids"][0]:
            return []
        return list(zip(result["ids"][0], result["distances"][0]))

    def add_cluster_centroid(
        self,
        cluster_id: str,
        centroid: list[float],
        metadata: Optional[dict] = None,
    ):
        """Store a cluster's centroid vector."""
        self.centroids.upsert(
            ids=[cluster_id],
            embeddings=[centroid],
            metadatas=[metadata or {}],
        )

    def get_cluster_centroids(self) -> dict[str, list[float]]:
        """Retrieve all cluster centroids."""
        result = self.centroids.get(include=["embeddings"])
        if not result["ids"]:
            return {}
        return dict(zip(result["ids"], result["embeddings"]))

    def query_similar_clusters(
        self,
        centroid: list[float],
        n_results: int = 5,
    ) -> list[tuple[str, float]]:
        """Find clusters most similar to a given centroid."""
        result = self.centroids.query(
            query_embeddings=[centroid],
            n_results=n_results,
        )
        if not result["ids"] or not result["ids"][0]:
            return []
        return list(zip(result["ids"][0], result["distances"][0]))

    def remove_articles(self, article_ids: list[str]):
        """Remove expired article embeddings."""
        if article_ids:
            self.articles.delete(ids=article_ids)

    def remove_clusters(self, cluster_ids: list[str]):
        """Remove expired cluster centroids."""
        if cluster_ids:
            self.centroids.delete(ids=cluster_ids)

    def article_count(self) -> int:
        return self.articles.count()

    def cluster_count(self) -> int:
        return self.centroids.count()
