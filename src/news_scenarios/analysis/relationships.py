"""Inter-cluster relationship detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from ..analysis.embeddings import EmbeddingEngine

logger = logging.getLogger(__name__)


@dataclass
class ClusterRelationship:
    """A detected relationship between two clusters."""
    cluster_a_id: str
    cluster_b_id: str
    relationship_type: str  # "shared_entities", "semantic_similarity", "temporal_co_occurrence"
    strength: float  # 0.0 to 1.0
    shared_entities: list[str]
    description: str


class RelationshipDetector:
    """Detect relationships between news clusters."""

    def __init__(self, embedding_engine: EmbeddingEngine, similarity_threshold: float = 0.5):
        self.embedding_engine = embedding_engine
        self.similarity_threshold = similarity_threshold

    def detect_relationships(
        self,
        clusters: list[dict],
        cluster_centroids: dict[str, list[float]],
    ) -> list[ClusterRelationship]:
        """Detect relationships between clusters based on multiple signals.

        clusters: list of {"id", "key_entities", "article_ids", "label", "centroid"}
        cluster_centroids: {cluster_id: embedding_vector}
        """
        relationships = []

        for i, cluster_a in enumerate(clusters):
            for cluster_b in clusters[i + 1:]:
                rels = self._check_pair(cluster_a, cluster_b, cluster_centroids)
                relationships.extend(rels)

        relationships.sort(key=lambda r: r.strength, reverse=True)
        return relationships

    def _check_pair(
        self,
        cluster_a: dict,
        cluster_b: dict,
        centroids: dict[str, list[float]],
    ) -> list[ClusterRelationship]:
        relationships = []
        a_id = cluster_a["id"]
        b_id = cluster_b["id"]

        # 1. Shared entities
        entities_a = set(cluster_a.get("key_entities", []))
        entities_b = set(cluster_b.get("key_entities", []))
        shared = entities_a & entities_b
        if shared:
            total = len(entities_a | entities_b)
            strength = len(shared) / total if total > 0 else 0
            if strength > 0.1:
                relationships.append(ClusterRelationship(
                    cluster_a_id=a_id,
                    cluster_b_id=b_id,
                    relationship_type="shared_entities",
                    strength=strength,
                    shared_entities=list(shared),
                    description=f"Clusters share {len(shared)} entities: {', '.join(list(shared)[:5])}",
                ))

        # 2. Semantic similarity of centroids
        if a_id in centroids and b_id in centroids:
            similarity = self.embedding_engine.cosine_similarity(
                centroids[a_id], centroids[b_id]
            )
            if similarity > self.similarity_threshold:
                relationships.append(ClusterRelationship(
                    cluster_a_id=a_id,
                    cluster_b_id=b_id,
                    relationship_type="semantic_similarity",
                    strength=similarity,
                    shared_entities=list(shared) if shared else [],
                    description=f"Clusters are semantically similar (cosine={similarity:.2f})",
                ))

        return relationships
