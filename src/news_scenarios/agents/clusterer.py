"""Clustering agent — groups articles into topic clusters and tracks evolution."""

from __future__ import annotations

from collections import Counter
from datetime import date, datetime
from typing import Any

from .base import BaseAgent
from ..core.database import Database
from ..core.vector_store import VectorStore
from ..core.llm_client import LLMClient
from ..core.models import Cluster, ClusterTrajectory, NewsCategory
from ..analysis.embeddings import EmbeddingEngine
from ..analysis.clustering import ClusteringPipeline
from ..analysis.entities import EntityExtractor


class ClusteringAgent(BaseAgent):
    """Groups articles into semantic clusters, extracts entities, and tracks evolution."""

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        embedding_engine: EmbeddingEngine,
        llm: LLMClient,
        config: dict,
    ):
        super().__init__("clusterer")
        self.db = db
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.llm = llm

        clustering_cfg = config.get("clustering", {})
        umap_cfg = clustering_cfg.get("umap", {})
        hdbscan_cfg = clustering_cfg.get("hdbscan", {})

        self.pipeline = ClusteringPipeline(
            umap_n_neighbors=umap_cfg.get("n_neighbors", 15),
            umap_n_components=umap_cfg.get("n_components", 10),
            umap_min_dist=umap_cfg.get("min_dist", 0.0),
            umap_metric=umap_cfg.get("metric", "cosine"),
            hdbscan_min_cluster_size=hdbscan_cfg.get("min_cluster_size", 5),
            hdbscan_min_samples=hdbscan_cfg.get("min_samples", 3),
            hdbscan_metric=hdbscan_cfg.get("metric", "euclidean"),
            hdbscan_cluster_selection_method=hdbscan_cfg.get("cluster_selection_method", "eom"),
        )
        self.entity_extractor = EntityExtractor()

    def run(self, run_date: date, **kwargs) -> dict[str, Any]:
        """Cluster all active articles and track cluster evolution."""
        self.log_start(run_date)
        stats = {"clusters_formed": 0, "noise_articles": 0, "entities_extracted": 0}

        # Get all active articles and their embeddings
        articles = self.db.get_active_articles()
        if not articles:
            self.logger.warning("No active articles to cluster")
            self.log_complete(run_date, stats)
            return stats

        # Get embeddings from vector store
        article_ids = [a.id for a in articles]
        embeddings_map = self.vector_store.get_article_embeddings(article_ids)

        # Filter to articles that have embeddings
        valid_articles = []
        valid_embeddings = []
        for article in articles:
            if article.id in embeddings_map:
                valid_articles.append(article)
                valid_embeddings.append(embeddings_map[article.id])

        if len(valid_articles) < 5:
            self.logger.warning(f"Only {len(valid_articles)} articles with embeddings — too few to cluster")
            self.log_complete(run_date, stats)
            return stats

        self.logger.info(f"Clustering {len(valid_articles)} articles")

        # Run clustering pipeline
        result = self.pipeline.cluster(valid_embeddings)
        stats["noise_articles"] = result.noise_count

        # Get previous clusters for evolution tracking
        previous_clusters = self.db.get_recent_clusters(days=7)
        previous_centroids = self.vector_store.get_cluster_centroids()

        # Build cluster objects
        clusters = []
        for label, size in result.cluster_sizes.items():
            # Get member articles for this cluster
            member_indices = [i for i, l in enumerate(result.labels) if l == label]
            member_articles = [valid_articles[i] for i in member_indices]
            member_embeddings = [valid_embeddings[i] for i in member_indices]

            # Compute centroid
            centroid = self.embedding_engine.compute_centroid(member_embeddings)

            # Extract entities from cluster articles
            article_dicts = [
                {"id": a.id, "title": a.title, "content": a.content or "", "summary": a.summary or ""}
                for a in member_articles
            ]
            entities_by_article = self.entity_extractor.extract_from_articles(article_dicts)
            top_entities = self.entity_extractor.get_top_entities(entities_by_article, top_n=10)
            stats["entities_extracted"] += sum(len(e) for e in entities_by_article.values())

            # Determine dominant category
            category_counts = Counter(a.category for a in member_articles)
            dominant_category = category_counts.most_common(1)[0][0]

            # Generate cluster label via LLM
            titles = [a.title for a in member_articles[:10]]
            summaries = [a.summary or a.title for a in member_articles[:10]]
            try:
                label_data = self.llm.label_cluster(titles, summaries)
                cluster_label = label_data.get("label", f"Cluster {label}")
                cluster_summary = label_data.get("summary", "")
            except Exception as e:
                self.log_error(f"LLM labelling failed for cluster {label}", e)
                cluster_label = f"Cluster {label}: {titles[0][:50]}"
                cluster_summary = ""

            # Determine trajectory by comparing with previous clusters
            trajectory = self._determine_trajectory(
                centroid, previous_centroids, previous_clusters, len(member_articles)
            )

            cluster = Cluster(
                label=cluster_label,
                summary=cluster_summary,
                category=dominant_category,
                first_seen=min(a.published_at for a in member_articles),
                last_updated=datetime.utcnow(),
                article_count=len(member_articles),
                trajectory=trajectory,
                key_entities=[e.name for e in top_entities],
                article_ids=[a.id for a in member_articles],
                run_date=run_date,
            )

            # Store centroid in vector store
            self.vector_store.add_cluster_centroid(
                cluster.id,
                centroid,
                {"label": cluster_label, "trajectory": trajectory.value, "article_count": len(member_articles)},
            )
            cluster.centroid_id = cluster.id

            # Persist cluster
            self.db.insert_cluster(cluster)
            clusters.append(cluster)

        stats["clusters_formed"] = len(clusters)
        self.log_complete(run_date, stats)
        return stats

    def _determine_trajectory(
        self,
        centroid: list[float],
        previous_centroids: dict[str, list[float]],
        previous_clusters: list[Cluster],
        current_size: int,
    ) -> ClusterTrajectory:
        """Determine if a cluster is emerging, growing, stable, or declining."""
        if not previous_centroids:
            return ClusterTrajectory.EMERGING

        # Find the most similar previous cluster
        best_similarity = 0.0
        best_prev_cluster = None
        for prev_cluster in previous_clusters:
            if prev_cluster.centroid_id and prev_cluster.centroid_id in previous_centroids:
                sim = self.embedding_engine.cosine_similarity(
                    centroid, previous_centroids[prev_cluster.centroid_id]
                )
                if sim > best_similarity:
                    best_similarity = sim
                    best_prev_cluster = prev_cluster

        if best_similarity < 0.5:
            return ClusterTrajectory.EMERGING

        prev_size = best_prev_cluster.article_count if best_prev_cluster else 0
        growth_ratio = current_size / max(prev_size, 1)

        if growth_ratio > 1.3:
            return ClusterTrajectory.GROWING
        elif growth_ratio < 0.7:
            return ClusterTrajectory.DECLINING
        else:
            return ClusterTrajectory.STABLE
