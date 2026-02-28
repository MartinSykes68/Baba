"""UMAP + HDBSCAN clustering pipeline for news articles."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ClusterResult:
    """Result of clustering a set of embeddings."""
    labels: list[int]  # Cluster label per item (-1 = noise)
    n_clusters: int
    noise_count: int
    cluster_sizes: dict[int, int]  # cluster_label -> count


class ClusteringPipeline:
    """UMAP dimensionality reduction + HDBSCAN density-based clustering."""

    def __init__(
        self,
        # UMAP params
        umap_n_neighbors: int = 15,
        umap_n_components: int = 10,
        umap_min_dist: float = 0.0,
        umap_metric: str = "cosine",
        # HDBSCAN params
        hdbscan_min_cluster_size: int = 5,
        hdbscan_min_samples: int = 3,
        hdbscan_metric: str = "euclidean",
        hdbscan_cluster_selection_method: str = "eom",
    ):
        self.umap_params = {
            "n_neighbors": umap_n_neighbors,
            "n_components": umap_n_components,
            "min_dist": umap_min_dist,
            "metric": umap_metric,
        }
        self.hdbscan_params = {
            "min_cluster_size": hdbscan_min_cluster_size,
            "min_samples": hdbscan_min_samples,
            "metric": hdbscan_metric,
            "cluster_selection_method": hdbscan_cluster_selection_method,
        }

    def cluster(self, embeddings: list[list[float]]) -> ClusterResult:
        """Run the full clustering pipeline on a set of embeddings.

        Steps:
        1. UMAP dimensionality reduction
        2. HDBSCAN density-based clustering
        """
        import umap
        import hdbscan

        if len(embeddings) < self.hdbscan_params["min_cluster_size"]:
            logger.warning(
                f"Too few items ({len(embeddings)}) for clustering "
                f"(min_cluster_size={self.hdbscan_params['min_cluster_size']})"
            )
            return ClusterResult(
                labels=[-1] * len(embeddings),
                n_clusters=0,
                noise_count=len(embeddings),
                cluster_sizes={},
            )

        data = np.array(embeddings)
        n_items = len(embeddings)

        # Adapt parameters to dataset size
        min_cluster_size = self.hdbscan_params["min_cluster_size"]
        min_samples = self.hdbscan_params["min_samples"]
        if n_items < 50:
            # For small datasets, lower thresholds to find clusters
            min_cluster_size = max(3, min(min_cluster_size, n_items // 5))
            min_samples = max(2, min(min_samples, min_cluster_size - 1))

        # Step 1: UMAP reduction
        n_components = min(self.umap_params["n_components"], n_items - 2)
        n_neighbors = min(self.umap_params["n_neighbors"], n_items - 1)
        if n_items < 30:
            n_neighbors = max(3, n_items // 4)
        logger.info(
            f"Running UMAP: {data.shape[1]}d → {n_components}d "
            f"({n_items} items, n_neighbors={n_neighbors})"
        )
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=self.umap_params["min_dist"],
            metric=self.umap_params["metric"],
            random_state=42,
        )
        reduced = reducer.fit_transform(data)

        # Step 2: HDBSCAN clustering
        logger.info(
            f"Running HDBSCAN: min_cluster_size={min_cluster_size}, "
            f"min_samples={min_samples}"
        )
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=self.hdbscan_params["metric"],
            cluster_selection_method=self.hdbscan_params["cluster_selection_method"],
        )
        labels = clusterer.fit_predict(reduced)

        labels_list = labels.tolist()
        unique_labels = set(labels_list)
        n_clusters = len(unique_labels - {-1})
        noise_count = labels_list.count(-1)

        cluster_sizes = {}
        for label in unique_labels:
            if label != -1:
                cluster_sizes[label] = labels_list.count(label)

        logger.info(
            f"Clustering complete: {n_clusters} clusters, "
            f"{noise_count} noise items"
        )

        return ClusterResult(
            labels=labels_list,
            n_clusters=n_clusters,
            noise_count=noise_count,
            cluster_sizes=cluster_sizes,
        )
