"""News collection agent — fetches articles from all configured sources."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

from .base import BaseAgent
from ..core.database import Database
from ..core.vector_store import VectorStore
from ..analysis.embeddings import EmbeddingEngine
from ..sources.guardian import GuardianClient
from ..sources.newsapi import NewsAPIClient
from ..sources.rss import RSSClient
from ..sources.gnews import GNewsClient
from ..core.models import Article


class CollectionAgent(BaseAgent):
    """Collects news articles from all configured sources, deduplicates, and stores them."""

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        embedding_engine: EmbeddingEngine,
        config: dict,
    ):
        super().__init__("collector")
        self.db = db
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.config = config

        # Initialize source clients based on config
        sources_cfg = config.get("news_sources", {})
        self.clients = []

        if sources_cfg.get("guardian", {}).get("enabled", False):
            guardian_cfg = sources_cfg["guardian"]
            self.guardian = GuardianClient(
                page_size=guardian_cfg.get("page_size", 50),
                max_pages=guardian_cfg.get("max_pages", 10),
            )
            self.guardian_sections = guardian_cfg.get("sections", ["politics", "business", "world"])
            self.clients.append("guardian")

        if sources_cfg.get("newsapi", {}).get("enabled", False):
            newsapi_cfg = sources_cfg["newsapi"]
            self.newsapi = NewsAPIClient(
                page_size=newsapi_cfg.get("page_size", 100),
            )
            self.newsapi_categories = newsapi_cfg.get("categories", ["business", "general"])
            self.newsapi_countries = newsapi_cfg.get("countries", ["gb", "us"])
            self.clients.append("newsapi")

        if sources_cfg.get("rss", {}).get("enabled", False):
            self.rss = RSSClient()
            self.rss_feeds = sources_cfg["rss"].get("feeds", [])
            self.clients.append("rss")

        if sources_cfg.get("gnews", {}).get("enabled", False):
            gnews_cfg = sources_cfg["gnews"]
            self.gnews = GNewsClient(
                max_results=gnews_cfg.get("max_results", 100),
            )
            self.gnews_topics = gnews_cfg.get("topics", ["world", "business"])
            self.clients.append("gnews")

    def run(self, run_date: date, **kwargs) -> dict[str, Any]:
        """Fetch articles from all sources, deduplicate, embed, and store."""
        self.log_start(run_date)
        stats = {"total_fetched": 0, "new_stored": 0, "duplicates_skipped": 0, "errors": []}

        # Fetch from each source
        all_articles: list[Article] = []

        if "guardian" in self.clients:
            try:
                from_date = run_date - timedelta(days=1)
                articles = self.guardian.fetch_articles(
                    sections=self.guardian_sections,
                    from_date=from_date,
                    to_date=run_date,
                )
                all_articles.extend(articles)
                self.logger.info(f"Guardian: {len(articles)} articles fetched")
            except Exception as e:
                stats["errors"].append(f"Guardian: {e}")
                self.log_error("Guardian fetch failed", e)

        if "newsapi" in self.clients:
            try:
                articles = self.newsapi.fetch_top_headlines(
                    categories=self.newsapi_categories,
                    countries=self.newsapi_countries,
                )
                all_articles.extend(articles)
                self.logger.info(f"NewsAPI: {len(articles)} articles fetched")
            except Exception as e:
                stats["errors"].append(f"NewsAPI: {e}")
                self.log_error("NewsAPI fetch failed", e)

        if "rss" in self.clients:
            try:
                articles = self.rss.fetch_feeds(self.rss_feeds)
                all_articles.extend(articles)
                self.logger.info(f"RSS: {len(articles)} articles fetched")
            except Exception as e:
                stats["errors"].append(f"RSS: {e}")
                self.log_error("RSS fetch failed", e)

        if "gnews" in self.clients:
            try:
                articles = self.gnews.fetch_articles(topics=self.gnews_topics)
                all_articles.extend(articles)
                self.logger.info(f"GNews: {len(articles)} articles fetched")
            except Exception as e:
                stats["errors"].append(f"GNews: {e}")
                self.log_error("GNews fetch failed", e)

        stats["total_fetched"] = len(all_articles)

        # Deduplicate and store
        new_articles = []
        for article in all_articles:
            # Set expiry
            article.expires_at = article.published_at + timedelta(days=30)

            if self.db.url_exists(article.url):
                stats["duplicates_skipped"] += 1
                continue

            if self.db.insert_article(article):
                new_articles.append(article)
                stats["new_stored"] += 1
            else:
                stats["duplicates_skipped"] += 1

        # Generate and store embeddings for new articles
        if new_articles:
            self._embed_articles(new_articles)

        self.log_complete(run_date, stats)
        return stats

    def _embed_articles(self, articles: list[Article]):
        """Generate embeddings for articles and store in vector store."""
        texts = [
            f"{a.title}. {a.summary or ''}" for a in articles
        ]
        embeddings = self.embedding_engine.embed_batch(texts)

        ids = [a.id for a in articles]
        metadatas = [
            {
                "source": a.source,
                "category": a.category.value,
                "published_at": a.published_at.isoformat(),
            }
            for a in articles
        ]

        self.vector_store.add_article_embeddings_batch(ids, embeddings, metadatas)

        # Update article records with embedding IDs
        for article in articles:
            self.db.update_article_embedding(article.id, article.id)
