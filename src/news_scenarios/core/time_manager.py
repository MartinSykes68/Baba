"""Time management for the rolling 30-day window and relevance decay."""

from __future__ import annotations

import logging
import math
from datetime import datetime, date, timedelta

from .database import Database
from .vector_store import VectorStore

logger = logging.getLogger(__name__)


class TimeManager:
    """Manages the temporal aspects of the news analysis system.

    - Enforces a 30-day rolling window
    - Calculates relevance decay scores
    - Expires old articles, clusters, and scenarios
    """

    def __init__(
        self,
        db: Database,
        vector_store: VectorStore,
        window_days: int = 30,
        decay_rate: float = 0.05,
    ):
        self.db = db
        self.vector_store = vector_store
        self.window_days = window_days
        self.decay_rate = decay_rate

    def relevance_score(self, base_score: float, days_old: int) -> float:
        """Calculate time-decayed relevance score.

        A 7-day-old item retains ~70% relevance (at decay_rate=0.05).
        A 20-day-old item retains ~37%.
        A 30-day-old item retains ~22%.
        """
        if days_old < 0:
            days_old = 0
        return base_score * math.exp(-self.decay_rate * days_old)

    def run_daily_cleanup(self) -> dict:
        """Execute the daily cleanup cycle.

        Returns statistics about what was cleaned up.
        """
        today = date.today()
        cutoff_dt = datetime.combine(today - timedelta(days=self.window_days), datetime.min.time())
        cutoff_date = today - timedelta(days=self.window_days)

        stats = {
            "articles_expired": 0,
            "scenarios_expired": 0,
            "cutoff_date": cutoff_date.isoformat(),
        }

        # Expire old articles
        expired_count = self.db.expire_old_articles(cutoff_dt)
        stats["articles_expired"] = expired_count
        if expired_count > 0:
            logger.info(f"Expired {expired_count} articles older than {cutoff_date}")

        # Expire old scenarios
        self.db.expire_old_scenarios(cutoff_date)
        logger.info(f"Expired scenarios older than {cutoff_date}")

        # Clean up vector store — remove embeddings for expired articles
        expired_articles = self.db.conn.execute(
            "SELECT id FROM articles WHERE is_active = 0 AND embedding_id IS NOT NULL"
        ).fetchall()
        expired_ids = [row["id"] for row in expired_articles]
        if expired_ids:
            self.vector_store.remove_articles(expired_ids)
            logger.info(f"Removed {len(expired_ids)} expired embeddings from vector store")

        active_count = self.db.get_article_count(active_only=True)
        total_count = self.db.get_article_count(active_only=False)
        logger.info(
            f"After cleanup: {active_count} active articles, "
            f"{total_count} total articles"
        )

        return stats

    def get_article_age_days(self, published_at: datetime) -> int:
        """Calculate how many days old an article is."""
        delta = datetime.utcnow() - published_at
        return max(0, delta.days)

    def is_within_window(self, published_at: datetime) -> bool:
        """Check if an article falls within the active window."""
        age = self.get_article_age_days(published_at)
        return age <= self.window_days
