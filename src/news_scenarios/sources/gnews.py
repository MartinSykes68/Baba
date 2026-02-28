"""GNews API client for supplementary news coverage."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Optional

import requests

from ..core.models import Article, NewsCategory

logger = logging.getLogger(__name__)

GNEWS_BASE_URL = "https://gnews.io/api/v4"

TOPIC_MAP = {
    "world": NewsCategory.INTERNATIONAL,
    "business": NewsCategory.BUSINESS,
    "nation": NewsCategory.UK_POLITICS,
}


class GNewsClient:
    """Client for the GNews API."""

    def __init__(self, api_key: Optional[str] = None, max_results: int = 100):
        self.api_key = api_key or os.environ.get("GNEWS_API_KEY", "")
        self.max_results = max_results
        self.session = requests.Session()

    def fetch_articles(self, topics: list[str], language: str = "en") -> list[Article]:
        """Fetch top articles for given topics."""
        all_articles = []
        for topic in topics:
            try:
                articles = self._fetch_topic(topic, language)
                all_articles.extend(articles)
                logger.info(f"GNews: fetched {len(articles)} articles for topic '{topic}'")
            except Exception as e:
                logger.error(f"GNews: failed to fetch topic '{topic}': {e}")
        return all_articles

    def _fetch_topic(self, topic: str, language: str) -> list[Article]:
        params = {
            "apikey": self.api_key,
            "topic": topic,
            "lang": language,
            "max": min(self.max_results, 100),
        }
        resp = self.session.get(
            f"{GNEWS_BASE_URL}/top-headlines", params=params, timeout=30
        )
        resp.raise_for_status()
        data = resp.json()

        articles = []
        for item in data.get("articles", []):
            article = self._parse_article(item, topic)
            if article:
                articles.append(article)
        return articles

    def _parse_article(self, item: dict, topic: str) -> Optional[Article]:
        url = item.get("url", "")
        title = item.get("title", "")
        if not url or not title:
            return None

        published_str = item.get("publishedAt", "")
        try:
            published_at = datetime.fromisoformat(published_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            published_at = datetime.utcnow()

        source_name = item.get("source", {}).get("name", "Unknown")
        category = TOPIC_MAP.get(topic, NewsCategory.INTERNATIONAL)

        return Article(
            title=title,
            content=item.get("content", "")[:5000] or None,
            summary=item.get("description", "")[:500] or None,
            url=url,
            source="gnews",
            source_name=source_name,
            category=category,
            published_at=published_at,
        )
