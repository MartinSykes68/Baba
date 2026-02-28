"""NewsAPI.org client for broad international news coverage."""

from __future__ import annotations

import logging
import os
from datetime import datetime, date, timedelta
from typing import Optional

import requests

from ..core.models import Article, NewsCategory

logger = logging.getLogger(__name__)

NEWSAPI_BASE_URL = "https://newsapi.org/v2"

CATEGORY_MAP = {
    "business": NewsCategory.BUSINESS,
    "general": NewsCategory.INTERNATIONAL,
    "technology": NewsCategory.BUSINESS,
    "politics": NewsCategory.UK_POLITICS,
}


class NewsAPIClient:
    """Client for NewsAPI.org."""

    def __init__(self, api_key: Optional[str] = None, page_size: int = 100):
        self.api_key = api_key or os.environ.get("NEWSAPI_KEY", "")
        self.page_size = page_size
        self.session = requests.Session()

    def fetch_top_headlines(
        self,
        categories: list[str],
        countries: list[str],
    ) -> list[Article]:
        """Fetch top headlines for given categories and countries."""
        all_articles = []
        for country in countries:
            for category in categories:
                try:
                    articles = self._fetch_headlines(category, country)
                    all_articles.extend(articles)
                    logger.info(
                        f"NewsAPI: fetched {len(articles)} headlines "
                        f"for {category}/{country}"
                    )
                except Exception as e:
                    logger.error(f"NewsAPI: failed {category}/{country}: {e}")
        return all_articles

    def fetch_everything(
        self,
        query: str,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
        language: str = "en",
    ) -> list[Article]:
        """Search all articles matching a query."""
        params = {
            "apiKey": self.api_key,
            "q": query,
            "language": language,
            "pageSize": self.page_size,
            "sortBy": "publishedAt",
        }
        if from_date:
            params["from"] = from_date.isoformat()
        if to_date:
            params["to"] = to_date.isoformat()

        try:
            resp = self.session.get(
                f"{NEWSAPI_BASE_URL}/everything", params=params, timeout=30
            )
            resp.raise_for_status()
            data = resp.json()
            return [
                a for item in data.get("articles", [])
                if (a := self._parse_article(item, "general")) is not None
            ]
        except Exception as e:
            logger.error(f"NewsAPI everything search failed: {e}")
            return []

    def _fetch_headlines(self, category: str, country: str) -> list[Article]:
        params = {
            "apiKey": self.api_key,
            "category": category,
            "country": country,
            "pageSize": self.page_size,
        }
        resp = self.session.get(
            f"{NEWSAPI_BASE_URL}/top-headlines", params=params, timeout=30
        )
        resp.raise_for_status()
        data = resp.json()

        articles = []
        for item in data.get("articles", []):
            article = self._parse_article(item, category)
            if article:
                articles.append(article)
        return articles

    def _parse_article(self, item: dict, category: str) -> Optional[Article]:
        url = item.get("url", "")
        title = item.get("title", "")
        if not url or not title or title == "[Removed]":
            return None

        published_str = item.get("publishedAt", "")
        try:
            published_at = datetime.fromisoformat(published_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            published_at = datetime.utcnow()

        source_name = item.get("source", {}).get("name", "Unknown")
        content = item.get("content", "")
        description = item.get("description", "")

        news_category = CATEGORY_MAP.get(category, NewsCategory.INTERNATIONAL)

        return Article(
            title=title,
            content=content[:5000] if content else None,
            summary=description[:500] if description else None,
            url=url,
            source="newsapi",
            source_name=source_name,
            category=news_category,
            published_at=published_at,
        )
