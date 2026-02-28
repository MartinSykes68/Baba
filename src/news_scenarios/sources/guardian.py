"""The Guardian Open Platform API client."""

from __future__ import annotations

import logging
import os
from datetime import datetime, date
from typing import Optional

import requests

from ..core.models import Article, NewsCategory

logger = logging.getLogger(__name__)

GUARDIAN_BASE_URL = "https://content.guardianapis.com"

SECTION_TO_CATEGORY = {
    "politics": NewsCategory.UK_POLITICS,
    "business": NewsCategory.BUSINESS,
    "world": NewsCategory.INTERNATIONAL,
    "uk-news": NewsCategory.UK_POLITICS,
    "global-development": NewsCategory.INTERNATIONAL,
    "technology": NewsCategory.BUSINESS,
}


class GuardianClient:
    """Client for The Guardian's Open Platform API."""

    def __init__(self, api_key: Optional[str] = None, page_size: int = 50, max_pages: int = 10):
        self.api_key = api_key or os.environ.get("GUARDIAN_API_KEY", "test")
        self.page_size = page_size
        self.max_pages = max_pages
        self.session = requests.Session()

    def fetch_articles(
        self,
        sections: list[str],
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
    ) -> list[Article]:
        """Fetch articles from specified Guardian sections."""
        all_articles = []
        for section in sections:
            try:
                articles = self._fetch_section(section, from_date, to_date)
                all_articles.extend(articles)
                logger.info(f"Guardian: fetched {len(articles)} articles from '{section}'")
            except Exception as e:
                logger.error(f"Guardian: failed to fetch section '{section}': {e}")
        return all_articles

    def _fetch_section(
        self,
        section: str,
        from_date: Optional[date] = None,
        to_date: Optional[date] = None,
    ) -> list[Article]:
        articles = []
        for page in range(1, self.max_pages + 1):
            params = {
                "api-key": self.api_key,
                "section": section,
                "page-size": self.page_size,
                "page": page,
                "show-fields": "bodyText,trailText,thumbnail",
                "order-by": "newest",
            }
            if from_date:
                params["from-date"] = from_date.isoformat()
            if to_date:
                params["to-date"] = to_date.isoformat()

            resp = self.session.get(f"{GUARDIAN_BASE_URL}/search", params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json().get("response", {})

            results = data.get("results", [])
            if not results:
                break

            for item in results:
                article = self._parse_article(item, section)
                if article:
                    articles.append(article)

            # Stop if we've retrieved all available pages
            total_pages = data.get("pages", 1)
            if page >= total_pages:
                break

        return articles

    def _parse_article(self, item: dict, section: str) -> Optional[Article]:
        fields = item.get("fields", {})
        web_url = item.get("webUrl", "")
        if not web_url:
            return None

        published_str = item.get("webPublicationDate", "")
        try:
            published_at = datetime.fromisoformat(published_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            published_at = datetime.utcnow()

        category = SECTION_TO_CATEGORY.get(section, NewsCategory.INTERNATIONAL)
        content = fields.get("bodyText", "")
        summary = fields.get("trailText", "")

        return Article(
            title=item.get("webTitle", "Untitled"),
            content=content[:5000] if content else None,  # Limit content size
            summary=summary[:500] if summary else None,
            url=web_url,
            source="guardian",
            source_name="The Guardian",
            category=category,
            published_at=published_at,
        )
