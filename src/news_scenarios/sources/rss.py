"""RSS feed parser for BBC News, Reuters, and other feeds."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Optional

import feedparser
from dateutil import parser as dateparser

from ..core.models import Article, NewsCategory

logger = logging.getLogger(__name__)

CATEGORY_MAP = {
    "international": NewsCategory.INTERNATIONAL,
    "uk_politics": NewsCategory.UK_POLITICS,
    "business": NewsCategory.BUSINESS,
}


class RSSClient:
    """Fetch and parse articles from RSS feeds."""

    def fetch_feeds(self, feeds_config: list[dict]) -> list[Article]:
        """Fetch articles from all configured RSS feeds.

        feeds_config: list of {"name": str, "url": str, "category": str}
        """
        all_articles = []
        for feed_conf in feeds_config:
            try:
                articles = self._parse_feed(
                    name=feed_conf["name"],
                    url=feed_conf["url"],
                    category=feed_conf["category"],
                )
                all_articles.extend(articles)
                logger.info(f"RSS: fetched {len(articles)} articles from '{feed_conf['name']}'")
            except Exception as e:
                logger.error(f"RSS: failed to fetch '{feed_conf['name']}': {e}")
        return all_articles

    def _parse_feed(self, name: str, url: str, category: str) -> list[Article]:
        feed = feedparser.parse(url)
        if feed.bozo and not feed.entries:
            logger.warning(f"RSS feed '{name}' returned errors: {feed.bozo_exception}")
            return []

        articles = []
        news_category = CATEGORY_MAP.get(category, NewsCategory.INTERNATIONAL)

        for entry in feed.entries:
            article = self._parse_entry(entry, name, news_category)
            if article:
                articles.append(article)

        return articles

    def _parse_entry(
        self, entry: dict, source_name: str, category: NewsCategory
    ) -> Optional[Article]:
        link = entry.get("link", "")
        title = entry.get("title", "")
        if not link or not title:
            return None

        # Parse publication date
        published_at = datetime.utcnow()
        for date_field in ("published", "updated", "created"):
            if date_field in entry:
                try:
                    published_at = dateparser.parse(entry[date_field])
                    break
                except (ValueError, TypeError):
                    continue

        summary = entry.get("summary", entry.get("description", ""))
        content = ""
        if "content" in entry and entry["content"]:
            content = entry["content"][0].get("value", "")

        return Article(
            title=title,
            content=content[:5000] if content else None,
            summary=summary[:500] if summary else None,
            url=link,
            source="rss",
            source_name=source_name,
            category=category,
            published_at=published_at,
        )
