"""Named entity extraction using spaCy."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Optional

from ..core.models import Entity, EntityType

logger = logging.getLogger(__name__)

# Map spaCy entity labels to our EntityType
SPACY_LABEL_MAP = {
    "PERSON": EntityType.PERSON,
    "ORG": EntityType.ORG,
    "GPE": EntityType.GPE,
    "LOC": EntityType.GPE,
    "NORP": EntityType.ORG,  # Nationalities, religious/political groups
    "EVENT": EntityType.EVENT,
}

# Entity types we care about
RELEVANT_LABELS = set(SPACY_LABEL_MAP.keys())


class EntityExtractor:
    """Extract named entities from text using spaCy."""

    def __init__(self, model_name: str = "en_core_web_sm"):
        self.model_name = model_name
        self._nlp = None

    @property
    def nlp(self):
        """Lazy-load spaCy model."""
        if self._nlp is None:
            import spacy
            logger.info(f"Loading spaCy model: {self.model_name}")
            try:
                self._nlp = spacy.load(self.model_name)
            except OSError:
                logger.warning(
                    f"spaCy model '{self.model_name}' not found. "
                    f"Falling back to 'en_core_web_sm'. "
                    f"Install with: python -m spacy download {self.model_name}"
                )
                import spacy
                self._nlp = spacy.load("en_core_web_sm")
        return self._nlp

    def extract_entities(self, text: str) -> list[Entity]:
        """Extract named entities from a text string."""
        if not text:
            return []

        # Limit text length for performance
        doc = self.nlp(text[:10000])

        entity_counts: dict[tuple[str, str], int] = Counter()
        for ent in doc.ents:
            if ent.label_ in RELEVANT_LABELS:
                # Normalize entity name
                name = ent.text.strip()
                if len(name) < 2 or len(name) > 100:
                    continue
                entity_type = SPACY_LABEL_MAP[ent.label_].value
                entity_counts[(name, entity_type)] += 1

        entities = []
        for (name, entity_type), count in entity_counts.most_common():
            entities.append(
                Entity(
                    name=name,
                    entity_type=EntityType(entity_type),
                    mention_count=count,
                )
            )
        return entities

    def extract_from_articles(
        self, articles: list[dict],
    ) -> dict[str, list[Entity]]:
        """Extract entities from multiple articles.

        articles: list of {"id": str, "title": str, "content": str, "summary": str}
        Returns: {article_id: [Entity, ...]}
        """
        results = {}
        for article in articles:
            text = f"{article.get('title', '')}. {article.get('summary', '')}. {article.get('content', '')}"
            entities = self.extract_entities(text)
            results[article["id"]] = entities
        return results

    def get_top_entities(
        self, entities_by_article: dict[str, list[Entity]], top_n: int = 20
    ) -> list[Entity]:
        """Aggregate entities across articles and return the most frequent."""
        aggregated: dict[tuple[str, str], int] = Counter()
        for article_entities in entities_by_article.values():
            for entity in article_entities:
                key = (entity.name, entity.entity_type.value)
                aggregated[key] += entity.mention_count

        top_entities = []
        for (name, entity_type), count in aggregated.most_common(top_n):
            top_entities.append(
                Entity(
                    name=name,
                    entity_type=EntityType(entity_type),
                    mention_count=count,
                )
            )
        return top_entities
