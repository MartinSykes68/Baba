"""Scenario generation agent — creates forward-looking scenarios from cluster analysis."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from .base import BaseAgent
from ..core.database import Database
from ..core.llm_client import LLMClient
from ..core.models import Scenario, ScenarioProbability, ScenarioStatus
from ..analysis.relationships import RelationshipDetector


class ScenarioAgent(BaseAgent):
    """Analyses cluster patterns and generates forward-looking scenarios."""

    def __init__(
        self,
        db: Database,
        llm: LLMClient,
        relationship_detector: RelationshipDetector,
    ):
        super().__init__("scenario_generator")
        self.db = db
        self.llm = llm
        self.relationship_detector = relationship_detector

    def run(self, run_date: date, **kwargs) -> dict[str, Any]:
        """Generate scenarios based on today's clusters."""
        self.log_start(run_date)
        stats = {"scenarios_generated": 0, "clusters_analysed": 0, "errors": []}

        # Get today's clusters
        clusters = self.db.get_clusters_by_run_date(run_date)
        if not clusters:
            self.logger.warning("No clusters available for scenario generation")
            self.log_complete(run_date, stats)
            return stats

        # Sort by significance (article count * trajectory weight)
        trajectory_weights = {
            "emerging": 1.5,
            "growing": 1.3,
            "stable": 1.0,
            "declining": 0.5,
            "expired": 0.0,
        }
        significant_clusters = sorted(
            clusters,
            key=lambda c: c.article_count * trajectory_weights.get(c.trajectory.value, 1.0),
            reverse=True,
        )[:15]  # Top 15 most significant clusters

        stats["clusters_analysed"] = len(significant_clusters)

        # Build cluster summaries for LLM
        cluster_summaries = []
        for cluster in significant_clusters:
            cluster_summaries.append({
                "id": cluster.id,
                "label": cluster.label,
                "summary": cluster.summary,
                "trajectory": cluster.trajectory.value,
                "article_count": cluster.article_count,
                "key_entities": cluster.key_entities,
                "category": cluster.category.value if cluster.category else "unknown",
            })

        # Build entity context
        all_entities = set()
        for cluster in significant_clusters:
            all_entities.update(cluster.key_entities[:5])
        entity_context = ", ".join(sorted(all_entities)[:50])

        # Get previous scenarios for continuity
        previous_scenarios = self.db.get_active_scenarios()
        prev_scenario_dicts = [
            {"title": s.title, "narrative": s.narrative, "probability": s.probability.value}
            for s in previous_scenarios[:10]
        ]

        # Generate scenarios via LLM
        try:
            raw_scenarios = self.llm.generate_scenarios(
                cluster_summaries=cluster_summaries,
                entity_context=entity_context,
                previous_scenarios=prev_scenario_dicts if prev_scenario_dicts else None,
            )
        except Exception as e:
            self.log_error("LLM scenario generation failed", e)
            stats["errors"].append(str(e))
            self.log_complete(run_date, stats)
            return stats

        # Supersede previous active scenarios
        self.db.supersede_scenarios(run_date)

        # Parse and store scenarios
        for raw in raw_scenarios:
            try:
                scenario = self._parse_scenario(raw, run_date, significant_clusters)
                self.db.insert_scenario(scenario)
                stats["scenarios_generated"] += 1
            except Exception as e:
                self.log_error(f"Failed to parse scenario: {e}", e)
                stats["errors"].append(str(e))

        self.log_complete(run_date, stats)
        return stats

    def _parse_scenario(
        self, raw: dict, run_date: date, source_clusters: list
    ) -> Scenario:
        """Parse a raw LLM scenario response into a Scenario model."""
        probability_map = {
            "high": ScenarioProbability.HIGH,
            "medium": ScenarioProbability.MEDIUM,
            "low": ScenarioProbability.LOW,
        }

        confidence = raw.get("confidence", 0.5)
        if isinstance(confidence, str):
            try:
                confidence = float(confidence)
            except ValueError:
                confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        # Link scenario to source clusters
        source_cluster_ids = [c.id for c in source_clusters[:5]]

        return Scenario(
            title=raw.get("title", "Untitled Scenario"),
            narrative=raw.get("narrative", ""),
            probability=probability_map.get(
                raw.get("probability", "medium").lower(),
                ScenarioProbability.MEDIUM,
            ),
            confidence=confidence,
            time_horizon=raw.get("time_horizon", "weeks"),
            key_assumptions=raw.get("key_assumptions", []),
            source_cluster_ids=source_cluster_ids,
            run_date=run_date,
            status=ScenarioStatus.ACTIVE,
        )
