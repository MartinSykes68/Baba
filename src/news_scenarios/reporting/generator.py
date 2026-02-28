"""Daily report generator."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Optional

from ..core.database import Database
from ..core.models import (
    RunLog, DailyReport, ImpactDirection,
)

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generates daily summary reports in JSON and plain text."""

    def __init__(self, db: Database, reports_path: str = "data/reports"):
        self.db = db
        self.reports_path = Path(reports_path)
        self.reports_path.mkdir(parents=True, exist_ok=True)

    def generate_daily_report(
        self, run_date: date, run_log: RunLog
    ) -> str:
        """Generate a daily report and return the file path."""
        clusters = self.db.get_clusters_by_run_date(run_date)
        scenarios = self.db.get_scenarios_by_run_date(run_date)
        impacts = self.db.get_impacts_by_run_date(run_date)

        # Separate beneficiaries and at-risk companies
        beneficiaries = [
            i for i in impacts
            if i.impact_direction in (
                ImpactDirection.STRONG_POSITIVE,
                ImpactDirection.MILD_POSITIVE,
            )
        ]
        at_risk = [
            i for i in impacts
            if i.impact_direction in (
                ImpactDirection.STRONG_NEGATIVE,
                ImpactDirection.MILD_NEGATIVE,
            )
        ]

        # Sort by impact strength
        beneficiaries.sort(
            key=lambda i: 0 if i.impact_direction == ImpactDirection.STRONG_POSITIVE else 1
        )
        at_risk.sort(
            key=lambda i: 0 if i.impact_direction == ImpactDirection.STRONG_NEGATIVE else 1
        )

        report = DailyReport(
            run_date=run_date,
            run_log=run_log,
            top_clusters=clusters[:10],
            scenarios=scenarios,
            top_beneficiaries=beneficiaries[:20],
            top_at_risk=at_risk[:20],
        )

        # Write JSON report
        json_path = self.reports_path / f"report_{run_date.isoformat()}.json"
        with open(json_path, "w") as f:
            json.dump(report.model_dump(mode="json"), f, indent=2, default=str)

        # Write text summary
        text_path = self.reports_path / f"report_{run_date.isoformat()}.txt"
        with open(text_path, "w") as f:
            f.write(self._format_text_report(report))

        logger.info(f"Reports written to {json_path} and {text_path}")
        return str(json_path)

    def _format_text_report(self, report: DailyReport) -> str:
        """Format a human-readable text report."""
        lines = []
        lines.append("=" * 70)
        lines.append(f"NEWS SCENARIO ANALYSIS — Daily Report for {report.run_date}")
        lines.append("=" * 70)
        lines.append("")

        # Run statistics
        lines.append("PIPELINE STATISTICS")
        lines.append("-" * 30)
        lines.append(f"  Articles collected:  {report.run_log.articles_collected}")
        lines.append(f"  Clusters formed:     {report.run_log.clusters_formed}")
        lines.append(f"  Scenarios generated: {report.run_log.scenarios_generated}")
        lines.append(f"  Companies assessed:  {report.run_log.companies_assessed}")
        lines.append("")

        # Top clusters
        if report.top_clusters:
            lines.append("TOP NEWS CLUSTERS")
            lines.append("-" * 30)
            for i, cluster in enumerate(report.top_clusters, 1):
                trajectory_icon = {
                    "emerging": "NEW",
                    "growing": "UP",
                    "stable": "---",
                    "declining": "DOWN",
                    "expired": "END",
                }.get(cluster.trajectory.value, "?")
                lines.append(
                    f"  {i}. [{trajectory_icon}] {cluster.label} "
                    f"({cluster.article_count} articles)"
                )
                if cluster.summary:
                    lines.append(f"     {cluster.summary[:120]}")
                if cluster.key_entities:
                    lines.append(f"     Entities: {', '.join(cluster.key_entities[:5])}")
                lines.append("")

        # Scenarios
        if report.scenarios:
            lines.append("SCENARIOS")
            lines.append("-" * 30)
            for i, scenario in enumerate(report.scenarios, 1):
                lines.append(
                    f"  {i}. {scenario.title} "
                    f"[{scenario.probability.value.upper()} probability, "
                    f"confidence: {scenario.confidence:.0%}]"
                )
                lines.append(f"     Time horizon: {scenario.time_horizon}")
                lines.append(f"     {scenario.narrative[:200]}")
                if scenario.key_assumptions:
                    lines.append(f"     Assumptions: {'; '.join(scenario.key_assumptions[:3])}")
                lines.append("")

        # Companies to watch
        if report.top_beneficiaries:
            lines.append("COMPANIES LIKELY TO BENEFIT")
            lines.append("-" * 30)
            for impact in report.top_beneficiaries[:10]:
                direction = "STRONG +" if impact.impact_direction == ImpactDirection.STRONG_POSITIVE else "+"
                lines.append(
                    f"  [{direction}] {impact.company_name} ({impact.ticker}) "
                    f"[{impact.market}]"
                )
                lines.append(f"       Reason: {impact.reasoning[:100]}")
            lines.append("")

        if report.top_at_risk:
            lines.append("COMPANIES AT RISK")
            lines.append("-" * 30)
            for impact in report.top_at_risk[:10]:
                direction = "STRONG -" if impact.impact_direction == ImpactDirection.STRONG_NEGATIVE else "-"
                lines.append(
                    f"  [{direction}] {impact.company_name} ({impact.ticker}) "
                    f"[{impact.market}]"
                )
                lines.append(f"       Reason: {impact.reasoning[:100]}")
            lines.append("")

        lines.append("=" * 70)
        lines.append("End of report")
        return "\n".join(lines)
