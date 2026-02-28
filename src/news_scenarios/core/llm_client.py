"""LLM client abstraction for scenario generation and analysis tasks."""

from __future__ import annotations

import json
import logging
import os
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)


class LLMClient:
    """Abstraction over the Anthropic Claude API for structured analysis tasks."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response from the LLM."""
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict | list:
        """Generate a JSON response from the LLM, parsing the result."""
        response_text = self.generate(
            system_prompt=system_prompt + "\n\nYou MUST respond with valid JSON only. No markdown fences, no commentary.",
            user_prompt=user_prompt,
        )
        # Strip markdown fences if present
        text = response_text.strip()
        if text.startswith("```json"):
            text = text[7:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM JSON response: {e}\nResponse: {text[:500]}")
            raise

    def label_cluster(self, article_titles: list[str], article_summaries: list[str]) -> dict:
        """Generate a label and summary for a cluster of articles."""
        system = (
            "You are a news analyst. Given a set of related news article titles and summaries, "
            "generate a concise cluster label (5-10 words) and a brief summary (2-3 sentences) "
            "describing the overarching topic/event."
        )
        articles_text = "\n".join(
            f"- {title}: {summary}" for title, summary in zip(article_titles, article_summaries)
        )
        user = f"Articles in this cluster:\n{articles_text}"
        return self.generate_json(
            system,
            user + '\n\nRespond as: {"label": "...", "summary": "..."}',
        )

    def generate_scenarios(
        self,
        cluster_summaries: list[dict],
        entity_context: str,
        previous_scenarios: Optional[list[dict]] = None,
    ) -> list[dict]:
        """Generate forward-looking scenarios from cluster analysis."""
        system = (
            "You are a geopolitical and business analyst specialising in scenario planning. "
            "Given clusters of current news events and their entities, generate 2-4 plausible "
            "scenarios for what might happen next. Each scenario should consider supply chain "
            "and business implications.\n\n"
            "For each scenario, provide:\n"
            "- title: A concise scenario title\n"
            "- narrative: 3-5 sentence description of the scenario\n"
            "- probability: 'high', 'medium', or 'low'\n"
            "- confidence: 0.0-1.0 (your confidence in this scenario)\n"
            "- time_horizon: 'days', 'weeks', or 'months'\n"
            "- key_assumptions: list of 2-3 key assumptions\n"
            "- affected_sectors: list of GICS sectors affected\n"
            "- supply_chain_impact: brief description of supply chain effects"
        )
        clusters_text = "\n\n".join(
            f"Cluster: {c.get('label', 'Unknown')}\n"
            f"Summary: {c.get('summary', 'N/A')}\n"
            f"Trajectory: {c.get('trajectory', 'unknown')}\n"
            f"Article count: {c.get('article_count', 0)}"
            for c in cluster_summaries
        )
        user = f"Current news clusters:\n{clusters_text}\n\nKey entities:\n{entity_context}"

        if previous_scenarios:
            prev_text = "\n".join(
                f"- {s.get('title', 'Unknown')}: {s.get('narrative', '')[:100]}..."
                for s in previous_scenarios
            )
            user += f"\n\nPrevious scenarios (for continuity):\n{prev_text}"

        user += '\n\nRespond as a JSON array: [{"title": "...", ...}, ...]'
        return self.generate_json(system, user)

    def assess_company_impacts(
        self,
        scenario: dict,
        companies: list[dict],
    ) -> list[dict]:
        """Assess which companies benefit or lose from a scenario."""
        system = (
            "You are a financial analyst specialising in supply chain risk and opportunity assessment. "
            "Given a scenario and a list of companies with their sectors, assess which companies are "
            "most likely to be significantly impacted (positively or negatively).\n\n"
            "Only include companies with a non-neutral impact. For each impacted company provide:\n"
            "- ticker: company ticker symbol\n"
            "- company_name: company name\n"
            "- market: 'UK' or 'US'\n"
            "- impact_direction: 'strong_positive', 'mild_positive', 'mild_negative', or 'strong_negative'\n"
            "- impact_category: 'disruption', 'opportunity', 'cost_pressure', 'demand_shift', or 'regulatory'\n"
            "- supply_chain_node: 'raw_materials', 'manufacturing', 'logistics', 'retail', or 'services'\n"
            "- reasoning: 1-2 sentence explanation\n\n"
            "Focus on the 5-15 most significantly impacted companies. Be specific about why."
        )
        companies_text = "\n".join(
            f"- {c['ticker']} ({c['name']}): {c['sector']} / {c['industry']} [{c['market']}]"
            for c in companies[:200]  # Limit context size
        )
        user = (
            f"Scenario: {scenario.get('title', 'Unknown')}\n"
            f"Narrative: {scenario.get('narrative', '')}\n"
            f"Affected sectors: {scenario.get('affected_sectors', [])}\n"
            f"Supply chain impact: {scenario.get('supply_chain_impact', '')}\n\n"
            f"Companies to assess:\n{companies_text}"
            '\n\nRespond as a JSON array: [{"ticker": "...", ...}, ...]'
        )
        return self.generate_json(system, user)
