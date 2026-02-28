"""LLM client abstraction for scenario generation and analysis tasks."""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from typing import Optional

logger = logging.getLogger(__name__)


class LLMClient:
    """Abstraction over the Anthropic Claude API for structured analysis tasks.

    Falls back to heuristic-based analysis when no API key is available.
    """

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.client = None

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if api_key:
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key)
            logger.info("LLM client initialised with Anthropic API")
        else:
            logger.warning(
                "ANTHROPIC_API_KEY not set — using heuristic fallback mode. "
                "Set the key for full LLM-powered analysis."
            )

    @property
    def is_available(self) -> bool:
        return self.client is not None

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response from the LLM."""
        if not self.client:
            raise RuntimeError("LLM not available — no API key configured")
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
        if self.is_available:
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
        else:
            return self._heuristic_label_cluster(article_titles, article_summaries)

    def _heuristic_label_cluster(
        self, titles: list[str], summaries: list[str]
    ) -> dict:
        """Fallback cluster labelling using word frequency."""
        # Use the most common significant words from titles as the label
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
            "have", "has", "had", "do", "does", "did", "will", "would", "could",
            "should", "may", "might", "shall", "can", "to", "of", "in", "for",
            "on", "with", "at", "by", "from", "as", "into", "through", "during",
            "before", "after", "above", "below", "between", "and", "but", "or",
            "not", "no", "nor", "so", "yet", "both", "either", "neither", "each",
            "every", "all", "any", "few", "more", "most", "other", "some", "such",
            "than", "too", "very", "just", "about", "up", "out", "off", "over",
            "under", "again", "further", "then", "once", "here", "there", "when",
            "where", "why", "how", "what", "which", "who", "whom", "this", "that",
            "these", "those", "it", "its", "he", "she", "they", "them", "his",
            "her", "their", "we", "our", "you", "your", "my", "i", "me", "us",
            "says", "said", "new", "also", "like", "-", "–", "'s", "say",
        }
        words = []
        for title in titles:
            for word in title.lower().split():
                cleaned = word.strip(".,!?:;\"'()[]{}—")
                if cleaned and len(cleaned) > 2 and cleaned not in stopwords:
                    words.append(cleaned)

        word_counts = Counter(words)
        top_words = [w for w, _ in word_counts.most_common(6)]
        label = " ".join(top_words[:6]).title() if top_words else titles[0][:50]

        # Use the first title + summary as the cluster summary
        summary = titles[0]
        if summaries and summaries[0]:
            summary = summaries[0][:200]

        return {"label": label, "summary": summary}

    def generate_scenarios(
        self,
        cluster_summaries: list[dict],
        entity_context: str,
        previous_scenarios: Optional[list[dict]] = None,
    ) -> list[dict]:
        """Generate forward-looking scenarios from cluster analysis."""
        if self.is_available:
            return self._llm_generate_scenarios(
                cluster_summaries, entity_context, previous_scenarios
            )
        else:
            return self._heuristic_generate_scenarios(cluster_summaries, entity_context)

    def _llm_generate_scenarios(
        self,
        cluster_summaries: list[dict],
        entity_context: str,
        previous_scenarios: Optional[list[dict]] = None,
    ) -> list[dict]:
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

    def _heuristic_generate_scenarios(
        self,
        cluster_summaries: list[dict],
        entity_context: str,
    ) -> list[dict]:
        """Fallback scenario generation based on cluster properties."""
        scenarios = []
        trajectory_prob = {
            "emerging": "medium",
            "growing": "high",
            "stable": "medium",
            "declining": "low",
        }
        trajectory_conf = {
            "emerging": 0.3,
            "growing": 0.5,
            "stable": 0.4,
            "declining": 0.2,
        }

        # Determine category-to-sector mapping
        category_sectors = {
            "international": ["Energy", "Materials", "Industrials"],
            "uk_politics": ["Financials", "Real Estate", "Utilities"],
            "business": ["Information Technology", "Consumer Discretionary", "Communication Services"],
        }

        for cluster in cluster_summaries[:4]:
            label = cluster.get("label", "Unknown Event")
            summary = cluster.get("summary", "No details available")
            trajectory = cluster.get("trajectory", "stable")
            category = cluster.get("category", "international")
            article_count = cluster.get("article_count", 0)
            entities = cluster.get("key_entities", [])

            prob = trajectory_prob.get(trajectory, "medium")
            conf = trajectory_conf.get(trajectory, 0.3)
            # Boost confidence for larger clusters
            if article_count > 20:
                conf = min(conf + 0.2, 0.8)
            elif article_count > 10:
                conf = min(conf + 0.1, 0.7)

            affected_sectors = category_sectors.get(category, ["Industrials"])
            entities_str = ", ".join(entities[:5]) if entities else "various actors"

            scenario = {
                "title": f"Continued development: {label}",
                "narrative": (
                    f"Based on {article_count} recent articles about '{label}', "
                    f"this cluster is currently {trajectory}. {summary} "
                    f"Key entities involved include {entities_str}. "
                    f"This trend is likely to continue in the near term, "
                    f"potentially affecting {', '.join(affected_sectors)} sectors."
                ),
                "probability": prob,
                "confidence": conf,
                "time_horizon": "weeks" if trajectory in ("emerging", "growing") else "months",
                "key_assumptions": [
                    "Current trend trajectory continues",
                    "No major external shocks alter the direction",
                    f"Key actors ({entities_str}) maintain current positions",
                ],
                "affected_sectors": affected_sectors,
                "supply_chain_impact": (
                    f"Potential disruption or shift in {', '.join(affected_sectors)} "
                    f"supply chains depending on the evolution of {label.lower()}"
                ),
            }
            scenarios.append(scenario)

        return scenarios

    def assess_company_impacts(
        self,
        scenario: dict,
        companies: list[dict],
    ) -> list[dict]:
        """Assess which companies benefit or lose from a scenario."""
        if self.is_available:
            return self._llm_assess_impacts(scenario, companies)
        else:
            return self._heuristic_assess_impacts(scenario, companies)

    def _llm_assess_impacts(self, scenario: dict, companies: list[dict]) -> list[dict]:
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
            for c in companies[:200]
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

    def _heuristic_assess_impacts(
        self, scenario: dict, companies: list[dict]
    ) -> list[dict]:
        """Fallback impact assessment based on sector matching."""
        affected_sectors = set(scenario.get("affected_sectors", []))
        if not affected_sectors:
            return []

        impacts = []
        narrative = scenario.get("narrative", "").lower()
        title = scenario.get("title", "").lower()

        # Determine sentiment from keywords
        negative_keywords = {
            "disruption", "tension", "conflict", "decline", "crisis", "risk",
            "sanctions", "tariff", "war", "recession", "inflation", "shortage",
        }
        positive_keywords = {
            "growth", "opportunity", "investment", "expansion", "recovery",
            "innovation", "demand", "boost", "benefit", "gain",
        }
        combined_text = f"{title} {narrative}"
        neg_count = sum(1 for w in negative_keywords if w in combined_text)
        pos_count = sum(1 for w in positive_keywords if w in combined_text)

        if neg_count > pos_count:
            default_direction = "mild_negative"
            default_category = "disruption"
        elif pos_count > neg_count:
            default_direction = "mild_positive"
            default_category = "opportunity"
        else:
            default_direction = "mild_negative"
            default_category = "disruption"

        for company in companies:
            if company["sector"] in affected_sectors:
                impacts.append({
                    "ticker": company["ticker"],
                    "company_name": company["name"],
                    "market": company["market"],
                    "impact_direction": default_direction,
                    "impact_category": default_category,
                    "supply_chain_node": "services",
                    "reasoning": (
                        f"{company['name']} operates in the {company['sector']} sector "
                        f"which is identified as affected by this scenario."
                    ),
                })

        return impacts[:15]
