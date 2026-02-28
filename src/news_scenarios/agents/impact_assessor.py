"""Impact assessment agent — maps scenarios to company impacts."""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any

from .base import BaseAgent
from ..core.database import Database
from ..core.llm_client import LLMClient
from ..core.models import (
    CompanyImpact, Company, ImpactDirection, ImpactCategory, SupplyChainNode,
)

logger = logging.getLogger(__name__)


class ImpactAgent(BaseAgent):
    """Assesses the impact of scenarios on UK and US listed companies."""

    def __init__(
        self,
        db: Database,
        llm: LLMClient,
        companies_dir: str = "config/companies",
    ):
        super().__init__("impact_assessor")
        self.db = db
        self.llm = llm
        self.companies = self._load_companies(companies_dir)

    def _load_companies(self, companies_dir: str) -> list[Company]:
        """Load company universes from JSON files."""
        companies = []
        base_path = Path(companies_dir)

        for filepath in base_path.glob("*.json"):
            try:
                with open(filepath) as f:
                    data = json.load(f)
                for item in data:
                    companies.append(Company(**item))
            except Exception as e:
                logger.warning(f"Failed to load companies from {filepath}: {e}")

        if not companies:
            logger.warning(
                f"No company data found in {companies_dir}. "
                "Using built-in sector representatives."
            )
            companies = self._get_default_companies()

        logger.info(f"Loaded {len(companies)} companies for impact assessment")
        return companies

    def _get_default_companies(self) -> list[Company]:
        """Minimal set of representative companies for each major sector."""
        return [
            # US - Major sector representatives
            Company(name="Apple", ticker="AAPL", market="US", sector="Information Technology", industry="Technology Hardware"),
            Company(name="Microsoft", ticker="MSFT", market="US", sector="Information Technology", industry="Systems Software"),
            Company(name="Amazon", ticker="AMZN", market="US", sector="Consumer Discretionary", industry="Internet Retail"),
            Company(name="JPMorgan Chase", ticker="JPM", market="US", sector="Financials", industry="Diversified Banks"),
            Company(name="ExxonMobil", ticker="XOM", market="US", sector="Energy", industry="Integrated Oil & Gas"),
            Company(name="Chevron", ticker="CVX", market="US", sector="Energy", industry="Integrated Oil & Gas"),
            Company(name="UnitedHealth", ticker="UNH", market="US", sector="Health Care", industry="Managed Health Care"),
            Company(name="Johnson & Johnson", ticker="JNJ", market="US", sector="Health Care", industry="Pharmaceuticals"),
            Company(name="Procter & Gamble", ticker="PG", market="US", sector="Consumer Staples", industry="Household Products"),
            Company(name="Walmart", ticker="WMT", market="US", sector="Consumer Staples", industry="Hypermarkets"),
            Company(name="Tesla", ticker="TSLA", market="US", sector="Consumer Discretionary", industry="Automobile Manufacturers"),
            Company(name="NVIDIA", ticker="NVDA", market="US", sector="Information Technology", industry="Semiconductors"),
            Company(name="Boeing", ticker="BA", market="US", sector="Industrials", industry="Aerospace & Defense"),
            Company(name="Caterpillar", ticker="CAT", market="US", sector="Industrials", industry="Construction Machinery"),
            Company(name="NextEra Energy", ticker="NEE", market="US", sector="Utilities", industry="Electric Utilities"),
            Company(name="Prologis", ticker="PLD", market="US", sector="Real Estate", industry="Industrial REITs"),
            Company(name="Freeport-McMoRan", ticker="FCX", market="US", sector="Materials", industry="Copper"),
            Company(name="Meta Platforms", ticker="META", market="US", sector="Communication Services", industry="Interactive Media"),
            Company(name="Alphabet", ticker="GOOGL", market="US", sector="Communication Services", industry="Interactive Media"),
            Company(name="Lockheed Martin", ticker="LMT", market="US", sector="Industrials", industry="Aerospace & Defense"),
            # UK - Major sector representatives
            Company(name="Shell", ticker="SHEL.L", market="UK", sector="Energy", industry="Integrated Oil & Gas"),
            Company(name="BP", ticker="BP.L", market="UK", sector="Energy", industry="Integrated Oil & Gas"),
            Company(name="HSBC", ticker="HSBA.L", market="UK", sector="Financials", industry="Diversified Banks"),
            Company(name="Barclays", ticker="BARC.L", market="UK", sector="Financials", industry="Diversified Banks"),
            Company(name="AstraZeneca", ticker="AZN.L", market="UK", sector="Health Care", industry="Pharmaceuticals"),
            Company(name="GSK", ticker="GSK.L", market="UK", sector="Health Care", industry="Pharmaceuticals"),
            Company(name="Unilever", ticker="ULVR.L", market="UK", sector="Consumer Staples", industry="Household Products"),
            Company(name="Tesco", ticker="TSCO.L", market="UK", sector="Consumer Staples", industry="Food Retail"),
            Company(name="BAE Systems", ticker="BA.L", market="UK", sector="Industrials", industry="Aerospace & Defense"),
            Company(name="Rolls-Royce", ticker="RR.L", market="UK", sector="Industrials", industry="Aerospace & Defense"),
            Company(name="Rio Tinto", ticker="RIO.L", market="UK", sector="Materials", industry="Diversified Metals & Mining"),
            Company(name="BT Group", ticker="BT-A.L", market="UK", sector="Communication Services", industry="Integrated Telecom"),
            Company(name="National Grid", ticker="NG.L", market="UK", sector="Utilities", industry="Multi-Utilities"),
            Company(name="Rightmove", ticker="RMV.L", market="UK", sector="Real Estate", industry="Real Estate Services"),
            Company(name="ARM Holdings", ticker="ARM.L", market="UK", sector="Information Technology", industry="Semiconductors"),
            Company(name="Burberry", ticker="BRBY.L", market="UK", sector="Consumer Discretionary", industry="Apparel & Luxury"),
        ]

    def run(self, run_date: date, **kwargs) -> dict[str, Any]:
        """Assess company impacts for all active scenarios."""
        self.log_start(run_date)
        stats = {"companies_assessed": 0, "scenarios_processed": 0, "errors": []}

        scenarios = self.db.get_scenarios_by_run_date(run_date)
        if not scenarios:
            self.logger.warning("No scenarios to assess")
            self.log_complete(run_date, stats)
            return stats

        # Prepare company data for LLM
        company_dicts = [
            {
                "ticker": c.ticker,
                "name": c.name,
                "market": c.market,
                "sector": c.sector,
                "industry": c.industry,
            }
            for c in self.companies
        ]

        for scenario in scenarios:
            try:
                # Infer affected sectors from narrative text
                all_sectors = {
                    "Energy", "Materials", "Industrials", "Consumer Discretionary",
                    "Consumer Staples", "Health Care", "Financials",
                    "Information Technology", "Communication Services",
                    "Utilities", "Real Estate",
                }
                narrative_lower = scenario.narrative.lower()
                sector_keywords = {
                    "Energy": ["oil", "gas", "energy", "fuel", "petroleum", "opec"],
                    "Materials": ["mining", "metals", "steel", "rubber", "materials", "rare earth", "copper"],
                    "Industrials": ["manufacturing", "defence", "defense", "aerospace", "industrial", "factory", "automotive"],
                    "Consumer Discretionary": ["retail", "consumer", "luxury", "automotive", "tesla"],
                    "Consumer Staples": ["food", "household", "consumer staple", "supermarket", "grocery"],
                    "Health Care": ["health", "pharma", "medical", "drug", "hospital"],
                    "Financials": ["bank", "financial", "insurance", "interest rate", "monetary"],
                    "Information Technology": ["tech", "semiconductor", "chip", "software", "nvidia", "ai"],
                    "Communication Services": ["telecom", "media", "communication"],
                    "Utilities": ["utility", "electricity", "power", "grid", "national grid"],
                    "Real Estate": ["property", "real estate", "housing", "construction"],
                }
                affected = []
                for sector, keywords in sector_keywords.items():
                    if any(kw in narrative_lower for kw in keywords):
                        affected.append(sector)
                if not affected:
                    affected = ["Industrials"]  # Default fallback

                scenario_dict = {
                    "title": scenario.title,
                    "narrative": scenario.narrative,
                    "probability": scenario.probability.value,
                    "time_horizon": scenario.time_horizon,
                    "affected_sectors": affected,
                    "supply_chain_impact": "",
                }

                raw_impacts = self.llm.assess_company_impacts(scenario_dict, company_dicts)

                for raw in raw_impacts:
                    try:
                        impact = self._parse_impact(raw, scenario.id, run_date)
                        self.db.insert_company_impact(impact)
                        stats["companies_assessed"] += 1
                    except Exception as e:
                        self.log_error(f"Failed to parse impact: {e}", e)

                stats["scenarios_processed"] += 1
            except Exception as e:
                self.log_error(f"Impact assessment failed for scenario '{scenario.title}'", e)
                stats["errors"].append(str(e))

        self.log_complete(run_date, stats)
        return stats

    def _parse_impact(self, raw: dict, scenario_id: str, run_date: date) -> CompanyImpact:
        """Parse a raw LLM impact assessment into a CompanyImpact model."""
        direction_map = {
            "strong_positive": ImpactDirection.STRONG_POSITIVE,
            "mild_positive": ImpactDirection.MILD_POSITIVE,
            "neutral": ImpactDirection.NEUTRAL,
            "mild_negative": ImpactDirection.MILD_NEGATIVE,
            "strong_negative": ImpactDirection.STRONG_NEGATIVE,
        }
        category_map = {
            "disruption": ImpactCategory.DISRUPTION,
            "opportunity": ImpactCategory.OPPORTUNITY,
            "cost_pressure": ImpactCategory.COST_PRESSURE,
            "demand_shift": ImpactCategory.DEMAND_SHIFT,
            "regulatory": ImpactCategory.REGULATORY,
        }
        node_map = {
            "raw_materials": SupplyChainNode.RAW_MATERIALS,
            "manufacturing": SupplyChainNode.MANUFACTURING,
            "logistics": SupplyChainNode.LOGISTICS,
            "retail": SupplyChainNode.RETAIL,
            "services": SupplyChainNode.SERVICES,
        }

        # Look up company details from our universe
        ticker = raw.get("ticker", "")
        company = next((c for c in self.companies if c.ticker == ticker), None)

        return CompanyImpact(
            scenario_id=scenario_id,
            company_name=raw.get("company_name", company.name if company else "Unknown"),
            ticker=ticker,
            market=raw.get("market", company.market if company else "US"),
            sector=raw.get("sector", company.sector if company else "Unknown"),
            industry=raw.get("industry", company.industry if company else "Unknown"),
            impact_direction=direction_map.get(
                raw.get("impact_direction", "neutral"), ImpactDirection.NEUTRAL
            ),
            impact_category=category_map.get(
                raw.get("impact_category", "disruption"), ImpactCategory.DISRUPTION
            ),
            reasoning=raw.get("reasoning", ""),
            supply_chain_node=node_map.get(raw.get("supply_chain_node")),
            run_date=run_date,
        )
