"""Pydantic data models for the news scenario analysis system."""

from __future__ import annotations

import uuid
from datetime import datetime, date
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


def generate_id() -> str:
    return str(uuid.uuid4())


# --- Enums ---

class NewsCategory(str, Enum):
    INTERNATIONAL = "international"
    UK_POLITICS = "uk_politics"
    BUSINESS = "business"


class ClusterTrajectory(str, Enum):
    EMERGING = "emerging"
    GROWING = "growing"
    STABLE = "stable"
    DECLINING = "declining"
    EXPIRED = "expired"


class ScenarioProbability(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ScenarioStatus(str, Enum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"


class ImpactDirection(str, Enum):
    STRONG_POSITIVE = "strong_positive"
    MILD_POSITIVE = "mild_positive"
    NEUTRAL = "neutral"
    MILD_NEGATIVE = "mild_negative"
    STRONG_NEGATIVE = "strong_negative"


class ImpactCategory(str, Enum):
    DISRUPTION = "disruption"
    OPPORTUNITY = "opportunity"
    COST_PRESSURE = "cost_pressure"
    DEMAND_SHIFT = "demand_shift"
    REGULATORY = "regulatory"


class SupplyChainNode(str, Enum):
    RAW_MATERIALS = "raw_materials"
    MANUFACTURING = "manufacturing"
    LOGISTICS = "logistics"
    RETAIL = "retail"
    SERVICES = "services"


class EntityType(str, Enum):
    PERSON = "PERSON"
    ORG = "ORG"
    GPE = "GPE"  # Geo-political entity (countries, cities)
    EVENT = "EVENT"


class RunStatus(str, Enum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# --- Core Models ---

class Article(BaseModel):
    id: str = Field(default_factory=generate_id)
    title: str
    content: Optional[str] = None
    summary: Optional[str] = None
    url: str
    source: str  # guardian, newsapi, gnews, rss
    source_name: str  # "The Guardian", "BBC News", etc.
    category: NewsCategory
    published_at: datetime
    collected_at: datetime = Field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    is_active: bool = True
    embedding_id: Optional[str] = None
    entities: list[Entity] = Field(default_factory=list)


class Entity(BaseModel):
    id: str = Field(default_factory=generate_id)
    name: str
    entity_type: EntityType
    first_seen: datetime = Field(default_factory=datetime.utcnow)
    last_seen: datetime = Field(default_factory=datetime.utcnow)
    mention_count: int = 1
    related_cluster_ids: list[str] = Field(default_factory=list)


class Cluster(BaseModel):
    id: str = Field(default_factory=generate_id)
    label: Optional[str] = None
    summary: Optional[str] = None
    category: Optional[NewsCategory] = None
    first_seen: datetime = Field(default_factory=datetime.utcnow)
    last_updated: datetime = Field(default_factory=datetime.utcnow)
    article_count: int = 0
    trajectory: ClusterTrajectory = ClusterTrajectory.EMERGING
    centroid_id: Optional[str] = None
    key_entities: list[str] = Field(default_factory=list)
    article_ids: list[str] = Field(default_factory=list)
    run_date: Optional[date] = None


class Scenario(BaseModel):
    id: str = Field(default_factory=generate_id)
    title: str
    narrative: str
    probability: ScenarioProbability
    confidence: float = Field(ge=0.0, le=1.0)
    time_horizon: str  # "days", "weeks", "months"
    key_assumptions: list[str] = Field(default_factory=list)
    source_cluster_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
    run_date: Optional[date] = None
    status: ScenarioStatus = ScenarioStatus.ACTIVE
    supply_chain_impacts: list[SupplyChainImpact] = Field(default_factory=list)
    company_impacts: list[CompanyImpact] = Field(default_factory=list)


class SupplyChainImpact(BaseModel):
    sector: str  # GICS sector
    node: SupplyChainNode
    impact_category: ImpactCategory
    description: str


class CompanyImpact(BaseModel):
    id: str = Field(default_factory=generate_id)
    scenario_id: str
    company_name: str
    ticker: str
    market: str  # "UK" or "US"
    sector: str  # GICS sector
    industry: str
    impact_direction: ImpactDirection
    impact_category: ImpactCategory
    reasoning: str
    supply_chain_node: Optional[SupplyChainNode] = None
    run_date: Optional[date] = None


class Company(BaseModel):
    name: str
    ticker: str
    market: str  # "UK" or "US"
    sector: str
    industry: str


class RunLog(BaseModel):
    id: str = Field(default_factory=generate_id)
    run_date: date
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    status: RunStatus = RunStatus.RUNNING
    articles_collected: int = 0
    clusters_formed: int = 0
    scenarios_generated: int = 0
    companies_assessed: int = 0
    errors: list[str] = Field(default_factory=list)


class DailyReport(BaseModel):
    run_date: date
    run_log: RunLog
    top_clusters: list[Cluster] = Field(default_factory=list)
    scenarios: list[Scenario] = Field(default_factory=list)
    top_beneficiaries: list[CompanyImpact] = Field(default_factory=list)
    top_at_risk: list[CompanyImpact] = Field(default_factory=list)
    cluster_evolution: dict[str, list[Cluster]] = Field(default_factory=dict)
