"""Tests for core data models."""

from datetime import datetime, date

from news_scenarios.core.models import (
    Article, Cluster, Scenario, CompanyImpact, Entity, RunLog,
    NewsCategory, ClusterTrajectory, ScenarioProbability, ScenarioStatus,
    ImpactDirection, ImpactCategory, SupplyChainNode, EntityType, RunStatus,
)


def test_article_creation():
    article = Article(
        title="Test Article",
        url="https://example.com/test",
        source="guardian",
        source_name="The Guardian",
        category=NewsCategory.BUSINESS,
        published_at=datetime(2026, 2, 28, 12, 0, 0),
    )
    assert article.title == "Test Article"
    assert article.is_active is True
    assert article.category == NewsCategory.BUSINESS
    assert article.id  # UUID generated


def test_cluster_creation():
    cluster = Cluster(
        label="Trade War Escalation",
        summary="Articles about escalating trade tensions",
        category=NewsCategory.INTERNATIONAL,
        article_count=15,
        trajectory=ClusterTrajectory.GROWING,
        key_entities=["United States", "China", "EU"],
        run_date=date(2026, 2, 28),
    )
    assert cluster.trajectory == ClusterTrajectory.GROWING
    assert cluster.article_count == 15
    assert len(cluster.key_entities) == 3


def test_scenario_creation():
    scenario = Scenario(
        title="Oil Price Spike",
        narrative="Middle East tensions lead to supply disruption",
        probability=ScenarioProbability.MEDIUM,
        confidence=0.65,
        time_horizon="weeks",
        key_assumptions=["No diplomatic resolution", "OPEC maintains output cuts"],
        source_cluster_ids=["cluster-1", "cluster-2"],
        run_date=date(2026, 2, 28),
    )
    assert scenario.probability == ScenarioProbability.MEDIUM
    assert scenario.confidence == 0.65
    assert scenario.status == ScenarioStatus.ACTIVE


def test_company_impact_creation():
    impact = CompanyImpact(
        scenario_id="scenario-1",
        company_name="Shell",
        ticker="SHEL.L",
        market="UK",
        sector="Energy",
        industry="Integrated Oil & Gas",
        impact_direction=ImpactDirection.STRONG_POSITIVE,
        impact_category=ImpactCategory.OPPORTUNITY,
        reasoning="Oil price increase benefits upstream producers",
        supply_chain_node=SupplyChainNode.RAW_MATERIALS,
        run_date=date(2026, 2, 28),
    )
    assert impact.impact_direction == ImpactDirection.STRONG_POSITIVE
    assert impact.supply_chain_node == SupplyChainNode.RAW_MATERIALS


def test_entity_creation():
    entity = Entity(
        name="United Kingdom",
        entity_type=EntityType.GPE,
        mention_count=42,
    )
    assert entity.entity_type == EntityType.GPE
    assert entity.mention_count == 42


def test_run_log_creation():
    run = RunLog(
        run_date=date(2026, 2, 28),
        articles_collected=150,
        clusters_formed=12,
        scenarios_generated=4,
        companies_assessed=36,
    )
    assert run.status == RunStatus.RUNNING
    assert run.articles_collected == 150
