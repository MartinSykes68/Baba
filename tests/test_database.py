"""Tests for the SQLite database layer."""

import tempfile
from datetime import datetime, date, timedelta
from pathlib import Path

import pytest

from news_scenarios.core.database import Database
from news_scenarios.core.models import (
    Article, Cluster, Scenario, CompanyImpact, RunLog,
    NewsCategory, ClusterTrajectory, ScenarioProbability, ScenarioStatus,
    ImpactDirection, ImpactCategory, RunStatus,
)


@pytest.fixture
def db(tmp_path):
    """Create a temporary database for testing."""
    db_path = str(tmp_path / "test.db")
    database = Database(db_path)
    yield database
    database.close()


def _make_article(url_suffix: str = "1", days_old: int = 0) -> Article:
    return Article(
        title=f"Test Article {url_suffix}",
        content="Some content",
        summary="A summary",
        url=f"https://example.com/article-{url_suffix}",
        source="guardian",
        source_name="The Guardian",
        category=NewsCategory.BUSINESS,
        published_at=datetime.utcnow() - timedelta(days=days_old),
    )


def test_insert_and_retrieve_article(db):
    article = _make_article("1")
    assert db.insert_article(article) is True

    articles = db.get_active_articles()
    assert len(articles) == 1
    assert articles[0].title == "Test Article 1"


def test_duplicate_url_rejected(db):
    article = _make_article("dup")
    assert db.insert_article(article) is True
    assert db.insert_article(article) is False  # Same URL


def test_url_exists(db):
    article = _make_article("check")
    db.insert_article(article)
    assert db.url_exists("https://example.com/article-check") is True
    assert db.url_exists("https://example.com/nonexistent") is False


def test_expire_old_articles(db):
    old_article = _make_article("old", days_old=35)
    new_article = _make_article("new", days_old=5)
    db.insert_article(old_article)
    db.insert_article(new_article)

    cutoff = datetime.utcnow() - timedelta(days=30)
    expired = db.expire_old_articles(cutoff)
    assert expired == 1

    active = db.get_active_articles()
    assert len(active) == 1
    assert active[0].title == "Test Article new"


def test_article_count(db):
    for i in range(5):
        db.insert_article(_make_article(str(i)))
    assert db.get_article_count(active_only=True) == 5
    assert db.get_article_count(active_only=False) == 5


def test_insert_and_retrieve_cluster(db):
    cluster = Cluster(
        label="Test Cluster",
        summary="A test cluster",
        category=NewsCategory.INTERNATIONAL,
        article_count=10,
        trajectory=ClusterTrajectory.EMERGING,
        key_entities=["Entity A", "Entity B"],
        article_ids=["art-1", "art-2"],
        run_date=date.today(),
    )
    db.insert_cluster(cluster)

    clusters = db.get_clusters_by_run_date(date.today())
    assert len(clusters) == 1
    assert clusters[0].label == "Test Cluster"
    assert clusters[0].key_entities == ["Entity A", "Entity B"]


def test_insert_and_retrieve_scenario(db):
    scenario = Scenario(
        title="Test Scenario",
        narrative="Something will happen",
        probability=ScenarioProbability.HIGH,
        confidence=0.8,
        time_horizon="weeks",
        key_assumptions=["Assumption 1"],
        source_cluster_ids=["c-1"],
        run_date=date.today(),
    )
    db.insert_scenario(scenario)

    scenarios = db.get_active_scenarios()
    assert len(scenarios) == 1
    assert scenarios[0].title == "Test Scenario"
    assert scenarios[0].confidence == 0.8


def test_supersede_scenarios(db):
    old_scenario = Scenario(
        title="Old Scenario",
        narrative="Old prediction",
        probability=ScenarioProbability.MEDIUM,
        confidence=0.6,
        time_horizon="days",
        run_date=date.today() - timedelta(days=1),
    )
    db.insert_scenario(old_scenario)

    db.supersede_scenarios(date.today())
    active = db.get_active_scenarios()
    assert len(active) == 0


def test_insert_and_retrieve_run(db):
    run = RunLog(
        run_date=date.today(),
        articles_collected=100,
    )
    db.insert_run(run)

    run.status = RunStatus.COMPLETED
    run.completed_at = datetime.utcnow()
    db.update_run(run)
