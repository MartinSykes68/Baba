"""SQLite database operations for persisting articles, clusters, scenarios, and impacts."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Optional

from .models import (
    Article, Cluster, Scenario, CompanyImpact, Entity, RunLog,
    NewsCategory, ClusterTrajectory, ScenarioProbability, ScenarioStatus,
    ImpactDirection, ImpactCategory, SupplyChainNode, RunStatus,
)


class Database:
    """SQLite database for the news scenario analysis system."""

    def __init__(self, db_path: str = "data/news.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._create_tables()

    def _create_tables(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS articles (
                id              TEXT PRIMARY KEY,
                title           TEXT NOT NULL,
                content         TEXT,
                summary         TEXT,
                url             TEXT UNIQUE,
                source          TEXT,
                source_name     TEXT,
                category        TEXT,
                published_at    TEXT NOT NULL,
                collected_at    TEXT NOT NULL,
                expires_at      TEXT NOT NULL,
                is_active       INTEGER DEFAULT 1,
                embedding_id    TEXT,
                entities_json   TEXT
            );

            CREATE TABLE IF NOT EXISTS clusters (
                id              TEXT PRIMARY KEY,
                label           TEXT,
                summary         TEXT,
                category        TEXT,
                first_seen      TEXT,
                last_updated    TEXT,
                article_count   INTEGER,
                trajectory      TEXT,
                centroid_id     TEXT,
                key_entities    TEXT,
                article_ids     TEXT,
                run_date        TEXT
            );

            CREATE TABLE IF NOT EXISTS scenarios (
                id              TEXT PRIMARY KEY,
                title           TEXT,
                narrative       TEXT,
                probability     TEXT,
                confidence      REAL,
                time_horizon    TEXT,
                key_assumptions TEXT,
                source_cluster_ids TEXT,
                created_at      TEXT,
                updated_at      TEXT,
                run_date        TEXT,
                status          TEXT
            );

            CREATE TABLE IF NOT EXISTS company_impacts (
                id              TEXT PRIMARY KEY,
                scenario_id     TEXT,
                company_name    TEXT,
                ticker          TEXT,
                market          TEXT,
                sector          TEXT,
                industry        TEXT,
                impact_direction TEXT,
                impact_category TEXT,
                reasoning       TEXT,
                supply_chain_node TEXT,
                run_date        TEXT
            );

            CREATE TABLE IF NOT EXISTS entities (
                id              TEXT PRIMARY KEY,
                name            TEXT,
                entity_type     TEXT,
                first_seen      TEXT,
                last_seen       TEXT,
                mention_count   INTEGER,
                related_cluster_ids TEXT
            );

            CREATE TABLE IF NOT EXISTS runs (
                id              TEXT PRIMARY KEY,
                run_date        TEXT,
                started_at      TEXT,
                completed_at    TEXT,
                status          TEXT,
                articles_collected INTEGER,
                clusters_formed INTEGER,
                scenarios_generated INTEGER,
                companies_assessed INTEGER,
                errors_json     TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_articles_active ON articles(is_active);
            CREATE INDEX IF NOT EXISTS idx_articles_published ON articles(published_at);
            CREATE INDEX IF NOT EXISTS idx_articles_category ON articles(category);
            CREATE INDEX IF NOT EXISTS idx_clusters_run_date ON clusters(run_date);
            CREATE INDEX IF NOT EXISTS idx_scenarios_run_date ON scenarios(run_date);
            CREATE INDEX IF NOT EXISTS idx_scenarios_status ON scenarios(status);
            CREATE INDEX IF NOT EXISTS idx_company_impacts_scenario ON company_impacts(scenario_id);
            CREATE INDEX IF NOT EXISTS idx_company_impacts_ticker ON company_impacts(ticker);
        """)
        self.conn.commit()

    # --- Articles ---

    def insert_article(self, article: Article) -> bool:
        """Insert an article. Returns False if URL already exists."""
        try:
            self.conn.execute(
                """INSERT INTO articles
                   (id, title, content, summary, url, source, source_name, category,
                    published_at, collected_at, expires_at, is_active, embedding_id, entities_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    article.id, article.title, article.content, article.summary,
                    article.url, article.source, article.source_name, article.category.value,
                    article.published_at.isoformat(), article.collected_at.isoformat(),
                    (article.expires_at or article.published_at + timedelta(days=30)).isoformat(),
                    1 if article.is_active else 0,
                    article.embedding_id,
                    json.dumps([e.model_dump() for e in article.entities]) if article.entities else "[]",
                ),
            )
            self.conn.commit()
            return True
        except sqlite3.IntegrityError:
            return False  # URL already exists

    def get_active_articles(self) -> list[Article]:
        """Return all active (non-expired) articles."""
        rows = self.conn.execute(
            "SELECT * FROM articles WHERE is_active = 1 ORDER BY published_at DESC"
        ).fetchall()
        return [self._row_to_article(row) for row in rows]

    def get_articles_by_ids(self, ids: list[str]) -> list[Article]:
        if not ids:
            return []
        placeholders = ",".join("?" * len(ids))
        rows = self.conn.execute(
            f"SELECT * FROM articles WHERE id IN ({placeholders})", ids
        ).fetchall()
        return [self._row_to_article(row) for row in rows]

    def expire_old_articles(self, cutoff: datetime) -> int:
        """Mark articles older than cutoff as inactive. Returns count expired."""
        cursor = self.conn.execute(
            "UPDATE articles SET is_active = 0 WHERE published_at < ? AND is_active = 1",
            (cutoff.isoformat(),),
        )
        self.conn.commit()
        return cursor.rowcount

    def update_article_embedding(self, article_id: str, embedding_id: str):
        self.conn.execute(
            "UPDATE articles SET embedding_id = ? WHERE id = ?",
            (embedding_id, article_id),
        )
        self.conn.commit()

    def url_exists(self, url: str) -> bool:
        row = self.conn.execute("SELECT 1 FROM articles WHERE url = ?", (url,)).fetchone()
        return row is not None

    def get_article_count(self, active_only: bool = True) -> int:
        if active_only:
            row = self.conn.execute("SELECT COUNT(*) FROM articles WHERE is_active = 1").fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM articles").fetchone()
        return row[0]

    def _row_to_article(self, row: sqlite3.Row) -> Article:
        entities = []
        if row["entities_json"]:
            try:
                entities_data = json.loads(row["entities_json"])
                entities = [Entity(**e) for e in entities_data]
            except (json.JSONDecodeError, Exception):
                entities = []
        return Article(
            id=row["id"],
            title=row["title"],
            content=row["content"],
            summary=row["summary"],
            url=row["url"],
            source=row["source"],
            source_name=row["source_name"],
            category=NewsCategory(row["category"]),
            published_at=datetime.fromisoformat(row["published_at"]),
            collected_at=datetime.fromisoformat(row["collected_at"]),
            expires_at=datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None,
            is_active=bool(row["is_active"]),
            embedding_id=row["embedding_id"],
            entities=entities,
        )

    # --- Clusters ---

    def insert_cluster(self, cluster: Cluster):
        self.conn.execute(
            """INSERT OR REPLACE INTO clusters
               (id, label, summary, category, first_seen, last_updated, article_count,
                trajectory, centroid_id, key_entities, article_ids, run_date)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cluster.id, cluster.label, cluster.summary,
                cluster.category.value if cluster.category else None,
                cluster.first_seen.isoformat(), cluster.last_updated.isoformat(),
                cluster.article_count, cluster.trajectory.value,
                cluster.centroid_id,
                json.dumps(cluster.key_entities),
                json.dumps(cluster.article_ids),
                cluster.run_date.isoformat() if cluster.run_date else None,
            ),
        )
        self.conn.commit()

    def get_clusters_by_run_date(self, run_date: date) -> list[Cluster]:
        rows = self.conn.execute(
            "SELECT * FROM clusters WHERE run_date = ? ORDER BY article_count DESC",
            (run_date.isoformat(),),
        ).fetchall()
        return [self._row_to_cluster(row) for row in rows]

    def get_recent_clusters(self, days: int = 7) -> list[Cluster]:
        cutoff = (date.today() - timedelta(days=days)).isoformat()
        rows = self.conn.execute(
            "SELECT * FROM clusters WHERE run_date >= ? ORDER BY run_date DESC, article_count DESC",
            (cutoff,),
        ).fetchall()
        return [self._row_to_cluster(row) for row in rows]

    def _row_to_cluster(self, row: sqlite3.Row) -> Cluster:
        return Cluster(
            id=row["id"],
            label=row["label"],
            summary=row["summary"],
            category=NewsCategory(row["category"]) if row["category"] else None,
            first_seen=datetime.fromisoformat(row["first_seen"]),
            last_updated=datetime.fromisoformat(row["last_updated"]),
            article_count=row["article_count"],
            trajectory=ClusterTrajectory(row["trajectory"]),
            centroid_id=row["centroid_id"],
            key_entities=json.loads(row["key_entities"]) if row["key_entities"] else [],
            article_ids=json.loads(row["article_ids"]) if row["article_ids"] else [],
            run_date=date.fromisoformat(row["run_date"]) if row["run_date"] else None,
        )

    # --- Scenarios ---

    def insert_scenario(self, scenario: Scenario):
        self.conn.execute(
            """INSERT OR REPLACE INTO scenarios
               (id, title, narrative, probability, confidence, time_horizon,
                key_assumptions, source_cluster_ids, created_at, updated_at, run_date, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                scenario.id, scenario.title, scenario.narrative,
                scenario.probability.value, scenario.confidence, scenario.time_horizon,
                json.dumps(scenario.key_assumptions),
                json.dumps(scenario.source_cluster_ids),
                scenario.created_at.isoformat(), scenario.updated_at.isoformat(),
                scenario.run_date.isoformat() if scenario.run_date else None,
                scenario.status.value,
            ),
        )
        self.conn.commit()

    def get_active_scenarios(self) -> list[Scenario]:
        rows = self.conn.execute(
            "SELECT * FROM scenarios WHERE status = 'active' ORDER BY confidence DESC"
        ).fetchall()
        return [self._row_to_scenario(row) for row in rows]

    def get_scenarios_by_run_date(self, run_date: date) -> list[Scenario]:
        rows = self.conn.execute(
            "SELECT * FROM scenarios WHERE run_date = ? ORDER BY confidence DESC",
            (run_date.isoformat(),),
        ).fetchall()
        return [self._row_to_scenario(row) for row in rows]

    def expire_old_scenarios(self, cutoff: date):
        """Mark scenarios older than cutoff as expired."""
        self.conn.execute(
            "UPDATE scenarios SET status = 'expired' WHERE run_date < ? AND status = 'active'",
            (cutoff.isoformat(),),
        )
        self.conn.commit()

    def supersede_scenarios(self, run_date: date):
        """Mark previous active scenarios as superseded when new run produces replacements."""
        self.conn.execute(
            "UPDATE scenarios SET status = 'superseded' WHERE run_date < ? AND status = 'active'",
            (run_date.isoformat(),),
        )
        self.conn.commit()

    def _row_to_scenario(self, row: sqlite3.Row) -> Scenario:
        return Scenario(
            id=row["id"],
            title=row["title"],
            narrative=row["narrative"],
            probability=ScenarioProbability(row["probability"]),
            confidence=row["confidence"],
            time_horizon=row["time_horizon"],
            key_assumptions=json.loads(row["key_assumptions"]) if row["key_assumptions"] else [],
            source_cluster_ids=json.loads(row["source_cluster_ids"]) if row["source_cluster_ids"] else [],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            run_date=date.fromisoformat(row["run_date"]) if row["run_date"] else None,
            status=ScenarioStatus(row["status"]),
        )

    # --- Company Impacts ---

    def insert_company_impact(self, impact: CompanyImpact):
        self.conn.execute(
            """INSERT OR REPLACE INTO company_impacts
               (id, scenario_id, company_name, ticker, market, sector, industry,
                impact_direction, impact_category, reasoning, supply_chain_node, run_date)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                impact.id, impact.scenario_id, impact.company_name, impact.ticker,
                impact.market, impact.sector, impact.industry,
                impact.impact_direction.value, impact.impact_category.value,
                impact.reasoning,
                impact.supply_chain_node.value if impact.supply_chain_node else None,
                impact.run_date.isoformat() if impact.run_date else None,
            ),
        )
        self.conn.commit()

    def get_impacts_by_scenario(self, scenario_id: str) -> list[CompanyImpact]:
        rows = self.conn.execute(
            "SELECT * FROM company_impacts WHERE scenario_id = ?", (scenario_id,)
        ).fetchall()
        return [self._row_to_impact(row) for row in rows]

    def get_impacts_by_run_date(self, run_date: date) -> list[CompanyImpact]:
        rows = self.conn.execute(
            "SELECT * FROM company_impacts WHERE run_date = ? ORDER BY impact_direction",
            (run_date.isoformat(),),
        ).fetchall()
        return [self._row_to_impact(row) for row in rows]

    def _row_to_impact(self, row: sqlite3.Row) -> CompanyImpact:
        return CompanyImpact(
            id=row["id"],
            scenario_id=row["scenario_id"],
            company_name=row["company_name"],
            ticker=row["ticker"],
            market=row["market"],
            sector=row["sector"],
            industry=row["industry"],
            impact_direction=ImpactDirection(row["impact_direction"]),
            impact_category=ImpactCategory(row["impact_category"]),
            reasoning=row["reasoning"],
            supply_chain_node=SupplyChainNode(row["supply_chain_node"]) if row["supply_chain_node"] else None,
            run_date=date.fromisoformat(row["run_date"]) if row["run_date"] else None,
        )

    # --- Entities ---

    def upsert_entity(self, entity: Entity):
        existing = self.conn.execute(
            "SELECT * FROM entities WHERE name = ? AND entity_type = ?",
            (entity.name, entity.entity_type.value),
        ).fetchone()
        if existing:
            self.conn.execute(
                """UPDATE entities SET last_seen = ?, mention_count = mention_count + ?,
                   related_cluster_ids = ? WHERE id = ?""",
                (
                    entity.last_seen.isoformat(),
                    entity.mention_count,
                    json.dumps(entity.related_cluster_ids),
                    existing["id"],
                ),
            )
        else:
            self.conn.execute(
                """INSERT INTO entities (id, name, entity_type, first_seen, last_seen,
                   mention_count, related_cluster_ids)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    entity.id, entity.name, entity.entity_type.value,
                    entity.first_seen.isoformat(), entity.last_seen.isoformat(),
                    entity.mention_count, json.dumps(entity.related_cluster_ids),
                ),
            )
        self.conn.commit()

    # --- Run Logs ---

    def insert_run(self, run: RunLog):
        self.conn.execute(
            """INSERT INTO runs
               (id, run_date, started_at, completed_at, status,
                articles_collected, clusters_formed, scenarios_generated,
                companies_assessed, errors_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run.id, run.run_date.isoformat(), run.started_at.isoformat(),
                run.completed_at.isoformat() if run.completed_at else None,
                run.status.value, run.articles_collected, run.clusters_formed,
                run.scenarios_generated, run.companies_assessed,
                json.dumps(run.errors),
            ),
        )
        self.conn.commit()

    def update_run(self, run: RunLog):
        self.conn.execute(
            """UPDATE runs SET completed_at = ?, status = ?, articles_collected = ?,
               clusters_formed = ?, scenarios_generated = ?, companies_assessed = ?,
               errors_json = ? WHERE id = ?""",
            (
                run.completed_at.isoformat() if run.completed_at else None,
                run.status.value, run.articles_collected, run.clusters_formed,
                run.scenarios_generated, run.companies_assessed,
                json.dumps(run.errors), run.id,
            ),
        )
        self.conn.commit()

    def close(self):
        self.conn.close()
