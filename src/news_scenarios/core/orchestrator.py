"""Pipeline orchestrator — coordinates the daily analysis cycle."""

from __future__ import annotations

import logging
from datetime import date, datetime
from pathlib import Path
from typing import Optional

import yaml

from .database import Database
from .vector_store import VectorStore
from .llm_client import LLMClient
from .time_manager import TimeManager
from .models import RunLog, RunStatus
from ..agents.collector import CollectionAgent
from ..agents.clusterer import ClusteringAgent
from ..agents.scenario_generator import ScenarioAgent
from ..agents.impact_assessor import ImpactAgent
from ..analysis.embeddings import EmbeddingEngine
from ..analysis.relationships import RelationshipDetector
from ..reporting.generator import ReportGenerator

logger = logging.getLogger(__name__)


class Orchestrator:
    """Coordinates the daily news analysis pipeline.

    Pipeline stages:
    1. Time Manager: expire old data
    2. Collection Agent: fetch new articles
    3. Clustering Agent: group articles into topics
    4. Scenario Agent: generate forward-looking scenarios
    5. Impact Agent: assess company impacts
    6. Report Generator: produce daily summary
    """

    def __init__(self, config_path: str = "config/settings.yaml"):
        self.config = self._load_config(config_path)
        self._init_components()

    def _load_config(self, config_path: str) -> dict:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        with open(path) as f:
            return yaml.safe_load(f)

    def _init_components(self):
        """Initialize all components and agents."""
        db_cfg = self.config.get("database", {})
        system_cfg = self.config.get("system", {})
        embeddings_cfg = self.config.get("embeddings", {})
        llm_cfg = self.config.get("llm", {})

        # Core components
        self.db = Database(db_path=db_cfg.get("sqlite_path", "data/news.db"))
        self.vector_store = VectorStore(persist_path=db_cfg.get("chromadb_path", "data/chromadb"))
        self.embedding_engine = EmbeddingEngine(
            model_name=embeddings_cfg.get("model", "all-MiniLM-L6-v2"),
            batch_size=embeddings_cfg.get("batch_size", 64),
        )
        self.llm = LLMClient(
            model=llm_cfg.get("model", "claude-sonnet-4-20250514"),
            max_tokens=llm_cfg.get("max_tokens", 4096),
            temperature=llm_cfg.get("temperature", 0.3),
        )
        self.time_manager = TimeManager(
            db=self.db,
            vector_store=self.vector_store,
            window_days=system_cfg.get("rolling_window_days", 30),
            decay_rate=system_cfg.get("decay_rate", 0.05),
        )

        # Agents
        self.collector = CollectionAgent(
            db=self.db,
            vector_store=self.vector_store,
            embedding_engine=self.embedding_engine,
            config=self.config,
        )
        self.clusterer = ClusteringAgent(
            db=self.db,
            vector_store=self.vector_store,
            embedding_engine=self.embedding_engine,
            llm=self.llm,
            config=self.config,
        )
        self.relationship_detector = RelationshipDetector(
            embedding_engine=self.embedding_engine,
        )
        self.scenario_agent = ScenarioAgent(
            db=self.db,
            llm=self.llm,
            relationship_detector=self.relationship_detector,
        )
        self.impact_agent = ImpactAgent(
            db=self.db,
            llm=self.llm,
            companies_dir=str(Path("config/companies")),
        )
        self.report_generator = ReportGenerator(
            db=self.db,
            reports_path=db_cfg.get("reports_path", "data/reports"),
        )

    def run_daily_pipeline(self, run_date: Optional[date] = None) -> RunLog:
        """Execute the full daily analysis pipeline."""
        run_date = run_date or date.today()
        run_log = RunLog(run_date=run_date)
        self.db.insert_run(run_log)

        logger.info(f"=== Starting daily pipeline for {run_date} ===")

        try:
            # Stage 1: Time management — expire old data
            logger.info("Stage 1: Time management cleanup")
            cleanup_stats = self.time_manager.run_daily_cleanup()
            logger.info(f"Cleanup: {cleanup_stats}")

            # Stage 2: Collect new articles
            logger.info("Stage 2: Collecting news articles")
            collect_stats = self.collector.run(run_date)
            run_log.articles_collected = collect_stats.get("new_stored", 0)

            # Stage 3: Cluster articles
            logger.info("Stage 3: Clustering articles")
            cluster_stats = self.clusterer.run(run_date)
            run_log.clusters_formed = cluster_stats.get("clusters_formed", 0)

            # Stage 4: Generate scenarios
            logger.info("Stage 4: Generating scenarios")
            scenario_stats = self.scenario_agent.run(run_date)
            run_log.scenarios_generated = scenario_stats.get("scenarios_generated", 0)

            # Stage 5: Assess company impacts
            logger.info("Stage 5: Assessing company impacts")
            impact_stats = self.impact_agent.run(run_date)
            run_log.companies_assessed = impact_stats.get("companies_assessed", 0)

            # Stage 6: Generate report
            logger.info("Stage 6: Generating daily report")
            report_path = self.report_generator.generate_daily_report(run_date, run_log)
            logger.info(f"Report generated: {report_path}")

            # Mark run as complete
            run_log.status = RunStatus.COMPLETED
            run_log.completed_at = datetime.utcnow()

        except Exception as e:
            logger.error(f"Pipeline failed: {e}", exc_info=True)
            run_log.status = RunStatus.FAILED
            run_log.completed_at = datetime.utcnow()
            run_log.errors.append(str(e))

        self.db.update_run(run_log)
        logger.info(
            f"=== Pipeline {'completed' if run_log.status == RunStatus.COMPLETED else 'FAILED'} "
            f"for {run_date} ===\n"
            f"  Articles: {run_log.articles_collected}\n"
            f"  Clusters: {run_log.clusters_formed}\n"
            f"  Scenarios: {run_log.scenarios_generated}\n"
            f"  Companies assessed: {run_log.companies_assessed}"
        )
        return run_log

    def cleanup(self):
        """Close all connections."""
        self.db.close()
