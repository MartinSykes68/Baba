"""Entry point for the News Scenario Analysis System."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path

from dotenv import load_dotenv


def setup_logging(verbose: bool = False):
    """Configure logging for the application."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("data/pipeline.log", mode="a"),
        ],
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="News Scenario Analysis System — "
        "Analyse news to generate scenarios and assess company impacts"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Run command — execute the daily pipeline
    run_parser = subparsers.add_parser("run", help="Run the daily analysis pipeline")
    run_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Run date (YYYY-MM-DD). Defaults to today.",
    )
    run_parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to configuration file",
    )
    run_parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    # Schedule command — run on a daily schedule
    schedule_parser = subparsers.add_parser("schedule", help="Start the daily scheduler")
    schedule_parser.add_argument(
        "--config",
        type=str,
        default="config/settings.yaml",
        help="Path to configuration file",
    )
    schedule_parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    # Report command — view a report
    report_parser = subparsers.add_parser("report", help="View a daily report")
    report_parser.add_argument(
        "--date",
        type=str,
        default=None,
        help="Report date (YYYY-MM-DD). Defaults to today.",
    )

    # Status command — show system status
    subparsers.add_parser("status", help="Show system status")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Ensure data directory exists
    Path("data").mkdir(exist_ok=True)

    # Load environment variables
    load_dotenv()

    if args.command == "run":
        setup_logging(args.verbose)
        run_date = date.fromisoformat(args.date) if args.date else date.today()

        from .core.orchestrator import Orchestrator
        orchestrator = Orchestrator(config_path=args.config)
        try:
            run_log = orchestrator.run_daily_pipeline(run_date)
            if run_log.errors:
                print(f"\nPipeline completed with {len(run_log.errors)} error(s):")
                for err in run_log.errors:
                    print(f"  - {err}")
                sys.exit(1)
            print(f"\nPipeline completed successfully for {run_date}")
            print(f"  Articles: {run_log.articles_collected}")
            print(f"  Clusters: {run_log.clusters_formed}")
            print(f"  Scenarios: {run_log.scenarios_generated}")
            print(f"  Companies assessed: {run_log.companies_assessed}")
        finally:
            orchestrator.cleanup()

    elif args.command == "schedule":
        setup_logging(args.verbose)
        _run_scheduler(args.config)

    elif args.command == "report":
        report_date = date.fromisoformat(args.date) if args.date else date.today()
        _show_report(report_date)

    elif args.command == "status":
        _show_status()


def _run_scheduler(config_path: str):
    """Start the APScheduler-based daily runner."""
    from apscheduler.schedulers.blocking import BlockingScheduler

    import yaml
    with open(config_path) as f:
        config = yaml.safe_load(f)

    run_time = config.get("system", {}).get("daily_run_time", "06:00")
    hour, minute = map(int, run_time.split(":"))

    def daily_job():
        from .core.orchestrator import Orchestrator
        logging.info("Scheduled pipeline run starting")
        orchestrator = Orchestrator(config_path=config_path)
        try:
            orchestrator.run_daily_pipeline()
        finally:
            orchestrator.cleanup()

    scheduler = BlockingScheduler()
    scheduler.add_job(daily_job, "cron", hour=hour, minute=minute)
    logging.info(f"Scheduler started. Pipeline runs daily at {run_time}")
    print(f"Scheduler started. Pipeline will run daily at {run_time}")
    print("Press Ctrl+C to stop.")
    try:
        scheduler.start()
    except KeyboardInterrupt:
        print("\nScheduler stopped.")


def _show_report(report_date: date):
    """Display a saved report."""
    text_path = Path(f"data/reports/report_{report_date.isoformat()}.txt")
    if text_path.exists():
        print(text_path.read_text())
    else:
        print(f"No report found for {report_date}")
        # List available reports
        reports_dir = Path("data/reports")
        if reports_dir.exists():
            reports = sorted(reports_dir.glob("report_*.txt"), reverse=True)
            if reports:
                print("\nAvailable reports:")
                for r in reports[:10]:
                    print(f"  {r.stem.replace('report_', '')}")


def _show_status():
    """Show current system status."""
    from .core.database import Database
    from .core.vector_store import VectorStore

    db_path = "data/news.db"
    if not Path(db_path).exists():
        print("System has not been initialised yet. Run 'news-scenarios run' first.")
        return

    db = Database(db_path)
    vs = VectorStore("data/chromadb")

    active = db.get_article_count(active_only=True)
    total = db.get_article_count(active_only=False)
    vectors = vs.article_count()
    clusters = vs.cluster_count()
    scenarios = len(db.get_active_scenarios())

    print("News Scenario Analysis System — Status")
    print("-" * 40)
    print(f"  Active articles:  {active}")
    print(f"  Total articles:   {total}")
    print(f"  Embeddings:       {vectors}")
    print(f"  Active clusters:  {clusters}")
    print(f"  Active scenarios: {scenarios}")
    db.close()


if __name__ == "__main__":
    main()
