"""Base agent interface for all agents in the system."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import date
from typing import Any


class BaseAgent(ABC):
    """Abstract base class for all agents in the pipeline."""

    def __init__(self, name: str):
        self.name = name
        self.logger = logging.getLogger(f"agent.{name}")

    @abstractmethod
    def run(self, run_date: date, **kwargs) -> dict[str, Any]:
        """Execute the agent's task for a given run date.

        Returns a dict of statistics/results from the run.
        """
        ...

    def log_start(self, run_date: date):
        self.logger.info(f"[{self.name}] Starting for {run_date}")

    def log_complete(self, run_date: date, stats: dict):
        self.logger.info(f"[{self.name}] Completed for {run_date}: {stats}")

    def log_error(self, msg: str, exc: Exception | None = None):
        self.logger.error(f"[{self.name}] {msg}", exc_info=exc)
