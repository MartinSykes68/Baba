"""Tests for the time manager."""

import math
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from news_scenarios.core.time_manager import TimeManager


@pytest.fixture
def time_manager():
    db = MagicMock()
    vector_store = MagicMock()
    return TimeManager(db=db, vector_store=vector_store, window_days=30, decay_rate=0.05)


def test_relevance_score_day_zero(time_manager):
    score = time_manager.relevance_score(1.0, 0)
    assert score == pytest.approx(1.0)


def test_relevance_score_decay(time_manager):
    # At day 7, should be ~70%
    score = time_manager.relevance_score(1.0, 7)
    expected = math.exp(-0.05 * 7)
    assert score == pytest.approx(expected, rel=0.01)
    assert 0.68 < score < 0.72


def test_relevance_score_day_30(time_manager):
    score = time_manager.relevance_score(1.0, 30)
    expected = math.exp(-0.05 * 30)
    assert score == pytest.approx(expected, rel=0.01)
    assert 0.20 < score < 0.25


def test_relevance_negative_days(time_manager):
    # Negative days should be treated as 0
    score = time_manager.relevance_score(1.0, -5)
    assert score == pytest.approx(1.0)


def test_is_within_window(time_manager):
    recent = datetime.utcnow() - timedelta(days=10)
    old = datetime.utcnow() - timedelta(days=35)
    assert time_manager.is_within_window(recent) is True
    assert time_manager.is_within_window(old) is False


def test_get_article_age_days(time_manager):
    three_days_ago = datetime.utcnow() - timedelta(days=3)
    age = time_manager.get_article_age_days(three_days_ago)
    assert age == 3
