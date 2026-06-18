"""Shared test fixtures for crypto agent tests."""

from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from crypto_agent.market_data import Candle


def _make_candle(
    open_time: datetime,
    open_p: float,
    high: float,
    low: float,
    close: float,
    volume: float = 100.0,
) -> Candle:
    return Candle(
        open_time=open_time,
        open=round(open_p, 2),
        high=round(high, 2),
        low=round(low, 2),
        close=round(close, 2),
        volume=round(volume, 4),
        close_time=open_time + timedelta(minutes=1),
    )


@pytest.fixture
def sample_candles() -> list[Candle]:
    """Generate 500 candles of synthetic BTC price action.

    Price starts at 50000, trends slightly up with noise.
    Good for indicator unit tests.
    """
    random.seed(42)
    np.random.seed(42)
    price = 50_000.0
    candles: list[Candle] = []
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

    for i in range(500):
        drift = 0.0001  # slight upward drift
        shock = np.random.normal(drift, 0.002)
        price *= 1 + shock

        high = price * (1 + abs(np.random.normal(0, 0.001)))
        low = price * (1 - abs(np.random.normal(0, 0.001)))
        vol = np.random.uniform(50, 500)

        candles.append(
            _make_candle(
                open_time=base_time + timedelta(minutes=i),
                open_p=price * 0.999,
                high=high,
                low=low,
                close=price,
                volume=vol,
            )
        )

    return candles


@pytest.fixture
def flat_candles() -> list[Candle]:
    """Flat price at 50000 — for edge case testing."""
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return [
        _make_candle(
            open_time=base_time + timedelta(minutes=i),
            open_p=50_000.0,
            high=50_010.0,
            low=49_990.0,
            close=50_000.0,
            volume=100.0,
        )
        for i in range(200)
    ]


@pytest.fixture
def trending_up_candles() -> list[Candle]:
    """Strong uptrend — for testing bullish signals."""
    np.random.seed(42)
    price = 40_000.0
    candles: list[Candle] = []
    base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)

    for i in range(500):
        price *= 1 + np.random.normal(0.001, 0.003)
        candles.append(
            _make_candle(
                open_time=base_time + timedelta(minutes=i),
                open_p=price * 0.998,
                high=price * 1.005,
                low=price * 0.995,
                close=price,
                volume=np.random.uniform(50, 500),
            )
        )

    return candles


@pytest.fixture
def sample_closes(sample_candles: list[Candle]) -> list[float]:
    """Extract close prices from sample_candles."""
    return [c.close for c in sample_candles]


@pytest.fixture
def multi_timeframe_candles() -> dict[str, list[Candle]]:
    """Candles keyed by interval string for feature tests."""
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    np.random.seed(42)

    candles: dict[str, list[Candle]] = {}
    intervals = {"1m": 500, "5m": 100, "15m": 34, "1h": 24}

    price = 50_000.0
    for interval, count in intervals.items():
        interval_candles: list[Candle] = []
        step = {"1m": 1, "5m": 5, "15m": 15, "1h": 60}[interval]
        for i in range(count):
            price *= 1 + np.random.normal(0.0001, 0.002)
            interval_candles.append(
                _make_candle(
                    open_time=base + timedelta(minutes=i * step),
                    open_p=price * 0.999,
                    high=price * 1.002,
                    low=price * 0.998,
                    close=price,
                    volume=np.random.uniform(50, 500),
                )
            )
        candles[interval] = interval_candles

    return candles
