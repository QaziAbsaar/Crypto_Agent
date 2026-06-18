"""Tests for legacy rule-based signal engine."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from crypto_agent.indicators import ALL_INDICATOR_NAMES, IndicatorSnapshot
from crypto_agent.market_data import Candle
from crypto_agent.news import NewsDigest
from crypto_agent.signals import build_recommendation, find_support_resistance


def _full_snapshot(**overrides: float) -> IndicatorSnapshot:
    """Create an IndicatorSnapshot with default values for all fields."""
    defaults = {name: 0.0 for name in ALL_INDICATOR_NAMES}
    defaults.update(overrides)
    return IndicatorSnapshot(**defaults)  # type: ignore[arg-type]


def candle(close: float) -> Candle:
    return Candle(
        open_time=datetime.now(timezone.utc),
        open=close - 0.5,
        high=close + 1,
        low=close - 1,
        close=close,
        volume=100,
        close_time=datetime.now(timezone.utc),
    )


class SignalTests(unittest.TestCase):
    def test_support_resistance_returns_levels(self) -> None:
        candles = [candle(100 + (index % 10)) for index in range(150)]
        levels = find_support_resistance(candles)
        self.assertIsNotNone(levels.support)
        self.assertIsNotNone(levels.resistance)

    def test_buy_recommendation_for_aligned_bullish_inputs(self) -> None:
        candles = [candle(100 + index) for index in range(150)]
        indicators = _full_snapshot(
            rsi=55,
            macd=2,
            macd_signal=1,
            macd_histogram=1,
            ema_20=140,
            ema_50=130,
            bollinger_upper=260,
            bollinger_middle=180,
            bollinger_lower=100,
            atr=2,
        )
        news = NewsDigest(items=[], score=1, label="positive")
        recommendation = build_recommendation(candles, indicators, news)
        self.assertEqual(recommendation.action, "BUY")


if __name__ == "__main__":
    unittest.main()
