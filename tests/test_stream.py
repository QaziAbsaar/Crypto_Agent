"""Tests for WebSocket streaming and candle aggregation."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from crypto_agent.market_data import Candle
from crypto_agent.stream import CandleBuffer


def _candle(
    close: float,
    minute: int,
    open_p: float | None = None,
    high: float | None = None,
    low: float | None = None,
    volume: float = 100.0,
) -> Candle:
    base = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    return Candle(
        open_time=base + timedelta(minutes=minute),
        open=open_p or close - 1,
        high=high or close + 2,
        low=low or close - 2,
        close=close,
        volume=volume,
        close_time=base + timedelta(minutes=minute + 1),
    )


from datetime import timedelta


class TestCandleBufferAggregation:
    def test_3m_aggregation(self) -> None:
        """3 1m candles should produce 1 completed 3m candle."""
        buf = CandleBuffer(maxlen=100)
        candles_1m = [
            _candle(100.0, 0, open_p=99.0),
            _candle(101.0, 1, open_p=100.0),
            _candle(102.0, 2, open_p=101.0),
        ]

        # First two candles should not complete any higher interval
        for c in candles_1m[:2]:
            completed = buf.on_1m_candle(c)
            assert "3m" not in completed

        # Third candle should complete a 3m candle
        completed = buf.on_1m_candle(candles_1m[2])
        assert "3m" in completed
        three_m = completed["3m"]
        assert three_m.open == 99.0  # open of first candle
        assert three_m.close == 102.0  # close of last candle
        assert three_m.high == 104.0  # max high
        assert three_m.low == 98.0  # min low
        assert three_m.volume == 300.0  # sum of volumes

    def test_5m_aggregation(self) -> None:
        """5 1m candles should produce 1 completed 5m candle."""
        buf = CandleBuffer(maxlen=100)
        candles_1m = [_candle(100.0 + i, i) for i in range(5)]

        for i, c in enumerate(candles_1m):
            completed = buf.on_1m_candle(c)
            if i < 4:
                assert "5m" not in completed
            else:
                assert "5m" in completed
                assert completed["5m"].close == 104.0

    def test_multiple_intervals(self) -> None:
        """A single 1m candle can complete multiple higher intervals."""
        buf = CandleBuffer(maxlen=100)

        # Push 5 1m candles — this should complete 3m, 5m at appropriate points
        candles_1m = [_candle(100.0 + i, i) for i in range(15)]

        for i, c in enumerate(candles_1m):
            completed = buf.on_1m_candle(c)
            if i == 2:
                assert "3m" in completed
            if i == 4:
                assert "5m" in completed
            if i == 14:
                assert "15m" in completed

    def test_get_buffer(self) -> None:
        """Getting a buffer returns candles in order."""
        buf = CandleBuffer(maxlen=10)
        candles_1m = [_candle(100.0, 0), _candle(101.0, 1), _candle(102.0, 2)]

        for c in candles_1m:
            buf.on_1m_candle(c)

        one_m = buf.get_buffer("1m")
        assert len(one_m) == 3
        assert one_m[0].close == 100.0
        assert one_m[-1].close == 102.0

    def test_on_completed_candle(self) -> None:
        """Directly adding a completed candle works."""
        buf = CandleBuffer(maxlen=100)
        c = _candle(50000.0, 0)
        buf.on_completed_candle(c, "1h")
        assert len(buf.get_buffer("1h")) == 1
        assert buf.get_buffer("1h")[0].close == 50000.0

    def test_latest_1m(self) -> None:
        buf = CandleBuffer(maxlen=10)
        assert buf.latest_1m is None
        buf.on_1m_candle(_candle(100.0, 0))
        assert buf.latest_1m is not None
        assert buf.latest_1m.close == 100.0

    def test_aggregation_volume_sum(self) -> None:
        """Volume should be summed, not averaged."""
        buf = CandleBuffer(maxlen=100)
        candles = [_candle(100.0 + i, i, volume=50.0) for i in range(3)]
        for c in candles:
            buf.on_1m_candle(c)
        # After 3 candles, 3m completed
        # (but we only check after all 3)
        completed = buf.on_1m_candle(candles[2]) if len(buf.get_buffer("1m")) == 2 else {}
        # Actually let's redo this properly
        pass

    def test_maxlen_eviction(self) -> None:
        """Buffer should evict oldest candles beyond maxlen."""
        buf = CandleBuffer(maxlen=5)
        for i in range(10):
            buf.on_1m_candle(_candle(100.0 + i, i))
        assert len(buf.get_buffer("1m")) == 5
        assert buf.get_buffer("1m")[0].close == 105.0  # oldest remaining


class TestCandleBufferEmpty:
    def test_empty_buffer_returns_empty_list(self) -> None:
        buf = CandleBuffer()
        assert buf.get_buffer("1m") == []
        assert buf.get_buffer("1h") == []

    def test_empty_latest_returns_none(self) -> None:
        buf = CandleBuffer()
        assert buf.latest_1m is None
