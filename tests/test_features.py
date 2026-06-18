"""Tests for multi-timeframe feature pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from crypto_agent.features import (
    add_lagged_features,
    compute_features,
    compute_interval_features,
    compute_feature_snapshot,
    normalize_features,
)
from crypto_agent.market_data import Candle


def _make_candles(n: int, start_price: float = 50000.0, interval_m: int = 1) -> list[Candle]:
    """Generate n candles with random walk."""
    np.random.seed(42)
    price = start_price
    base = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)
    candles: list[Candle] = []
    for i in range(n):
        price *= 1 + np.random.normal(0.0001, 0.002)
        candles.append(Candle(
            open_time=base + timedelta(minutes=i * interval_m),
            open=round(price * 0.999, 2),
            high=round(price * 1.002, 2),
            low=round(price * 0.998, 2),
            close=round(price, 2),
            volume=round(np.random.uniform(50, 500), 4),
            close_time=base + timedelta(minutes=(i + 1) * interval_m),
        ))
    return candles


class TestComputeIntervalFeatures:
    def test_returns_dataframe(self) -> None:
        candles = _make_candles(200)
        df = compute_interval_features(candles, "1m")
        assert not df.empty
        # Columns should be prefixed with "1m_"
        assert all(c.startswith("1m_") for c in df.columns)

    def test_has_expected_columns(self) -> None:
        candles = _make_candles(200)
        df = compute_interval_features(candles, "1m")
        assert "1m_rsi" in df.columns
        assert "1m_macd" in df.columns
        assert "1m_macd_histogram" in df.columns
        assert "1m_ema_20" in df.columns
        assert "1m_ema_50" in df.columns
        assert "1m_atr" in df.columns
        assert "1m_mfi" in df.columns
        assert "1m_obv" in df.columns

    def test_index_is_datetime(self) -> None:
        candles = _make_candles(100)
        df = compute_interval_features(candles, "1m")
        assert isinstance(df.index, pd.DatetimeIndex)

    def test_handles_few_candles(self) -> None:
        candles = _make_candles(10)
        df = compute_interval_features(candles, "1m")
        # Should not crash, may be empty or sparse
        assert df is not None


class TestNormalizeFeatures:
    def test_zscore_centers_data(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5] * 40})
        norm = normalize_features(df, window=10)
        # After warmup, values should be near 0 mean
        valid = norm.iloc[20:].dropna()
        if not valid.empty:
            mean_val = valid["a"].mean()
            assert abs(mean_val) < 1.0, f"mean={mean_val}"

    def test_handles_single_column(self) -> None:
        df = pd.DataFrame({"x": [10.0] * 50})
        norm = normalize_features(df, window=10)
        assert not norm.isna().all().all()


class TestAddLaggedFeatures:
    def test_adds_lag_columns(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5, 6, 7, 8]})
        lagged = add_lagged_features(df, lags=[1, 2])
        assert "a_lag_1" in lagged.columns
        assert "a_lag_2" in lagged.columns

    def test_lagged_values(self) -> None:
        df = pd.DataFrame({"a": [1, 2, 3, 4, 5]})
        lagged = add_lagged_features(df, lags=[1])
        assert lagged["a_lag_1"].iloc[2] == 2.0  # shifted by 1


class TestComputeFeatures:
    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="no candle data"):
            compute_features({})

    def test_single_interval(self) -> None:
        candles = _make_candles(200)
        result = compute_features({"1m": candles}, normalize=False, add_lags=False, n_pca_components=None)
        assert not result.empty
        assert result.shape[1] > 10  # many indicator columns

    def test_multi_interval(self) -> None:
        candles_1m = _make_candles(200, interval_m=1)
        candles_5m = _make_candles(40, interval_m=5)
        result = compute_features(
            {"1m": candles_1m, "5m": candles_5m},
            normalize=False,
            add_lags=False,
            n_pca_components=None,
        )
        assert not result.empty

    def test_feature_snapshot(self) -> None:
        candles_1m = _make_candles(200)
        snapshot = compute_feature_snapshot({"1m": candles_1m})
        assert snapshot.shape[0] == 1  # single row
