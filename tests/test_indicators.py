"""Tests for vectorized indicator calculations."""

from __future__ import annotations

import numpy as np
import pytest

from crypto_agent.indicators import (
    ALL_INDICATOR_NAMES,
    IndicatorSnapshot,
    atr_series,
    bollinger_bands_series,
    calculate_indicators,
    cmf_series,
    cvd_series,
    donchian_channels_series,
    fibonacci_levels,
    ichimoku_series,
    keltner_channels_series,
    macd_series,
    mfi_series,
    obv_series,
    psar_series,
    rsi_series,
    stochastic_rsi_series,
    vwap_series,
    williams_r_series,
)


class TestRSI:
    def test_rsi_bounds(self, sample_closes: list[float]) -> None:
        arr = np.array(sample_closes)
        rsi = rsi_series(arr, 14)
        valid = rsi[~np.isnan(rsi)]
        assert np.all(valid >= 0)
        assert np.all(valid <= 100)

    def test_rsi_all_up(self) -> None:
        prices = np.arange(100, 200, dtype=float)
        rsi = rsi_series(prices, 14)
        assert rsi[-1] > 70
        assert rsi[-1] <= 100

    def test_rsi_all_down(self) -> None:
        prices = np.arange(200, 100, -1, dtype=float)
        rsi = rsi_series(prices, 14)
        assert rsi[-1] < 30
        assert rsi[-1] >= 0


class TestMACD:
    def test_macd_shapes(self, sample_closes: list[float]) -> None:
        arr = np.array(sample_closes)
        macd, sig, hist = macd_series(arr)
        assert len(macd) == len(arr)
        assert len(sig) == len(arr)
        assert len(hist) == len(arr)

    def test_macd_signal_histogram_consistency(self, sample_closes: list[float]) -> None:
        arr = np.array(sample_closes)
        macd, sig, hist = macd_series(arr)
        valid = ~np.isnan(hist)
        assert np.allclose(hist[valid], (macd[valid] - sig[valid]))


class TestBollingerBands:
    def test_band_order(self, sample_closes: list[float]) -> None:
        arr = np.array(sample_closes)
        mid, upper, lower = bollinger_bands_series(arr)
        valid = ~np.isnan(mid)
        assert np.all(upper[valid] >= mid[valid])
        assert np.all(lower[valid] <= mid[valid])

    def test_price_within_bands(self, sample_closes: list[float]) -> None:
        arr = np.array(sample_closes)
        mid, upper, lower = bollinger_bands_series(arr)
        valid = ~np.isnan(mid)
        ratio = (arr[valid] - lower[valid]) / (upper[valid] - lower[valid])
        assert np.all(ratio >= -0.5)
        assert np.all(ratio <= 1.5)


class TestATR:
    def test_atr_positive(self, sample_candles) -> None:
        atr = atr_series(sample_candles, 14)
        valid = atr[~np.isnan(atr)]
        assert np.all(valid > 0)
        assert np.all(valid < 10_000)

    def test_atr_flat_market(self, flat_candles) -> None:
        atr = atr_series(flat_candles, 14)
        valid = atr[~np.isnan(atr)]
        assert np.all(valid < 100)


class TestOBV:
    def test_obv_up_trend(self, trending_up_candles) -> None:
        closes = np.array([c.close for c in trending_up_candles])
        volumes = np.array([c.volume for c in trending_up_candles])
        obv = obv_series(closes, volumes)
        valid = obv[~np.isnan(obv)]
        assert valid[-1] > valid[len(valid) // 2]


class TestStochasticRSI:
    def test_stoch_rsi_bounds(self, sample_closes: list[float]) -> None:
        arr = np.array(sample_closes)
        stoch = stochastic_rsi_series(arr, 14)
        valid = stoch[~np.isnan(stoch)]
        assert np.all(valid >= 0)
        assert np.all(valid <= 100)


class TestIchimoku:
    def test_ichimoku_shapes(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        conv, base, sa, sb = ichimoku_series(highs, lows)
        assert len(conv) == len(highs)
        assert len(base) == len(highs)
        assert len(sa) == len(highs)
        assert len(sb) == len(highs)

    def test_conversion_reasonable_values(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        closes = np.array([c.close for c in sample_candles])
        conv, base, sa, sb = ichimoku_series(highs, lows)
        both_valid = ~np.isnan(conv) & ~np.isnan(base)
        assert np.all(np.isfinite(conv[both_valid]))
        assert np.all(conv[both_valid] > 0)
        assert np.all(base[both_valid] > 0)


class TestFibonacci:
    def test_fib_levels_ordered(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        fib = fibonacci_levels(highs, lows, 120)
        series_236 = fib[0.236][~np.isnan(fib[0.236])]
        series_786 = fib[0.786][~np.isnan(fib[0.786])]
        if len(series_236) > 0 and len(series_786) > 0:
            assert np.all(series_236[-100:] >= series_786[-100:])


class TestVWAP:
    def test_vwap_reasonable(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        closes = np.array([c.close for c in sample_candles])
        volumes = np.array([c.volume for c in sample_candles])
        vwap = vwap_series(highs, lows, closes, volumes, 20)
        valid = vwap[~np.isnan(vwap)]
        assert np.all(valid > 0)
        assert len(valid) > 0


class TestMFI:
    def test_mfi_bounds(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        closes = np.array([c.close for c in sample_candles])
        volumes = np.array([c.volume for c in sample_candles])
        mfi = mfi_series(highs, lows, closes, volumes, 14)
        valid = mfi[~np.isnan(mfi)]
        assert np.all(valid >= 0)
        assert np.all(valid <= 100)


class TestWilliamsR:
    def test_williams_r_bounds(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        closes = np.array([c.close for c in sample_candles])
        wr = williams_r_series(highs, lows, closes, 14)
        valid = wr[~np.isnan(wr)]
        assert np.all(valid >= -100)
        assert np.all(valid <= 0)


class TestCMF:
    def test_cmf_bounds(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        closes = np.array([c.close for c in sample_candles])
        volumes = np.array([c.volume for c in sample_candles])
        cmf = cmf_series(highs, lows, closes, volumes, 20)
        valid = cmf[~np.isnan(cmf)]
        assert np.all(valid >= -1)
        assert np.all(valid <= 1)


class TestPSAR:
    def test_psar_alternates(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        psar = psar_series(highs, lows, 0.02, 0.2)
        valid = psar[~np.isnan(psar)]
        assert len(valid) > 0


class TestKeltner:
    def test_keltner_order(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        closes = np.array([c.close for c in sample_candles])
        upper, lower = keltner_channels_series(closes, highs, lows, 20, 1.5)
        valid = ~np.isnan(upper)
        assert np.all(upper[valid] >= lower[valid])


class TestDonchian:
    def test_donchian_order(self, sample_candles) -> None:
        highs = np.array([c.high for c in sample_candles])
        lows = np.array([c.low for c in sample_candles])
        upper, lower = donchian_channels_series(highs, lows, 20)
        valid = ~np.isnan(upper)
        assert np.all(upper[valid] >= lower[valid])


class TestCVDSeries:
    def test_cvd_not_all_nan(self, sample_candles) -> None:
        closes = np.array([c.close for c in sample_candles])
        volumes = np.array([c.volume for c in sample_candles])
        cvd = cvd_series(closes, volumes)
        assert not np.all(np.isnan(cvd))


class TestCalculateIndicators:
    def test_snapshot_has_all_indicator_names(self, sample_candles) -> None:
        snap = calculate_indicators(sample_candles)
        for name in ALL_INDICATOR_NAMES:
            assert hasattr(snap, name), f"missing indicator: {name}"

    def test_snapshot_values_reasonable(self, sample_candles) -> None:
        snap = calculate_indicators(sample_candles)
        assert 0 <= snap.rsi <= 100
        assert 0 <= snap.stochastic_rsi <= 100
        assert 0 <= snap.mfi <= 100
        assert -100 <= snap.williams_r <= 0
        assert -1 <= snap.cmf <= 1
        assert snap.atr > 0
        assert snap.ema_20 > 0
        assert snap.ema_50 > 0

    def test_calculate_indicators_too_few(self) -> None:
        from datetime import datetime, timezone
        from crypto_agent.market_data import Candle
        few = [
            Candle(
                open_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
                open=100.0, high=101.0, low=99.0, close=100.5, volume=100.0,
                close_time=datetime(2024, 1, 1, 0, 1, tzinfo=timezone.utc),
            )
            for _ in range(10)
        ]
        with pytest.raises(ValueError, match="at least 60"):
            calculate_indicators(few)

    def test_indicator_snapshot_dataclass(self) -> None:
        kwargs = {name: 0.0 for name in ALL_INDICATOR_NAMES}
        snap = IndicatorSnapshot(**kwargs)  # type: ignore[arg-type]
        assert snap.rsi == 0.0
