"""Vectorized technical indicators using numpy.

Every function operates on full arrays and returns complete series.
The convenience function ``calculate_indicators`` returns the final
snapshot as an ``IndicatorSnapshot`` dataclass (backward-compatible
with the rule-based scoring engine).

For the ML feature pipeline, call the individual series functions
directly and slice to the desired window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from crypto_agent.market_data import Candle


# ---------------------------------------------------------------------------
# Data-CLASS — backward compatible with rule-based scoring engine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IndicatorSnapshot:
    # --- existing fields (kept for backward compat) ---
    rsi: float
    macd: float
    macd_signal: float
    macd_histogram: float
    ema_20: float
    ema_50: float
    bollinger_upper: float
    bollinger_middle: float
    bollinger_lower: float
    atr: float
    # --- new fields ---
    obv: float
    stochastic_rsi: float
    ichimoku_conversion: float
    ichimoku_base: float
    ichimoku_span_a: float
    ichimoku_span_b: float
    fib_0_236: float
    fib_0_382: float
    fib_0_5: float
    fib_0_618: float
    fib_0_786: float
    vwap: float
    mfi: float
    williams_r: float
    cmf: float
    psar: float
    keltner_upper: float
    keltner_lower: float
    donchian_upper: float
    donchian_lower: float
    cvd: float


# ---------------------------------------------------------------------------
# Vectorized helpers
# ---------------------------------------------------------------------------


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    """Exponential Moving Average — full series, O(n)."""
    if len(values) < 1:
        return np.array([])
    multiplier = 2.0 / (period + 1)
    result = np.empty_like(values)
    result[0] = values[0]
    for i in range(1, len(values)):
        result[i] = (values[i] - result[i - 1]) * multiplier + result[i - 1]
    return result


def _sma(values: np.ndarray, period: int) -> np.ndarray:
    """Simple Moving Average — full series, vectorized."""
    if len(values) < period:
        return np.full(len(values), np.nan, dtype=np.float64)
    result = np.full(len(values), np.nan, dtype=np.float64)
    result[period - 1:] = sliding_window_view(values, period).mean(axis=1)
    return result


def _rolling_std(values: np.ndarray, period: int) -> np.ndarray:
    """Rolling population std (ddof=0) — full series, vectorized."""
    if len(values) < period:
        return np.full(len(values), np.nan, dtype=np.float64)
    result = np.full(len(values), np.nan, dtype=np.float64)
    result[period - 1:] = sliding_window_view(values, period).std(axis=1)
    return result


def _max_high(highs: np.ndarray, period: int) -> np.ndarray:
    """Rolling maximum — full series, vectorized."""
    if len(highs) < period:
        return np.full(len(highs), np.nan, dtype=np.float64)
    result = np.full(len(highs), np.nan, dtype=np.float64)
    result[period - 1:] = sliding_window_view(highs, period).max(axis=1)
    return result


def _min_low(lows: np.ndarray, period: int) -> np.ndarray:
    """Rolling minimum — full series, vectorized."""
    if len(lows) < period:
        return np.full(len(lows), np.nan, dtype=np.float64)
    result = np.full(len(lows), np.nan, dtype=np.float64)
    result[period - 1:] = sliding_window_view(lows, period).min(axis=1)
    return result


def _rolling_sum(values: np.ndarray, period: int) -> np.ndarray:
    """Rolling sum via cumsum — O(n). Index i sums values[i-period+1 : i+1]."""
    csum = np.concatenate(([0.0], np.cumsum(values, dtype=np.float64)))
    result = np.full(len(values), np.nan, dtype=np.float64)
    result[period - 1:] = csum[period:] - csum[:-period]
    return result


# ---------------------------------------------------------------------------
# Individual indicator series functions
# ---------------------------------------------------------------------------


def rsi_series(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """RSI series — returns values in [0, 100]."""
    if len(closes) < period + 1:
        return np.full_like(closes, np.nan)
    diffs = np.diff(closes)
    gains = np.where(diffs > 0, diffs, 0.0)
    losses = np.where(diffs < 0, -diffs, 0.0)

    avg_gain = np.empty_like(closes)
    avg_loss = np.empty_like(closes)
    avg_gain[:period] = np.nan
    avg_loss[:period] = np.nan

    avg_gain[period] = np.mean(gains[:period])
    avg_loss[period] = np.mean(losses[:period])

    for i in range(period + 1, len(closes)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i - 1]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i - 1]) / period

    rs = np.full_like(closes, np.nan)
    mask = avg_loss > 0
    rs[mask] = avg_gain[mask] / avg_loss[mask]
    rs[~mask & ~np.isnan(avg_gain)] = 100.0  # no loss → RSI = 100

    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def macd_series(
    closes: np.ndarray,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (macd_line, signal_line, histogram)."""
    ema_fast = _ema(closes, fast)
    ema_slow = _ema(closes, slow)
    macd = ema_fast - ema_slow
    sig = _ema(macd, signal)
    hist = macd - sig
    return macd, sig, hist


def bollinger_bands_series(
    closes: np.ndarray,
    period: int = 20,
    deviations: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (middle, upper, lower) series."""
    middle = _sma(closes, period)
    std = _rolling_std(closes, period)
    upper = middle + deviations * std
    lower = middle - deviations * std
    return middle, upper, lower


def atr_series(candles: list[Candle], period: int = 14) -> np.ndarray:
    """ATR series."""
    highs = np.array([c.high for c in candles], dtype=np.float64)
    lows = np.array([c.low for c in candles], dtype=np.float64)
    closes = np.array([c.close for c in candles], dtype=np.float64)
    return _atr_from_arrays(highs, lows, closes, period)


def obv_series(closes: np.ndarray, volumes: np.ndarray) -> np.ndarray:
    """On-Balance Volume series — cumulative, vectorized."""
    n = len(closes)
    if n < 2:
        return np.full(n, np.nan)
    signs = np.sign(np.diff(closes))
    return np.concatenate(
        ([volumes[0]], volumes[0] + np.cumsum(signs * volumes[1:]))
    )


def stochastic_rsi_series(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Stochastic RSI in [0, 100] — vectorized."""
    rsi = rsi_series(closes, period)
    stoch = np.full_like(rsi, np.nan)
    n = len(rsi)
    if n < period * 2:
        return stoch

    windows = sliding_window_view(rsi, period)  # row j covers rsi[j : j+period]
    idx = np.arange(period * 2 - 1, n)
    rows = idx - period + 1
    mins = windows[rows].min(axis=1)
    maxs = windows[rows].max(axis=1)
    spread = maxs - mins
    with np.errstate(invalid="ignore", divide="ignore"):
        stoch[idx] = np.where(
            spread > 0, (rsi[idx] - mins) / spread * 100, 50.0
        )
    return stoch


def ichimoku_series(
    highs: np.ndarray,
    lows: np.ndarray,
    conversion: int = 9,
    base: int = 26,
    span_b_period: int = 52,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (conversion_line, base_line, span_a, span_b).

    Note: spans are *not* shifted forward — caller shifts if needed.
    """
    conv = (_max_high(highs, conversion) + _min_low(lows, conversion)) / 2.0
    base_line = (_max_high(highs, base) + _min_low(lows, base)) / 2.0
    span_b = (_max_high(highs, span_b_period) + _min_low(lows, span_b_period)) / 2.0

    # span_a = (conv + base) / 2
    span_a = (conv + base_line) / 2.0

    return conv, base_line, span_a, span_b


def fibonacci_levels(
    highs: np.ndarray,
    lows: np.ndarray,
    lookback: int = 120,
    levels: tuple[float, ...] = (0.236, 0.382, 0.5, 0.618, 0.786),
) -> dict[float, np.ndarray]:
    """Fibonacci retracement levels from most recent swing high/low.

    Returns dict: level -> series of retracement prices.
    """
    n = len(highs)
    fib_series: dict[float, np.ndarray] = {lvl: np.full(n, np.nan) for lvl in levels}
    if n < lookback:
        return fib_series

    window_high = sliding_window_view(highs, lookback).max(axis=1)
    window_low = sliding_window_view(lows, lookback).min(axis=1)
    diff = window_high - window_low
    for lvl in levels:
        fib_series[lvl][lookback - 1:] = window_high - diff * lvl

    return fib_series


def vwap_series(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    period: int = 20,
) -> np.ndarray:
    """Volume Weighted Average Price — rolling, vectorized."""
    n = len(closes)
    if n < period:
        return np.full(n, np.nan)

    typical = (highs + lows + closes) / 3.0
    pv_sum = _rolling_sum(typical * volumes, period)
    v_sum = _rolling_sum(volumes, period)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(v_sum > 0, pv_sum / v_sum, np.nan)


def mfi_series(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """Money Flow Index (volume-weighted RSI-like) — vectorized."""
    n = len(closes)
    mfi = np.full(n, np.nan)
    if n < period + 1:
        return mfi

    typical = (highs + lows + closes) / 3.0
    money_flow = typical * volumes

    typ_diff = np.diff(typical)
    positive_flow = np.zeros(n)
    negative_flow = np.zeros(n)
    positive_flow[1:] = np.where(typ_diff > 0, money_flow[1:], 0.0)
    negative_flow[1:] = np.where(typ_diff < 0, money_flow[1:], 0.0)

    pos_sum = _rolling_sum(positive_flow, period)
    neg_sum = _rolling_sum(negative_flow, period)

    idx = np.arange(period, n)
    ps, ns = pos_sum[idx], neg_sum[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        mfi[idx] = np.where(
            ns > 0,
            100.0 - (100.0 / (1.0 + ps / np.where(ns > 0, ns, 1.0))),
            np.where(ps > 0, 100.0, 50.0),
        )
    return mfi


def williams_r_series(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """Williams %R in [-100, 0]."""
    highest = _max_high(highs, period)
    lowest = _min_low(lows, period)
    wr = -100.0 * (highest - closes) / (highest - lowest)
    return wr


def cmf_series(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    period: int = 20,
) -> np.ndarray:
    """Chaikin Money Flow — vectorized."""
    n = len(closes)
    if n < period:
        return np.full(n, np.nan)

    # Money Flow Multiplier
    with np.errstate(invalid="ignore", divide="ignore"):
        mfm = np.where(
            highs != lows,
            ((closes - lows) - (highs - closes)) / (highs - lows),
            0.0,
        )
    mfv = mfm * volumes

    sum_mfv = _rolling_sum(mfv, period)
    sum_v = _rolling_sum(volumes, period)
    cmf = np.full(n, np.nan)
    valid = np.arange(period - 1, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        cmf[valid] = np.where(sum_v[valid] > 0, sum_mfv[valid] / sum_v[valid], 0.0)
    return cmf


def psar_series(
    highs: np.ndarray,
    lows: np.ndarray,
    acceleration: float = 0.02,
    maximum: float = 0.2,
) -> np.ndarray:
    """Parabolic SAR — returns SAR series."""
    n = len(highs)
    sar = np.full(n, np.nan)
    if n < 2:
        return sar

    # Start: assume uptrend
    uptrend = True
    af = acceleration
    ep = lows[0]  # extreme point (low in downtrend, high in uptrend)
    sar[0] = highs[0]  # initial SAR below price

    for i in range(1, n):
        if uptrend:
            sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
            # Don't exceed prior two lows
            sar[i] = min(sar[i], lows[i - 1], lows[i - 2] if i >= 2 else lows[i - 1])
            if lows[i] < sar[i]:
                uptrend = False
                sar[i] = ep  # switch SAR to prior EP
                af = acceleration
                ep = highs[i]
        else:
            sar[i] = sar[i - 1] + af * (ep - sar[i - 1])
            sar[i] = max(sar[i], highs[i - 1], highs[i - 2] if i >= 2 else highs[i - 1])
            if highs[i] > sar[i]:
                uptrend = True
                sar[i] = ep
                af = acceleration
                ep = lows[i]

        # Update AF and EP
        if uptrend:
            if highs[i] > ep:
                ep = highs[i]
                af = min(af + acceleration, maximum)
        else:
            if lows[i] < ep:
                ep = lows[i]
                af = min(af + acceleration, maximum)

    return sar


def keltner_channels_series(
    closes: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    period: int = 20,
    multiplier: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Keltner Channels — returns (upper, lower) series."""
    ema = _ema(closes, period)
    atr = _atr_from_arrays(highs, lows, closes, period)
    upper = ema + multiplier * atr
    lower = ema - multiplier * atr
    return upper, lower


def donchian_channels_series(
    highs: np.ndarray,
    lows: np.ndarray,
    period: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Donchian Channels — returns (upper, lower) series."""
    upper = _max_high(highs, period)
    lower = _min_low(lows, period)
    return upper, lower


def _atr_from_arrays(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 14,
) -> np.ndarray:
    """ATR from arrays (internal helper to avoid Candle dependency)."""
    n = len(highs)
    atr = np.full(n, np.nan)
    if n < period + 1:
        return atr

    # True range — vectorized
    tr = np.empty(n)
    tr[0] = highs[0] - lows[0]
    tr[1:] = np.maximum.reduce([
        highs[1:] - lows[1:],
        np.abs(highs[1:] - closes[:-1]),
        np.abs(lows[1:] - closes[:-1]),
    ])

    # Wilder smoothing (recursive — stays a loop)
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


def cvd_series(
    closes: np.ndarray,
    volumes: np.ndarray,
    opens: np.ndarray | None = None,
) -> np.ndarray:
    """Cumulative Volume Delta — approximated from klines.

    CVD = cumsum(volume * sign(close - open)).
    Positive delta = buying pressure, negative = selling pressure.

    When ``opens`` is unavailable, falls back to close-to-close direction
    (equivalent to OBV increments).
    """
    n = len(closes)
    if n < 2:
        return np.full(n, np.nan)

    if opens is not None:
        delta = volumes * np.sign(closes - opens)
    else:
        delta = np.empty(n)
        delta[0] = 0.0
        delta[1:] = volumes[1:] * np.sign(np.diff(closes))
    return np.cumsum(delta)


# ---------------------------------------------------------------------------
# Legacy snapshot function — returns final values as IndicatorSnapshot
# ---------------------------------------------------------------------------


def calculate_indicators(candles: list[Candle]) -> IndicatorSnapshot:
    """Compute all indicators and return the final snapshot.

    This is the backward-compatible entry point used by the rule-based
    scoring engine.  For the ML pipeline, call the ``*_series`` functions
    directly.
    """
    if len(candles) < 60:
        raise ValueError("at least 60 candles required")

    closes = np.array([c.close for c in candles])
    highs = np.array([c.high for c in candles])
    lows = np.array([c.low for c in candles])
    volumes = np.array([c.volume for c in candles])
    opens = np.array([c.open for c in candles])

    # --- Existing indicators ---
    rsi = rsi_series(closes, 14)
    macd, macd_sig, macd_hist = macd_series(closes, 12, 26, 9)
    ema_20 = _ema(closes, 20)
    ema_50 = _ema(closes, 50)
    bb_mid, bb_upper, bb_lower = bollinger_bands_series(closes, 20, 2)
    atr = _atr_from_arrays(highs, lows, closes, 14)

    # --- New indicators ---
    obv = obv_series(closes, volumes)
    stoch_rsi = stochastic_rsi_series(closes, 14)
    ic_conv, ic_base, ic_sa, ic_sb = ichimoku_series(highs, lows, 9, 26, 52)
    fib = fibonacci_levels(highs, lows, 120)
    vw = vwap_series(highs, lows, closes, volumes, 20)
    mf = mfi_series(highs, lows, closes, volumes, 14)
    wr = williams_r_series(highs, lows, closes, 14)
    chmf = cmf_series(highs, lows, closes, volumes, 20)
    ps = psar_series(highs, lows, 0.02, 0.2)
    kelt_u, kelt_l = keltner_channels_series(closes, highs, lows, 20, 1.5)
    don_u, don_l = donchian_channels_series(highs, lows, 20)
    cvd = cvd_series(closes, volumes, opens)

    return IndicatorSnapshot(
        # existing
        rsi=float(rsi[-1]),
        macd=float(macd[-1]),
        macd_signal=float(macd_sig[-1]),
        macd_histogram=float(macd_hist[-1]),
        ema_20=float(ema_20[-1]),
        ema_50=float(ema_50[-1]),
        bollinger_upper=float(bb_upper[-1]),
        bollinger_middle=float(bb_mid[-1]),
        bollinger_lower=float(bb_lower[-1]),
        atr=float(atr[-1]),
        # new
        obv=float(obv[-1]),
        stochastic_rsi=float(stoch_rsi[-1]),
        ichimoku_conversion=float(ic_conv[-1]),
        ichimoku_base=float(ic_base[-1]),
        ichimoku_span_a=float(ic_sa[-1]),
        ichimoku_span_b=float(ic_sb[-1]),
        fib_0_236=float(fib[0.236][-1]),
        fib_0_382=float(fib[0.382][-1]),
        fib_0_5=float(fib[0.5][-1]),
        fib_0_618=float(fib[0.618][-1]),
        fib_0_786=float(fib[0.786][-1]),
        vwap=float(vw[-1]),
        mfi=float(mf[-1]),
        williams_r=float(wr[-1]),
        cmf=float(chmf[-1]),
        psar=float(ps[-1]),
        keltner_upper=float(kelt_u[-1]),
        keltner_lower=float(kelt_l[-1]),
        donchian_upper=float(don_u[-1]),
        donchian_lower=float(don_l[-1]),
        cvd=float(cvd[-1]),
    )


# ---------------------------------------------------------------------------
# Marker: list of all indicator names (for feature pipeline reference)
# ---------------------------------------------------------------------------

ALL_INDICATOR_NAMES: list[str] = [
    "rsi",
    "macd",
    "macd_signal",
    "macd_histogram",
    "ema_20",
    "ema_50",
    "bollinger_upper",
    "bollinger_middle",
    "bollinger_lower",
    "atr",
    "obv",
    "stochastic_rsi",
    "ichimoku_conversion",
    "ichimoku_base",
    "ichimoku_span_a",
    "ichimoku_span_b",
    "fib_0_236",
    "fib_0_382",
    "fib_0_5",
    "fib_0_618",
    "fib_0_786",
    "vwap",
    "mfi",
    "williams_r",
    "cmf",
    "psar",
    "keltner_upper",
    "keltner_lower",
    "donchian_upper",
    "donchian_lower",
    "cvd",
]
