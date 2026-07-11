"""Multi-timeframe feature engineering pipeline.

Transforms raw candles from multiple intervals into a single feature
matrix (DataFrame) aligned to the base interval (1m).

Flow:
  1. Compute indicator series for each interval (vectorized, O(n))
  2. Build DataFrames indexed by candle close_time
  3. Resample all higher-interval features to base interval (forward-fill)
  4. Concatenate into single feature matrix
  5. Add lagged features for sequence models
  6. Normalize (rolling z-score)
  7. Optionally reduce dimensionality (PCA)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from crypto_agent.indicators import ALL_INDICATOR_NAMES
from crypto_agent.market_data import Candle

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Interval metadata
# ---------------------------------------------------------------------------

# All supported intervals with their duration in minutes.
INTERVAL_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}

# Intervals sorted by duration (ascending).
SORTED_INTERVALS = sorted(INTERVAL_MINUTES, key=lambda k: INTERVAL_MINUTES[k])


def _interval_minutes(interval: str) -> int:
    """Convert interval string to minutes."""
    if interval in INTERVAL_MINUTES:
        return INTERVAL_MINUTES[interval]
    # parse like "45m", "2h", "7d"
    import re
    m = re.match(r"(\d+)([mhd])", interval)
    if not m:
        raise ValueError(f"unknown interval: {interval}")
    val = int(m.group(1))
    unit = m.group(2)
    return {"m": val, "h": val * 60, "d": val * 1440}[unit]


# ---------------------------------------------------------------------------
# Fractional differencing
# ---------------------------------------------------------------------------


def fractional_diff(
    series: np.ndarray,
    d: float = 0.3,
    window: int = 60,
) -> np.ndarray:
    """Fractionally difference a series (fixed-length window).

    Uses a fixed window of ``window`` weights from the binomial series,
    truncated to the available data length.  This preserves the majority
    of autocorrelation memory while achieving approximate stationarity.

    The optimal ``d`` is asset-dependent.  A grid search in [0.1, 0.9]
    per asset is recommended for production use.

    Args:
        series: Input price series.
        d: Differencing order (0 < d < 1).  Default 0.3 retains more
           memory (less stationary) than 0.5.
        window: Number of weight terms to include.  Longer = more
                accurate but more NaN prefix rows.  Default 60.

    Returns:
        Fractionally differenced series.  First ``min(window, n) - 1``
        entries are NaN.

    Reference:
        Marco Lopez de Prado (2018) — *Advances in Financial Machine
        Learning*, Algorithm 5.1 (fixed-length window fractional
        differencing).
    """
    n = len(series)
    if n < 2:
        return np.full(n, np.nan)

    wlen = min(window, n - 1)

    w = np.empty(wlen)
    w[0] = 1.0
    for k in range(1, wlen):
        w[k] = -w[k - 1] * (d - k + 1) / k

    out = np.full(n, np.nan)
    for t in range(wlen - 1, n):
        out[t] = np.dot(w, series[t - wlen + 1 : t + 1])

    return out


# ---------------------------------------------------------------------------
# Feature computation per interval
# ---------------------------------------------------------------------------


def compute_interval_features(
    candles: list[Candle],
    interval: str,
) -> pd.DataFrame:
    """Compute all indicator series for a single interval.

    Returns DataFrame with columns = indicator names, index = close_time.
    """
    if len(candles) < 60:
        log.warning("%s: only %d candles, features may be incomplete", interval, len(candles))

    # Use cached imports — numpy arrays from Candle fields
    closes = np.array([c.close for c in candles], dtype=np.float64)
    highs = np.array([c.high for c in candles], dtype=np.float64)
    lows = np.array([c.low for c in candles], dtype=np.float64)
    volumes = np.array([c.volume for c in candles], dtype=np.float64)
    opens = np.array([c.open for c in candles], dtype=np.float64)
    times = pd.DatetimeIndex([c.close_time for c in candles])

    # Lazy-import each series function — we reference them by name
    from crypto_agent.indicators import (
        rsi_series,
        macd_series,
        bollinger_bands_series,
        atr_series,
        obv_series,
        stochastic_rsi_series,
        ichimoku_series,
        fibonacci_levels,
        vwap_series,
        mfi_series,
        williams_r_series,
        cmf_series,
        psar_series,
        keltner_channels_series,
        donchian_channels_series,
        cvd_series,
        _ema,
    )

    data: dict[str, np.ndarray] = {}

    # --- Existing ---
    data["rsi"] = rsi_series(closes, 14)
    macd, macd_sig, macd_hist = macd_series(closes, 12, 26, 9)
    data["macd"] = macd
    data["macd_signal"] = macd_sig
    data["macd_histogram"] = macd_hist
    data["ema_20"] = _ema(closes, 20)
    data["ema_50"] = _ema(closes, 50)
    bb_mid, bb_up, bb_low = bollinger_bands_series(closes, 20, 2)
    data["bollinger_middle"] = bb_mid
    data["bollinger_upper"] = bb_up
    data["bollinger_lower"] = bb_low
    data["atr"] = atr_series([c for c in candles], 14)  # list needed for ATR

    # --- New ---
    data["obv"] = obv_series(closes, volumes)
    data["stochastic_rsi"] = stochastic_rsi_series(closes, 14)
    ic_conv, ic_base, ic_sa, ic_sb = ichimoku_series(highs, lows, 9, 26, 52)
    data["ichimoku_conversion"] = ic_conv
    data["ichimoku_base"] = ic_base
    data["ichimoku_span_a"] = ic_sa
    data["ichimoku_span_b"] = ic_sb

    fib = fibonacci_levels(highs, lows, 120)
    for lvl, series in fib.items():
        data[f"fib_{lvl}"] = series

    data["vwap"] = vwap_series(highs, lows, closes, volumes, 20)
    data["mfi"] = mfi_series(highs, lows, closes, volumes, 14)
    data["williams_r"] = williams_r_series(highs, lows, closes, 14)
    data["cmf"] = cmf_series(highs, lows, closes, volumes, 20)
    data["psar"] = psar_series(highs, lows, 0.02, 0.2)
    kelt_u, kelt_l = keltner_channels_series(closes, highs, lows, 20, 1.5)
    data["keltner_upper"] = kelt_u
    data["keltner_lower"] = kelt_l
    don_u, don_l = donchian_channels_series(highs, lows, 20)
    data["donchian_upper"] = don_u
    data["donchian_lower"] = don_l
    data["cvd"] = cvd_series(closes, volumes, opens)

    # Fractionally differenced close (stationary with memory preserved)
    # Use a default fdiff_order of 0.5 unless overridden elsewhere.
    data["fdiff"] = fractional_diff(closes, d=0.5)

    df = pd.DataFrame(data, index=times)

    # Remove columns that are entirely NaN
    df = df.dropna(axis=1, how="all")

    # Tag columns with interval prefix for multi-TF concat
    df = df.add_prefix(f"{interval}_")

    return df


# ---------------------------------------------------------------------------
# Resample helpers
# ---------------------------------------------------------------------------


def _resample_to_base(
    df: pd.DataFrame,
    base_freq: str,
    base_index: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Resample higher-interval features to the base interval via forward-fill.

    Args:
        df: Feature DataFrame with DatetimeIndex (close_time).
        base_freq: Base interval frequency string (e.g., "1min").
        base_index: Full DatetimeIndex at base resolution.

    Returns:
        DataFrame aligned to base_index, forward-filled.
    """
    # Reindex to base interval, forward-fill gaps
    aligned = df.reindex(base_index, method="ffill", tolerance=pd.Timedelta("10min"))
    return aligned


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def normalize_features(
    df: pd.DataFrame,
    window: int = 200,
    scaler: StandardScaler | None = None,
) -> pd.DataFrame:
    """Rolling z-score normalization.

    Uses a rolling window of `window` observations to estimate mean/std.
    If `scaler` is provided (inference mode), applies it transform-only.
    """
    if scaler:
        # Inference mode: use pre-fitted scaler
        cols = df.columns
        scaled = scaler.transform(df.fillna(method="ffill").fillna(0))
        return pd.DataFrame(scaled, index=df.index, columns=cols)

    # Training mode: rolling z-score
    rolled_mean = df.rolling(window=window, min_periods=1).mean()
    rolled_std = df.rolling(window=window, min_periods=1).std(ddof=0).replace(0, 1)
    normalized = (df - rolled_mean) / rolled_std
    return normalized


def add_lagged_features(
    df: pd.DataFrame,
    lags: list[int] | None = None,
) -> pd.DataFrame:
    """Add lagged copies of all features for sequence models.

    Args:
        df: Feature DataFrame.
        lags: List of lag offsets (e.g., [1, 3, 5, 10]).

    Returns:
        DataFrame with additional lag columns.
    """
    if lags is None:
        lags = [1, 3, 5, 10]

    # Drop lagged rows that would be NaN (prefix with NaN instead)
    lagged_dfs = [df]
    for lag in lags:
        shifted = df.shift(lag).add_suffix(f"_lag_{lag}")
        lagged_dfs.append(shifted)
    result = pd.concat(lagged_dfs, axis=1)
    return result


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def compute_features(
    candles_by_interval: dict[str, list[Candle]],
    base_interval: str = "1m",
    normalize: bool = True,
    add_lags: bool = True,
    n_pca_components: int | None = 60,
    fitted_scaler: StandardScaler | None = None,
    fitted_pca: PCA | None = None,
    fitted_columns: list[str] | None = None,
    return_pipeline: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Compute multi-timeframe feature matrix.

    Args:
        candles_by_interval: Dict mapping interval string to list of Candle.
        base_interval: Base interval to align all features to.
        normalize: If True, apply rolling z-score normalization.
        add_lags: If True, add lagged features for sequence models.
        n_pca_components: If set, reduce dimensionality via PCA.
        fitted_scaler: Pre-fitted StandardScaler (inference mode).
        fitted_pca: Pre-fitted PCA (inference mode).
        fitted_columns: Pre-PCA column names from training (inference mode).
            Features are reindexed to this exact column set so the PCA
            transform sees the same feature space it was fitted on.
        return_pipeline: If True, also return the fitted pipeline dict
            ({"pca", "columns", "n_features"}) for persistence.

    Returns:
        DataFrame with features aligned to base interval, or
        ``(DataFrame, pipeline_dict)`` when ``return_pipeline`` is True.
    """
    if not candles_by_interval:
        raise ValueError("no candle data provided")

    base_index: pd.DatetimeIndex | None = None

    interval_dfs: list[pd.DataFrame] = []
    for interval in SORTED_INTERVALS:
        if interval not in candles_by_interval:
            continue  # not requested — nothing to warn about
        candles = candles_by_interval[interval]
        if not candles or len(candles) < 30:
            log.warning("Skipping interval %s: insufficient candles (%s)", interval, len(candles or []))
            continue

        df_interval = compute_interval_features(candles, interval)
        if df_interval.empty:
            continue

        # Build base index from the base interval candles
        if interval == base_interval:
            base_index = df_interval.index

        interval_dfs.append(df_interval)

    if not interval_dfs:
        raise ValueError("no features could be computed from any interval")

    if base_index is None:
        # Fallback: use union of all indices
        base_index = pd.DatetimeIndex(
            sorted(set().union(*[df.index for df in interval_dfs]))
        )

    # Resample all non-base intervals to base interval
    resampled: list[pd.DataFrame] = []
    for df in interval_dfs:
        if len(df.index) == len(base_index) and df.index.equals(base_index):
            resampled.append(df)
        else:
            resampled.append(_resample_to_base(df, "1min", base_index))

    # Concatenate all feature columns
    combined = pd.concat(resampled, axis=1)

    # Forward-fill any remaining gaps, drop all-NaN columns, then drop NaN rows
    combined = combined.ffill().bfill()
    combined = combined.dropna(axis=1, how="all")
    combined = combined.dropna()

    if combined.empty:
        raise ValueError("feature matrix is empty after cleaning")

    # Normalize
    if normalize:
        combined = normalize_features(combined, window=200, scaler=fitted_scaler)

    # Add lags
    if add_lags:
        combined = add_lagged_features(combined)
        # Drop rows that have NaN from lagging
        combined = combined.dropna()

    # Align columns to the training-time feature space (inference mode).
    # Missing columns (e.g. an interval failed to fetch) are zero-filled;
    # extra columns are dropped. Without this, PCA.transform would either
    # crash or silently operate on a different feature ordering.
    if fitted_columns is not None:
        combined = combined.reindex(columns=fitted_columns, fill_value=0.0)

    pre_pca_columns = list(combined.columns)
    used_pca: PCA | None = fitted_pca

    # PCA dimensionality reduction
    if fitted_pca is not None:
        components = fitted_pca.transform(combined)
        n_out = components.shape[1]
        combined = pd.DataFrame(
            components, index=combined.index,
            columns=[f"pc_{i+1}" for i in range(n_out)],
        )
    elif n_pca_components and n_pca_components < combined.shape[1]:
        pca = PCA(n_components=n_pca_components, random_state=42)
        components = pca.fit_transform(combined)
        log.info(
            "PCA explained variance ratio: %.3f",
            pca.explained_variance_ratio_.sum(),
        )
        used_pca = pca
        combined = pd.DataFrame(
            components, index=combined.index,
            columns=[f"pc_{i+1}" for i in range(n_pca_components)],
        )

    if return_pipeline:
        pipeline = {
            "pca": used_pca,
            "columns": pre_pca_columns,
            "n_features": combined.shape[1],
        }
        return combined, pipeline

    return combined


# ---------------------------------------------------------------------------
# Feature pipeline persistence (train/inference consistency)
# ---------------------------------------------------------------------------

DEFAULT_PIPELINE_PATH = "config/models/feature_pipeline.joblib"


def save_pipeline(pipeline: dict[str, Any], path: str = DEFAULT_PIPELINE_PATH) -> str:
    """Persist the fitted feature pipeline (PCA + column list) to disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, str(p))
    log.info("Feature pipeline saved to %s", p)
    return str(p)


def load_pipeline(path: str = DEFAULT_PIPELINE_PATH) -> dict[str, Any] | None:
    """Load the fitted feature pipeline, or None if not present/corrupt."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        pipeline = joblib.load(str(p))
        if not isinstance(pipeline, dict) or "columns" not in pipeline:
            log.warning("Feature pipeline at %s has unexpected format", p)
            return None
        return pipeline
    except Exception as exc:
        log.warning("Failed to load feature pipeline %s: %s", p, exc)
        return None


# ---------------------------------------------------------------------------
# Snapshot feature vector (for single-point prediction)
# ---------------------------------------------------------------------------


def compute_feature_snapshot(
    candles_by_interval: dict[str, list[Candle]],
    **kwargs: object,
) -> pd.DataFrame:
    """Compute feature matrix for a single snapshot.

    Returns the last row (most recent) of the full feature matrix as
    a 1-row DataFrame, suitable for XGBoost/LSTM inference.
    """
    df = compute_features(candles_by_interval, **kwargs)  # type: ignore[arg-type]
    return df.iloc[[-1]]
