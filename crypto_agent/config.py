"""Type-safe configuration using pydantic-settings.

Config loads from:
1. Environment variables (prefixed with CRYPTO_AGENT_)
2. .env file
3. YAML config file (config/default.yaml)
4. Default values

Usage:
    from crypto_agent.config import Config
    cfg = Config()  # auto-loads from env/file
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class IndicatorConfig(BaseSettings):
    """Parameters for each technical indicator."""

    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bollinger_period: int = 20
    bollinger_std: float = 2.0
    ema_short: int = 20
    ema_long: int = 50
    atr_period: int = 14
    stoch_rsi_period: int = 14
    ichimoku_conversion: int = 9
    ichimoku_base: int = 26
    ichimoku_span_b: int = 52
    fib_levels: list[float] = [0.236, 0.382, 0.5, 0.618, 0.786]
    vwap_period: int = 20
    mfi_period: int = 14
    williams_r_period: int = 14
    cmf_period: int = 20
    psar_acceleration: float = 0.02
    psar_maximum: float = 0.2
    keltner_period: int = 20
    keltner_multiplier: float = 1.5
    donchian_period: int = 20
    fdiff_order: float = 0.5  # fractional differencing order (0 < d < 1)

    model_config = SettingsConfigDict(extra="ignore")


class ModelConfig(BaseSettings):
    """ML model architecture and training parameters."""

    lstm_seq_length: int = 60
    lstm_units: list[int] = [128, 64]
    lstm_dropout: float = 0.3
    lstm_learning_rate: float = 0.001
    lstm_epochs: int = 100
    lstm_batch_size: int = 64
    lstm_patience: int = 15

    xgb_n_estimators: int = 500
    xgb_max_depth: int = 8
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.7
    xgb_early_stopping_rounds: int = 50

    ensemble_lstm_weight: float = 0.4
    ensemble_xgb_weight: float = 0.6
    dynamic_weighting: bool = True
    dynamic_weighting_window: int = 100

    n_features: int = 60
    pca_components: int = 60

    # Corrective AI / Meta-labeling
    meta_label_enabled: bool = False  # gate trades via Probability of Profit
    meta_label_threshold: float = 0.55  # min PoP to let trade through
    meta_label_path: str = "config/models/metaclassifier.joblib"
    meta_label_n_estimators: int = 200
    meta_label_max_depth: int = 4
    meta_label_learning_rate: float = 0.05

    model_config = SettingsConfigDict(extra="ignore")


class RiskConfig(BaseSettings):
    """Risk management parameters."""

    kelly_fraction: float = 0.25
    max_position_size_pct: float = 0.1
    var_confidence: float = 0.95
    var_periods: int = 100
    stop_loss_atr_multiple: float = 1.5
    trailing_stop_activation_pct: float = 0.02
    regime_adx_threshold: int = 25

    model_config = SettingsConfigDict(extra="ignore")


class NewsConfig(BaseSettings):
    """News sentiment configuration."""

    mode: Literal["keyword", "finbert", "llm"] = "keyword"
    llm_api_url: str | None = "https://api.deepseek.com/v1/chat/completions"
    llm_api_key: str | None = None
    llm_model: str = "deepseek-chat"
    max_headlines: int = 12
    feeds: list[str] = [
        "https://cointelegraph.com/rss",
        "https://www.coindesk.com/arc/outboundfeeds/rss/",
        "https://decrypt.co/feed",
        "https://bitcoinmagazine.com/feed",
        "https://cryptoslate.com/feed/",
        "https://blockworks.co/feed/",
        "https://u.today/rss",
    ]

    model_config = SettingsConfigDict(extra="ignore")


class BacktestConfig(BaseSettings):
    """Backtesting parameters."""

    start_date: str = "2024-01-01"
    end_date: str = "2025-01-01"
    initial_capital: float = 10_000.0
    commission_pct: float = 0.001
    slippage_pct: float = 0.0005  # base half-spread (bid-ask proxy)
    enable_slippage_model: bool = True  # walk-the-book market impact
    proxy_spread_pct: float = 0.0005  # estimated bid-ask spread fraction

    model_config = SettingsConfigDict(extra="ignore")


class Config(BaseSettings):
    """Top-level application configuration.

    Loads from env vars (CRYPTO_AGENT_ prefix), .env file,
    or YAML config file.
    """

    symbol: str = "BTCUSDT"
    # Binance-supported kline intervals only ("10m" does not exist upstream)
    intervals: list[str] = [
        "1m", "3m", "5m", "15m", "30m", "1h", "4h", "1d",
    ]
    base_interval: str = "1m"
    max_candles_per_interval: int = 500
    prediction_horizon: int = 12
    prediction_threshold: float = 0.005
    fallback_to_rules: bool = True

    # Trading mode: "spot" or "futures"
    trading_mode: str = "spot"
    leverage: int = 1
    margin_mode: str = "isolated"  # "isolated" or "cross"

    indicators: IndicatorConfig = Field(default_factory=IndicatorConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    news: NewsConfig = Field(default_factory=NewsConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)

    model_config = SettingsConfigDict(
        env_prefix="CRYPTO_AGENT_",
        env_nested_delimiter="__",
        extra="ignore",
    )


def load_config(path: str | None = None) -> Config:
    """Load config from YAML file + env vars + defaults.

    Priority (highest wins): env vars > YAML file > defaults.

    Args:
        path: Path to a YAML config file. Defaults to ``config/default.yaml``.

    Returns:
        Populated Config instance.
    """
    yaml_path = path or "config/default.yaml"
    overrides: dict = {}

    if Path(yaml_path).exists():
        with open(yaml_path) as f:
            overrides = yaml.safe_load(f) or {}

    # Strip YAML keys that have corresponding env vars set
    # (env vars take highest priority; pydantic init kwargs override env,
    #  so we must exclude env-set keys from kwargs)
    prefix = "CRYPTO_AGENT_"
    env_top_keys: set[str] = set()
    for env_key in os.environ:
        if env_key.startswith(prefix):
            parts = env_key.removeprefix(prefix).lower().split("__")
            if parts:
                env_top_keys.add(parts[0])
    overrides = {k: v for k, v in overrides.items() if k.lower() not in env_top_keys}

    return Config(**overrides)  # env vars automatically override via pydantic
