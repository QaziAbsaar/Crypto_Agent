"""Tests for configuration loading."""

from __future__ import annotations

from crypto_agent.config import Config, IndicatorConfig, ModelConfig, RiskConfig, NewsConfig


class TestConfig:
    def test_default_symbol(self) -> None:
        cfg = Config()
        assert cfg.symbol == "BTCUSDT"

    def test_default_intervals(self) -> None:
        cfg = Config()
        assert "1m" in cfg.intervals
        assert "1h" in cfg.intervals
        assert "1d" in cfg.intervals

    def test_nested_indicator_config(self) -> None:
        cfg = Config()
        assert cfg.indicators.rsi_period == 14
        assert cfg.indicators.macd_fast == 12

    def test_nested_model_config(self) -> None:
        cfg = Config()
        assert cfg.model.lstm_seq_length == 60
        assert cfg.model.ensemble_lstm_weight == 0.4

    def test_nested_risk_config(self) -> None:
        cfg = Config()
        assert cfg.risk.kelly_fraction == 0.25
        assert cfg.risk.stop_loss_atr_multiple == 1.5

    def test_nested_news_config(self) -> None:
        cfg = Config()
        assert cfg.news.mode == "keyword"
        assert len(cfg.news.feeds) == 7


class TestIndicatorConfig:
    def test_defaults(self) -> None:
        cfg = IndicatorConfig()
        assert cfg.rsi_period == 14
        assert cfg.bollinger_std == 2.0
        assert cfg.fdiff_order == 0.5


class TestModelConfig:
    def test_defaults(self) -> None:
        cfg = ModelConfig()
        assert cfg.lstm_units == [128, 64]
        assert cfg.xgb_n_estimators == 500
        assert cfg.dynamic_weighting is True


class TestRiskConfig:
    def test_defaults(self) -> None:
        cfg = RiskConfig()
        assert cfg.var_confidence == 0.95
        assert cfg.kelly_fraction == 0.25


class TestNewsConfig:
    def test_defaults(self) -> None:
        cfg = NewsConfig()
        assert cfg.mode == "keyword"
        assert cfg.max_headlines == 12
