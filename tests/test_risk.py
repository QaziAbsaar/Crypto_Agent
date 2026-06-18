"""Tests for risk management module."""

from __future__ import annotations

import numpy as np
import pytest

from crypto_agent.config import RiskConfig
from crypto_agent.risk import (
    DynamicStopLoss,
    KellyPositionSizer,
    RegimeDetector,
    RiskMetrics,
    ValueAtRisk,
    compute_risk_metrics,
)


class TestRegimeDetector:
    def test_bull_trend(self) -> None:
        np.random.seed(42)
        noise = np.random.normal(0, 2, 200)
        trend = np.arange(0, 200, 1.0)
        closes = 100 + trend * 2 + noise  # strong uptrend with noise
        regime = RegimeDetector().detect(closes)
        assert regime in ("bull_trend", "high_volatility")

    def test_bear_trend(self) -> None:
        np.random.seed(42)
        noise = np.random.normal(0, 2, 200)
        trend = np.arange(200, 0, -1.0)
        closes = 100 + trend * 2 + noise  # strong downtrend with noise
        regime = RegimeDetector().detect(closes)
        assert regime in ("bear_trend", "high_volatility")

    def test_ranging(self) -> None:
        closes = 100 + np.sin(np.linspace(0, 10, 100)) * 2  # oscillation
        regime = RegimeDetector().detect(closes)
        assert regime in ("ranging", "low_volatility")

    def test_flat_market(self) -> None:
        closes = np.full(100, 100.0)
        regime = RegimeDetector().detect(closes)
        assert regime == "low_volatility"


class TestKellyPositionSizer:
    def test_high_confidence(self) -> None:
        sizer = KellyPositionSizer()
        sizing = sizer.size(confidence=0.8)
        assert sizing.fraction > 0
        assert sizing.side == "long"

    def test_low_confidence(self) -> None:
        sizer = KellyPositionSizer()
        sizing = sizer.size(confidence=0.2)
        assert sizing.fraction == 0.0
        assert sizing.side == "none"

    def test_max_position_cap(self) -> None:
        config = RiskConfig(max_position_size_pct=0.05)
        sizer = KellyPositionSizer(config)
        sizing = sizer.size(confidence=0.95)  # very high Kelly
        assert sizing.fraction <= 0.05

    def test_fractional_kelly(self) -> None:
        config = RiskConfig(kelly_fraction=0.25)
        sizer = KellyPositionSizer(config)
        sizing = sizer.size(confidence=0.75)
        # Full Kelly would be (0.75*1.5 - 0.25)/1.5 ≈ 0.583
        # Fractional 0.25 * 0.583 ≈ 0.146
        assert sizing.fraction < 0.15

    def test_regime_adjustment_high_vol(self) -> None:
        config = RiskConfig(kelly_fraction=1.0, max_position_size_pct=0.5)
        sizer = KellyPositionSizer(config)
        base = sizer.size(confidence=0.7, regime="ranging")
        vol = sizer.size(confidence=0.7, regime="high_volatility")
        assert vol.fraction < base.fraction  # should be halved

    def test_record_trade(self) -> None:
        sizer = KellyPositionSizer(win_loss_ratio=1.5)
        for _ in range(20):
            sizer.record_trade(True)  # all wins
        # No losses means update skipped, ratio stays at initial
        assert sizer.win_loss_ratio == 1.5

    def test_below_minimum_fraction(self) -> None:
        sizer = KellyPositionSizer()
        # Very low confidence but above 0.35 threshold
        sizing = sizer.size(confidence=0.36)
        # Kelly should be very tiny
        assert sizing.side in ("long", "none")


class TestValueAtRisk:
    def test_var_normal_returns(self) -> None:
        np.random.seed(42)
        returns = np.random.normal(0, 0.02, 1000)
        var = ValueAtRisk().compute(returns)
        assert var["var_95"] < 0  # VaR should be negative (loss)
        assert var["var_99"] < var["var_95"]  # 99% VaR is more extreme
        assert var["cvar_95"] <= var["var_95"]  # CVaR is worse or equal

    def test_var_insufficient_data(self) -> None:
        returns = np.array([0.01, 0.02])
        var = ValueAtRisk().compute(returns)
        assert var["var_95"] == 0.0


class TestDynamicStopLoss:
    def test_long_stop_below_entry(self) -> None:
        sl = DynamicStopLoss().calculate(
            entry_price=100.0,
            current_price=101.0,
            atr=2.0,
            regime="ranging",
            position_side="long",
        )
        assert sl["stop_loss"] < 100.0
        assert sl["take_profit"] > 100.0

    def test_short_stop_above_entry(self) -> None:
        sl = DynamicStopLoss().calculate(
            entry_price=100.0,
            current_price=99.0,
            atr=2.0,
            regime="ranging",
            position_side="short",
        )
        assert sl["stop_loss"] > 100.0
        assert sl["take_profit"] < 100.0

    def test_high_vol_wider_stop(self) -> None:
        cfg = RiskConfig(stop_loss_atr_multiple=1.5)
        ranging = DynamicStopLoss(cfg).calculate(100.0, 101.0, 2.0, "ranging", "long")
        high_vol = DynamicStopLoss(cfg).calculate(100.0, 101.0, 2.0, "high_volatility", "long")
        # High vol stop should be wider (further from entry)
        assert high_vol["stop_loss"] < ranging["stop_loss"]


class TestComputeRiskMetrics:
    def test_full_pipeline(self) -> None:
        np.random.seed(42)
        closes = 100 + np.cumsum(np.random.normal(0, 1, 200))
        metrics = compute_risk_metrics(closes, confidence=0.7)
        assert isinstance(metrics, RiskMetrics)
        assert metrics.regime in ("bull_trend", "bear_trend", "ranging", "high_volatility", "low_volatility")
        assert metrics.kelly_fraction >= 0

    def test_low_confidence_metrics(self) -> None:
        closes = np.full(100, 100.0)
        metrics = compute_risk_metrics(closes, confidence=0.2)
        assert metrics.position_size_pct == 0.0  # No position
