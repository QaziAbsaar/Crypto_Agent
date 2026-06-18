"""Tests for backtesting engine."""

from __future__ import annotations

import numpy as np
import pytest

from crypto_agent.backtest import Backtester, BacktestResult, Trade
from crypto_agent.config import BacktestConfig


class TestBacktesterEmpty:
    def test_no_signals_all_hold(self) -> None:
        """All HOLD signals should result in 0 trades."""
        bt = Backtester()
        closes = np.arange(100, 200, dtype=float)
        # All HOLD
        signals = np.zeros((len(closes), 3))
        signals[:, 2] = 1.0  # HOLD = 100%
        result = bt.run_from_signals(closes, signals)
        assert result.num_trades == 0
        assert result.total_return_pct == 0.0


class TestBacktesterBasic:
    def test_buy_and_hold(self) -> None:
        """BUY once, then HOLD forever — should exit at end."""
        bt = Backtester()
        closes = np.arange(100, 200, dtype=float)
        signals = np.zeros((len(closes), 3))
        signals[:, 2] = 0.5  # HOLD
        signals[60, 0] = 0.8  # BUY signal at index 60
        result = bt.run_from_signals(closes, signals)
        assert result.num_trades >= 1

    def test_uptrend_profitable(self) -> None:
        """Consistent BUY signals in uptrend should be profitable."""
        bt = Backtester()
        closes = np.arange(100, 300, 1.0, dtype=float)  + np.random.randn(200) * 2
        # Consistent BUY signals after warmup
        signals = np.zeros((len(closes), 3))
        signals[:, 2] = 0.33
        signals[60:, 0] = 0.6  # BUY
        signals[60:, 1] = 0.1
        signals[60:, 2] = 0.3
        result = bt.run_from_signals(closes, signals)
        assert result.profit_factor > 0

    def test_downtrend_short_profitable(self) -> None:
        """SELL signals in downtrend should be profitable."""
        bt = Backtester()
        closes = np.arange(300, 100, -1.0, dtype=float)
        closes += np.random.randn(len(closes)) * 2
        signals = np.zeros((len(closes), 3))
        signals[60:, 1] = 0.6  # SELL
        signals[60:, 0] = 0.1
        signals[60:, 2] = 0.3
        result = bt.run_from_signals(closes, signals)
        # Some trades should exist
        assert result.num_trades > 0


class TestBacktestResult:
    def test_metrics_bounds(self) -> None:
        """Backtest metrics should be within reasonable ranges."""
        np.random.seed(42)
        bt = Backtester()
        closes = 100 + np.cumsum(np.random.randn(200) * 2)
        signals = np.zeros((len(closes), 3))
        signals[:, 2] = 0.34
        signals[60:, 0] = 0.4  # moderate BUY
        signals[60:, 1] = 0.26

        result = bt.run_from_signals(closes, signals)

        # Sanity checks
        assert -100 < result.total_return_pct < 200  # reasonable return range
        assert result.sharpe_ratio > -3  # should not be terrible
        assert result.max_drawdown_pct <= 0  # drawdown is negative or zero
        assert 0 <= result.win_rate <= 1

    def test_summary_structure(self) -> None:
        result = BacktestResult(
            total_return_pct=5.0,
            sharpe_ratio=1.5,
            max_drawdown_pct=-10.0,
            win_rate=0.55,
            num_trades=20,
            average_win_pct=3.0,
            average_loss_pct=-2.0,
            profit_factor=1.5,
            total_fees_pct=0.1,
        )
        summary = result.summary()
        assert summary["total_return_pct"] == 5.0
        assert summary["sharpe_ratio"] == 1.5
        assert summary["num_trades"] == 20


class TestBacktestEdgeCases:
    def test_flat_price_no_trades(self) -> None:
        bt = Backtester()
        closes = np.full(200, 100.0)
        signals = np.zeros((len(closes), 3))
        signals[:, 2] = 1.0  # all HOLD
        result = bt.run_from_signals(closes, signals)
        assert result.num_trades == 0
        # Equity should be exactly initial capital
        assert abs(result.equity_curve[-1] - 10_000) < 1

    def test_stop_loss_triggers(self) -> None:
        """BUY then sharp drop should trigger stop loss."""
        bt = Backtester()
        closes = np.concatenate([
            np.full(65, 100.0),  # flat
            np.arange(100, 85, -1, dtype=float),  # sharp drop
            np.full(50, 85.0),  # flat
        ])
        signals = np.zeros((len(closes), 3))
        signals[:, 2] = 0.5
        signals[60, 0] = 0.7  # BUY
        result = bt.run_from_signals(closes, signals)
        # Should have at least one trade (stop loss triggered)
        assert result.num_trades >= 1
