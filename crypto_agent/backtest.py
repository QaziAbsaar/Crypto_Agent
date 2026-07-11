"""Backtesting engine: walk-forward simulation, trade journal, metrics.

Usage:
    from crypto_agent.backtest import Backtester, run_backtest_cli
    bt = Backtester()
    result = bt.run(features, closes, predictions)

    # Or use pre-computed signal arrays:
    result = bt.run_from_signals(closes, signals)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import pandas as pd

from crypto_agent.config import BacktestConfig
from crypto_agent.risk import KellyPositionSizer, ValueAtRisk

log = logging.getLogger(__name__)


@dataclass
class Trade:
    """A single completed trade."""

    entry_time: str
    exit_time: str
    side: Literal["long", "short"]
    entry_price: float
    exit_price: float
    size: float  # fraction of capital allocated
    pnl_pct: float  # percentage return
    pnl_abs: float  # absolute return (in capital units)
    duration_bars: int
    reason: str = ""


@dataclass
class BacktestResult:
    """Aggregate backtest metrics."""

    total_return_pct: float
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    num_trades: int
    average_win_pct: float
    average_loss_pct: float
    profit_factor: float
    total_fees_pct: float
    trade_history: list[Trade] = field(default_factory=list)
    equity_curve: list[float] = field(default_factory=list)
    accuracy_by_regime: dict[str, float] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "total_return_pct": round(self.total_return_pct, 2),
            "sharpe_ratio": round(self.sharpe_ratio, 3),
            "max_drawdown_pct": round(self.max_drawdown_pct, 2),
            "win_rate": round(self.win_rate, 3),
            "num_trades": self.num_trades,
            "average_win_pct": round(self.average_win_pct, 2),
            "average_loss_pct": round(self.average_loss_pct, 2),
            "profit_factor": round(self.profit_factor, 3),
            "total_fees_pct": round(self.total_fees_pct, 3),
        }


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------


class SlippageModel:
    """Walk-the-book market impact + bid-ask spread model.

    Approximates realistic fill prices without requiring order book data.
    Two components:
      1. **Spread cost**: Half the bid-ask spread (always paid).
      2. **Market impact**: Square-root impact model — larger orders move
         price more.

    ``estimate_fill_price`` returns the expected fill price for a
    buy or sell order of a given size, expressed as a fraction of
    total capital.
    """

    def __init__(self, config: BacktestConfig):
        self.config = config

    def estimate_fill_price(
        self,
        price: float,
        side: Literal["buy", "sell"],
        order_size_frac: float,
        volume_proxy: float = 1.0,
    ) -> float:
        """Estimate the actual fill price after spread + market impact.

        Args:
            price: Mid-market price at order time.
            side: ``"buy"`` or ``"sell"``.
            order_size_frac: Order size as fraction of total capital (0-1).
            volume_proxy: Typical bar volume (e.g. candle volume) for
                          impact scaling.

        Returns:
            Expected fill price (higher for buys, lower for sells).
        """
        if not self.config.enable_slippage_model:
            return price

        # 1. Bid-ask spread cost (half-spread crossing)
        spread_cost = price * self.config.proxy_spread_pct * 0.5

        # 2. Market impact — square-root model
        #    impact ∝ sqrt(participation_rate)  (Kyle-style lambda)
        participation = max(order_size_frac / max(volume_proxy, 0.0001), 0.0)
        impact_pct = min(np.sqrt(participation) * 0.005, 0.02)  # cap at 2%
        impact_cost = price * impact_pct

        total_cost = spread_cost + impact_cost

        if side == "buy":
            return price + total_cost
        else:
            return price - total_cost


class Backtester:
    """Simulate trading over historical data.

    Supports both ML model predictions and pre-computed signal arrays.
    """

    def __init__(
        self,
        config: BacktestConfig | None = None,
    ):
        self.config = config or BacktestConfig()
        self.sizer = KellyPositionSizer()
        self.var = ValueAtRisk()
        self.slippage = SlippageModel(self.config)

    def run_from_signals(
        self,
        closes: np.ndarray,
        signals: np.ndarray,
        times: list[str] | None = None,
        volumes: np.ndarray | None = None,
    ) -> BacktestResult:
        """Run backtest from pre-computed signal arrays.

        Args:
            closes: Close price series.
            signals: Signal array of shape (len(closes), 3) with
                     column order [BUY_prob, SELL_prob, HOLD_prob].
            times: Optional list of time labels for each bar.

        Returns:
            BacktestResult with full metrics and trade history.
        """
        n = len(closes)
        if times is None:
            times = [str(i) for i in range(n)]

        equity = [self.config.initial_capital]
        trades: list[Trade] = []
        in_position = False
        position_side: Literal["long", "short"] | None = None
        entry_price = 0.0
        entry_time = ""
        entry_bar = 0
        position_size = 0.0

        # Metrics tracking
        regime_trades: dict[str, list[bool]] = {}

        for i in range(60, n):  # start after warmup
            signal = signals[i]
            confidence = float(np.max(signal))
            pred_class = int(np.argmax(signal))
            current_price = float(closes[i])

            # Generate regime context (simplified)
            regime = self._detect_regime(closes, i)

            # Determine action
            if pred_class == 0 and confidence > 0.45:  # BUY
                action = "BUY"
            elif pred_class == 1 and confidence > 0.45:  # SELL
                action = "SELL"
            else:
                action = "HOLD"

            if not in_position:
                if action == "BUY":
                    sizing = self.sizer.size(confidence, regime)
                    if sizing.fraction > 0.01:
                        in_position = True
                        position_side = "long"
                        vol_proxy = float(volumes[i]) if volumes is not None and i < len(volumes) else 1.0
                        entry_price = self.slippage.estimate_fill_price(
                            current_price, "buy", sizing.fraction, vol_proxy,
                        )
                        entry_time = times[i]
                        entry_bar = i
                        position_size = sizing.fraction
                elif action == "SELL":
                    sizing = self.sizer.size(confidence, regime)
                    if sizing.fraction > 0.01:
                        in_position = True
                        position_side = "short"
                        vol_proxy = float(volumes[i]) if volumes is not None and i < len(volumes) else 1.0
                        entry_price = self.slippage.estimate_fill_price(
                            current_price, "sell", sizing.fraction, vol_proxy,
                        )
                        entry_time = times[i]
                        entry_bar = i
                        position_size = sizing.fraction

            elif in_position and position_side:
                should_exit = False
                exit_reason = ""

                # Exit on opposite signal
                if (position_side == "long" and action == "SELL") or \
                   (position_side == "short" and action == "BUY"):
                    should_exit = True
                    exit_reason = "signal_reversal"

                # Exit on stop-loss (use ATR proxy from returns)
                returns_since_entry = (current_price - entry_price) / entry_price
                if position_side == "long":
                    if returns_since_entry < -0.03:  # -3% stop
                        should_exit = True
                        exit_reason = "stop_loss"
                elif position_side == "short":
                    if returns_since_entry > 0.03:  # +3% stop
                        should_exit = True
                        exit_reason = "stop_loss"

                if i - entry_bar > 100:  # max hold bars
                    should_exit = True
                    exit_reason = "max_hold"

                if should_exit:
                    vol_proxy = float(volumes[i]) if volumes is not None and i < len(volumes) else 1.0
                    exit_fill = self.slippage.estimate_fill_price(
                        current_price,
                        "sell" if position_side == "long" else "buy",
                        position_size,
                        vol_proxy,
                    )
                    if position_side == "long":
                        pnl_pct = (exit_fill - entry_price) / entry_price
                    else:
                        pnl_pct = (entry_price - exit_fill) / entry_price

                    # Apply fees
                    fee = self.config.commission_pct
                    pnl_pct -= fee * 2  # entry + exit
                    pnl_abs = equity[-1] * position_size * pnl_pct

                    trade = Trade(
                        entry_time=entry_time,
                        exit_time=times[i],
                        side=position_side,
                        entry_price=entry_price,
                        exit_price=current_price,
                        size=position_size,
                        pnl_pct=round(pnl_pct * 100, 4),
                        pnl_abs=round(pnl_abs, 4),
                        duration_bars=i - entry_bar,
                        reason=exit_reason,
                    )
                    trades.append(trade)

                    # Track for win rate
                    won = pnl_pct > 0
                    self.sizer.record_trade(won)
                    reg_key = regime
                    if reg_key not in regime_trades:
                        regime_trades[reg_key] = []
                    regime_trades[reg_key].append(won)

                    # Update equity
                    new_equity = equity[-1] + pnl_abs
                    equity.append(new_equity)

                    in_position = False
                    position_side = None

            if in_position:
                # Mark-to-market equity
                mtm = 0.0
                if position_side == "long":
                    mtm = equity[-1] * (1 + (current_price - entry_price) / entry_price * position_size)
                elif position_side == "short":
                    mtm = equity[-1] * (1 + (entry_price - current_price) / entry_price * position_size)
                # Just track the base equity + unrealized
                if len(equity) <= i - 60 + 1:
                    equity.append(mtm)
            else:
                if len(equity) <= i - 60 + 1:
                    equity.append(equity[-1])

        # Close any open position at the end
        if in_position and position_side:
            final_price = float(closes[-1])
            vol_proxy = float(volumes[-1]) if volumes is not None and len(volumes) > 0 else 1.0
            exit_fill = self.slippage.estimate_fill_price(
                final_price,
                "sell" if position_side == "long" else "buy",
                position_size,
                vol_proxy,
            )
            if position_side == "long":
                pnl_pct = (exit_fill - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - exit_fill) / entry_price
            fee = self.config.commission_pct
            pnl_pct -= fee * 2
            pnl_abs = equity[-1] * position_size * pnl_pct
            trades.append(Trade(
                entry_time=entry_time,
                exit_time=times[-1],
                side=position_side,
                entry_price=entry_price,
                exit_price=final_price,
                size=position_size,
                pnl_pct=round(pnl_pct * 100, 4),
                pnl_abs=round(pnl_abs, 4),
                duration_bars=n - entry_bar,
                reason="end_of_data",
            ))
            equity[-1] += pnl_abs

        return self._compute_results(equity, trades, regime_trades)

    def _detect_regime(self, closes: np.ndarray, i: int) -> str:
        """Detect regime up to index i."""
        window = closes[max(0, i - 50):i + 1]
        if len(window) < 10:
            return "ranging"
        returns = np.diff(window) / window[:-1]
        vol = np.std(returns)
        if vol > 0.03:
            return "high_vol"
        slope = np.polyfit(np.arange(len(window)), window, 1)[0]
        if slope > 0:
            return "bull_trend"
        if slope < 0:
            return "bear_trend"
        return "ranging"

    def _compute_results(
        self,
        equity: list[float],
        trades: list[Trade],
        regime_trades: dict[str, list[bool]],
    ) -> BacktestResult:
        """Compute aggregate metrics from trade history."""
        equity_arr = np.array(equity)
        initial = self.config.initial_capital
        total_return = (equity_arr[-1] - initial) / initial * 100

        # Sharpe ratio
        returns = np.diff(equity_arr) / equity_arr[:-1]
        sharpe = 0.0
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252 * 24)

        # Max drawdown
        peak = np.maximum.accumulate(equity_arr)
        drawdown = (equity_arr - peak) / peak
        max_dd = float(np.min(drawdown) * 100)

        # Trade statistics
        num_trades = len(trades)
        if num_trades > 0:
            pnls = np.array([t.pnl_pct for t in trades])
            wins = pnls[pnls > 0]
            losses = pnls[pnls <= 0]
            win_rate = len(wins) / num_trades
            avg_win = float(np.mean(wins)) if len(wins) > 0 else 0.0
            avg_loss = float(np.mean(losses)) if len(losses) > 0 else 0.0
            gross_profit = float(np.sum(wins)) if len(wins) > 0 else 0.0
            gross_loss = abs(float(np.sum(losses))) if len(losses) > 0 else 1.0
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0.0
        else:
            win_rate = 0.0
            avg_win = 0.0
            avg_loss = 0.0
            profit_factor = 0.0

        # Accuracy by regime
        acc_by_regime: dict[str, float] = {}
        for regime, outcomes in regime_trades.items():
            if outcomes:
                acc_by_regime[regime] = sum(outcomes) / len(outcomes)

        total_fees = sum(
            self.config.commission_pct * 2 * t.size * 100 for t in trades
        )

        return BacktestResult(
            total_return_pct=round(total_return, 4),
            sharpe_ratio=round(sharpe, 4),
            max_drawdown_pct=round(max_dd, 4),
            win_rate=round(win_rate, 4),
            num_trades=num_trades,
            average_win_pct=round(avg_win, 4),
            average_loss_pct=round(avg_loss, 4),
            profit_factor=round(profit_factor, 4),
            total_fees_pct=round(total_fees, 4),
            trade_history=trades,
            equity_curve=equity,
            accuracy_by_regime=acc_by_regime,
        )
