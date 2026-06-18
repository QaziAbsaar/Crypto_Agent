"""Risk management: regime detection, position sizing, VaR, stop-loss.

Components:
  - ``RegimeDetector``: market regime from ADX + ATR/price + return distribution
  - ``KellyPositionSizer``: f* = (p*b - q)/b with fractional Kelly
  - ``ValueAtRisk``: historical VaR and CVaR
  - ``DynamicStopLoss``: volatility-adjusted trailing stops
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from crypto_agent.config import RiskConfig

log = logging.getLogger(__name__)


@dataclass
class PositionSizing:
    """Position sizing recommendation."""

    fraction: float  # fraction of capital to allocate
    side: Literal["long", "short", "none"]
    reason: str


@dataclass
class RiskMetrics:
    """Current risk metrics."""

    regime: str
    var_95: float
    var_99: float
    cvar_95: float
    kelly_fraction: float
    position_size_pct: float
    leverage: int = 1
    liquidation_price: float | None = None


# ---------------------------------------------------------------------------
# Regime detection
# ---------------------------------------------------------------------------


class RegimeDetector:
    """Detect market regime from price data.

    Uses:
    - ADX (Average Directional Index) or proxy via ATR trend alignment
    - Volatility (ATR / price ratio)
    - Return distribution (skew, kurtosis)
    """

    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()

    def detect(
        self,
        closes: np.ndarray,
        highs: np.ndarray | None = None,
        lows: np.ndarray | None = None,
    ) -> str:
        """Classify market regime.

        Returns one of: ``bull_trend``, ``bear_trend``, ``ranging``,
        ``high_volatility``, ``low_volatility``.
        """
        if len(closes) < 30:
            return "ranging"

        returns = np.diff(closes) / closes[:-1]

        # Volatility check
        annualized_vol = np.std(returns) * np.sqrt(365 * 24)
        price = closes[-1]
        avg_price = np.mean(closes)

        if highs is not None and lows is not None:
            atr_ratio = np.mean(highs[-20:] - lows[-20:]) / price
        else:
            atr_ratio = np.std(returns[-20:])

        # Trend strength via linear regression slope
        x = np.arange(len(closes[-50:]))
        y = closes[-50:]
        if len(y) > 5:
            slope = np.polyfit(x, y, 1)[0]
            normalized_slope = slope / (avg_price / len(x))
        else:
            normalized_slope = 0.0

        # High volatility
        if atr_ratio > 0.04 or annualized_vol > 1.5:
            return "high_volatility"

        # Low volatility
        if atr_ratio < 0.005 and annualized_vol < 0.3:
            return "low_volatility"

        # Trend detection
        if normalized_slope > 0.005:
            return "bull_trend"
        elif normalized_slope < -0.005:
            return "bear_trend"

        return "ranging"


# ---------------------------------------------------------------------------
# Kelly position sizing
# ---------------------------------------------------------------------------


class KellyPositionSizer:
    """Position sizing via Kelly criterion.

    f* = (p * b - q) / b

    Where:
      p = win probability (from ML model confidence)
      b = win/loss ratio (from backtest history, default 1.5)
      q = 1 - p
    """

    def __init__(
        self,
        config: RiskConfig | None = None,
        win_loss_ratio: float = 1.5,
    ):
        self.config = config or RiskConfig()
        self.win_loss_ratio = win_loss_ratio
        self._trade_history: list[bool] = []

    def size(
        self,
        confidence: float,
        regime: str | None = None,
    ) -> PositionSizing:
        """Compute position size from prediction confidence.

        Args:
            confidence: ML model confidence (0.0 - 1.0).
            regime: Market regime for additional adjustment.

        Returns:
            PositionSizing with fraction of capital.
        """
        if confidence < 0.35:
            return PositionSizing(fraction=0.0, side="none", reason="confidence too low")

        # Kelly formula
        p = min(confidence, 0.95)  # cap at 0.95 to avoid infinite leverage
        q = 1 - p
        b = max(self.win_loss_ratio, 1.01)
        kelly_f = (p * b - q) / b

        # Apply fractional Kelly (conservative)
        kelly_f *= self.config.kelly_fraction

        # Regime adjustment
        if regime == "high_volatility":
            kelly_f *= 0.5
        elif regime == "bear_trend" or regime == "low_volatility":
            kelly_f *= 0.8

        # Cap max position size
        kelly_f = min(kelly_f, self.config.max_position_size_pct)

        # Floor at 0
        kelly_f = max(kelly_f, 0.0)

        side: Literal["long", "short", "none"]
        if kelly_f > 0.01:
            side = "long"
            reason = f"Kelly fraction {kelly_f:.2%} (confidence {confidence:.2%})"
        else:
            side = "none"
            reason = "position size below minimum threshold"

        return PositionSizing(fraction=round(kelly_f, 4), side=side, reason=reason)

    def record_trade(self, won: bool) -> None:
        """Record trade outcome for win/loss ratio update."""
        self._trade_history.append(won)
        if len(self._trade_history) >= 20:
            wins = sum(self._trade_history[-50:])
            losses = len(self._trade_history[-50:]) - wins
            if losses > 0:
                self.win_loss_ratio = max(wins / losses, 1.01)


# ---------------------------------------------------------------------------
# Value at Risk
# ---------------------------------------------------------------------------


class ValueAtRisk:
    """Historical Value at Risk and Conditional VaR."""

    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()

    def compute(self, returns: np.ndarray) -> dict[str, float]:
        """Compute VaR and CVaR at configured confidence levels.

        Args:
            returns: Array of periodic returns (e.g., daily or hourly).

        Returns:
            Dict with ``var_95``, ``var_99``, ``cvar_95``.
        """
        if len(returns) < 20:
            return {"var_95": 0.0, "var_99": 0.0, "cvar_95": 0.0}

        sorted_returns = np.sort(returns)

        var_95 = float(np.percentile(sorted_returns, (1 - self.config.var_confidence) * 100))
        var_99 = float(np.percentile(sorted_returns, 1))

        # CVaR: average of returns worse than VaR
        cvar_mask = sorted_returns <= var_95
        cvar_95 = float(np.mean(sorted_returns[cvar_mask])) if np.any(cvar_mask) else var_95

        return {
            "var_95": round(var_95, 6),
            "var_99": round(var_99, 6),
            "cvar_95": round(cvar_95, 6),
        }


# ---------------------------------------------------------------------------
# Dynamic stop-loss
# ---------------------------------------------------------------------------


class DynamicStopLoss:
    """Volatility-adjusted trailing stop-loss."""

    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()

    def calculate(
        self,
        entry_price: float,
        current_price: float,
        atr: float,
        regime: str = "ranging",
        position_side: str = "long",
    ) -> dict[str, float]:
        """Calculate stop-loss and take-profit levels.

        Args:
            entry_price: Trade entry price.
            current_price: Current market price.
            atr: Current ATR value.
            regime: Market regime for adjustment.
            position_side: "long" or "short".

        Returns:
            Dict with ``stop_loss``, ``take_profit``, ``trailing_activation``.
        """
        # Adjust stop distance by regime
        if regime == "high_volatility":
            atr_multiple = self.config.stop_loss_atr_multiple * 1.5
        elif regime == "low_volatility":
            atr_multiple = self.config.stop_loss_atr_multiple * 0.8
        else:
            atr_multiple = self.config.stop_loss_atr_multiple

        if position_side == "long":
            stop_loss = entry_price - (atr_multiple * atr)
            take_profit = entry_price + (2 * atr_multiple * atr)
            trailing_activation = entry_price * (1 + self.config.trailing_stop_activation_pct)
        else:
            stop_loss = entry_price + (atr_multiple * atr)
            take_profit = entry_price - (2 * atr_multiple * atr)
            trailing_activation = entry_price * (1 - self.config.trailing_stop_activation_pct)

        return {
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "trailing_activation": round(trailing_activation, 2),
        }


# ---------------------------------------------------------------------------
# Convenience aggregator
# ---------------------------------------------------------------------------


def compute_risk_metrics(
    closes: np.ndarray,
    highs: np.ndarray | None = None,
    lows: np.ndarray | None = None,
    confidence: float = 0.0,
    config: RiskConfig | None = None,
    leverage: int = 1,
    trading_mode: str = "spot",
    current_price: float | None = None,
) -> RiskMetrics:
    """Compute all risk metrics from price data."""
    cfg = config or RiskConfig()
    regime = RegimeDetector(cfg).detect(closes, highs, lows)
    returns = np.diff(closes) / closes[:-1]
    var = ValueAtRisk(cfg).compute(returns)
    sizing = KellyPositionSizer(cfg).size(confidence, regime)

    # Leverage-adjusted position sizing for futures
    pos_pct = sizing.fraction * 100
    liquidation_price: float | None = None
    if trading_mode == "futures" and leverage > 1:
        pos_pct = min(pos_pct * leverage, 100.0)
        # Simplified liquidation: entry ± (entry / leverage)
        # Isolated margin, no position side info here
        if current_price is not None and current_price > 0:
            liq_range = current_price / leverage
            liquidation_price = current_price - liq_range  # long liquidation

    return RiskMetrics(
        regime=regime,
        var_95=var["var_95"],
        var_99=var["var_99"],
        cvar_95=var["cvar_95"],
        kelly_fraction=sizing.fraction,
        position_size_pct=pos_pct,
        leverage=leverage,
        liquidation_price=liquidation_price,
    )
