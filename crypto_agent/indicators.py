from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, pstdev

from crypto_agent.market_data import Candle


@dataclass(frozen=True)
class IndicatorSnapshot:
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


def calculate_indicators(candles: list[Candle]) -> IndicatorSnapshot:
    if len(candles) < 60:
        raise ValueError("at least 60 candles are required for indicator analysis")

    closes = [candle.close for candle in candles]

    ema_12 = ema_series(closes, 12)
    ema_26 = ema_series(closes, 26)
    macd_line = [fast - slow for fast, slow in zip(ema_12, ema_26)]
    signal_line = ema_series(macd_line, 9)

    middle, upper, lower = bollinger_bands(closes, 20, 2)

    return IndicatorSnapshot(
        rsi=rsi(closes, 14),
        macd=macd_line[-1],
        macd_signal=signal_line[-1],
        macd_histogram=macd_line[-1] - signal_line[-1],
        ema_20=ema_series(closes, 20)[-1],
        ema_50=ema_series(closes, 50)[-1],
        bollinger_upper=upper,
        bollinger_middle=middle,
        bollinger_lower=lower,
        atr=atr(candles, 14),
    )


def ema_series(values: list[float], period: int) -> list[float]:
    if not values:
        raise ValueError("values cannot be empty")
    if period <= 0:
        raise ValueError("period must be positive")

    multiplier = 2 / (period + 1)
    result = [values[0]]
    for value in values[1:]:
        result.append((value - result[-1]) * multiplier + result[-1])
    return result


def rsi(closes: list[float], period: int = 14) -> float:
    if len(closes) <= period:
        raise ValueError("not enough closes to calculate RSI")

    gains: list[float] = []
    losses: list[float] = []
    for previous, current in zip(closes, closes[1:]):
        change = current - previous
        gains.append(max(change, 0))
        losses.append(abs(min(change, 0)))

    avg_gain = mean(gains[:period])
    avg_loss = mean(losses[:period])

    for gain, loss in zip(gains[period:], losses[period:]):
        avg_gain = ((avg_gain * (period - 1)) + gain) / period
        avg_loss = ((avg_loss * (period - 1)) + loss) / period

    if avg_loss == 0:
        return 100.0

    relative_strength = avg_gain / avg_loss
    return 100 - (100 / (1 + relative_strength))


def bollinger_bands(closes: list[float], period: int = 20, deviations: float = 2) -> tuple[float, float, float]:
    if len(closes) < period:
        raise ValueError("not enough closes to calculate Bollinger Bands")

    window = closes[-period:]
    middle = mean(window)
    spread = pstdev(window)
    upper = middle + deviations * spread
    lower = middle - deviations * spread
    return middle, upper, lower


def atr(candles: list[Candle], period: int = 14) -> float:
    if len(candles) <= period:
        raise ValueError("not enough candles to calculate ATR")

    true_ranges: list[float] = []
    for previous, current in zip(candles, candles[1:]):
        true_ranges.append(
            max(
                current.high - current.low,
                abs(current.high - previous.close),
                abs(current.low - previous.close),
            )
        )

    return mean(true_ranges[-period:])
