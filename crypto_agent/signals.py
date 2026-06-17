from __future__ import annotations

from dataclasses import dataclass

from crypto_agent.indicators import IndicatorSnapshot
from crypto_agent.market_data import Candle
from crypto_agent.news import NewsDigest


@dataclass(frozen=True)
class Level:
    price: float
    distance_percent: float


@dataclass(frozen=True)
class SupportResistance:
    support: Level | None
    resistance: Level | None


@dataclass(frozen=True)
class Recommendation:
    action: str
    confidence: float
    score: float
    risk: str
    reasons: list[str]
    support_resistance: SupportResistance
    stop_loss: float | None
    take_profit: float | None


def find_support_resistance(candles: list[Candle], lookback: int = 120) -> SupportResistance:
    recent = candles[-lookback:]
    current = candles[-1].close
    swing_lows: list[float] = []
    swing_highs: list[float] = []

    for index in range(2, len(recent) - 2):
        window = recent[index - 2 : index + 3]
        candle = recent[index]
        if candle.low == min(item.low for item in window):
            swing_lows.append(candle.low)
        if candle.high == max(item.high for item in window):
            swing_highs.append(candle.high)

    supports = [price for price in swing_lows if price < current]
    resistances = [price for price in swing_highs if price > current]

    support = max(supports) if supports else min(candle.low for candle in recent)
    resistance = min(resistances) if resistances else max(candle.high for candle in recent)

    return SupportResistance(
        support=Level(support, _distance_percent(current, support)) if support else None,
        resistance=Level(resistance, _distance_percent(current, resistance)) if resistance else None,
    )


def build_recommendation(
    candles: list[Candle],
    indicators: IndicatorSnapshot,
    news: NewsDigest,
) -> Recommendation:
    current = candles[-1].close
    levels = find_support_resistance(candles)
    score = 0.0
    reasons: list[str] = []

    if indicators.ema_20 > indicators.ema_50:
        score += 1.0
        reasons.append("EMA 20 is above EMA 50, showing bullish trend pressure.")
    else:
        score -= 1.0
        reasons.append("EMA 20 is below EMA 50, showing bearish trend pressure.")

    if indicators.macd_histogram > 0:
        score += 0.75
        reasons.append("MACD histogram is positive, momentum favors buyers.")
    else:
        score -= 0.75
        reasons.append("MACD histogram is negative, momentum favors sellers.")

    if indicators.rsi < 30:
        score += 1.0
        reasons.append("RSI is oversold, which can support a rebound setup.")
    elif indicators.rsi > 70:
        score -= 1.0
        reasons.append("RSI is overbought, increasing pullback risk.")
    elif 45 <= indicators.rsi <= 60:
        score += 0.25
        reasons.append("RSI is balanced and not stretched.")

    if current <= indicators.bollinger_lower:
        score += 0.75
        reasons.append("Price is near or below the lower Bollinger Band.")
    elif current >= indicators.bollinger_upper:
        score -= 0.75
        reasons.append("Price is near or above the upper Bollinger Band.")

    if levels.support and levels.support.distance_percent <= 1.5:
        score += 0.5
        reasons.append("Price is close to support, improving reward-to-risk for longs.")
    if levels.resistance and levels.resistance.distance_percent <= 1.5:
        score -= 0.5
        reasons.append("Price is close to resistance, limiting upside.")

    if news.label == "positive":
        score += 0.5
        reasons.append("Recent matched news sentiment is positive.")
    elif news.label == "negative":
        score -= 0.5
        reasons.append("Recent matched news sentiment is negative.")
    else:
        reasons.append("Recent matched news sentiment is neutral or limited.")

    action = _action_from_score(score)
    confidence = min(0.95, max(0.35, abs(score) / 4.5))
    risk = _risk_label(indicators.atr, current)
    stop_loss, take_profit = _risk_targets(action, current, indicators.atr, levels)

    return Recommendation(
        action=action,
        confidence=round(confidence, 2),
        score=round(score, 2),
        risk=risk,
        reasons=reasons,
        support_resistance=levels,
        stop_loss=stop_loss,
        take_profit=take_profit,
    )


def _action_from_score(score: float) -> str:
    if score >= 1.75:
        return "BUY"
    if score <= -1.75:
        return "SELL"
    return "HOLD"


def _risk_label(atr_value: float, price: float) -> str:
    atr_percent = atr_value / price * 100
    if atr_percent >= 4:
        return "high"
    if atr_percent >= 2:
        return "medium"
    return "low"


def _risk_targets(
    action: str,
    current: float,
    atr_value: float,
    levels: SupportResistance,
) -> tuple[float | None, float | None]:
    if action == "BUY":
        stop = min(current - (1.5 * atr_value), levels.support.price if levels.support else current)
        target = max(current + (2 * atr_value), levels.resistance.price if levels.resistance else current)
        return round(stop, 8), round(target, 8)
    if action == "SELL":
        stop = max(current + (1.5 * atr_value), levels.resistance.price if levels.resistance else current)
        target = min(current - (2 * atr_value), levels.support.price if levels.support else current)
        return round(stop, 8), round(target, 8)
    return None, None


def _distance_percent(current: float, level: float) -> float:
    return round(abs(current - level) / current * 100, 2)
