"""Natural language explanation for trading signals.

Two modes:
  1. **LLM mode**: Sends structured indicator data + prediction to LLM for
     human-readable reasoning. Reuses the LLM API config from NewsConfig.
  2. **Fallback mode**: Rule-based structured text when no LLM configured.

Usage:
    explanation = await generate_explanation(
        candles_by_interval, prediction, risk, news, config
    )
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any
from urllib.request import Request, urlopen

from crypto_agent.config import Config, NewsConfig
from crypto_agent.indicators import calculate_indicators
from crypto_agent.market_data import Candle

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Indicator context — raw values extracted from base-interval candles
# ---------------------------------------------------------------------------


@dataclass
class IndicatorContext:
    """Human-readable indicator context for explanation."""

    current_price: float
    ema_20: float
    ema_50: float
    ema_trend: str  # "bullish" | "bearish" | "neutral"
    rsi_value: float
    rsi_interpretation: str  # "overbought" | "oversold" | "neutral"
    macd_value: float
    macd_signal: float
    macd_histogram: float
    macd_cross: str  # "bullish" | "bearish" | "no_cross"
    bb_upper: float
    bb_lower: float
    bb_position: str  # "above_upper" | "below_lower" | "inside"


def _extract_indicator_context(
    candles_by_interval: dict[str, list[Candle]],
    base_interval: str = "1m",
) -> IndicatorContext | None:
    """Compute raw indicator values from base-interval candles.

    Lightweight second pass (~10ms for 1k candles) to get interpretable
    indicator values that are lost after PCA transformation.
    """
    base_candles = candles_by_interval.get(base_interval)
    if not base_candles or len(base_candles) < 60:
        return None

    try:
        snap = calculate_indicators(base_candles)
    except (ValueError, IndexError) as exc:
        log.warning("Indicator extraction failed: %s", exc)
        return None

    # Trend from EMA cross
    current_price = base_candles[-1].close if base_candles else 0.0
    diff = snap.ema_20 - snap.ema_50
    tolerance = current_price * 0.001  # 0.1% tolerance
    if diff > tolerance:
        ema_trend = "bullish"
    elif diff < -tolerance:
        ema_trend = "bearish"
    else:
        ema_trend = "neutral"

    # RSI interpretation
    if snap.rsi >= 70:
        rsi_int = "overbought"
    elif snap.rsi <= 30:
        rsi_int = "oversold"
    else:
        rsi_int = "neutral"

    # MACD cross
    macd_tol = 1e-6
    if snap.macd_histogram > macd_tol and snap.macd > snap.macd_signal:
        macd_cross = "bullish"
    elif snap.macd_histogram < -macd_tol and snap.macd < snap.macd_signal:
        macd_cross = "bearish"
    else:
        macd_cross = "no_cross"

    # Bollinger position
    current = float(base_candles[-1].close)
    if current >= snap.bollinger_upper:
        bb_pos = "above_upper"
    elif current <= snap.bollinger_lower:
        bb_pos = "below_lower"
    else:
        bb_pos = "inside"

    return IndicatorContext(
        current_price=current,
        ema_20=snap.ema_20,
        ema_50=snap.ema_50,
        ema_trend=ema_trend,
        rsi_value=snap.rsi,
        rsi_interpretation=rsi_int,
        macd_value=snap.macd,
        macd_signal=snap.macd_signal,
        macd_histogram=snap.macd_histogram,
        macd_cross=macd_cross,
        bb_upper=snap.bollinger_upper,
        bb_lower=snap.bollinger_lower,
        bb_position=bb_pos,
    )


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def _build_explanation_prompt(
    ctx: IndicatorContext,
    prediction: dict[str, Any],
    risk: dict[str, Any],
    news: dict[str, Any],
) -> str:
    """Build a structured LLM prompt from current market context."""
    pred_action = prediction.get("action", "HOLD")
    pred_conf = prediction.get("confidence", 0.0)
    probs = prediction.get("probabilities", {})
    regime = prediction.get("regime", risk.get("regime", "unknown"))

    news_sent = news.get("sentiment", "neutral")
    news_score = news.get("score", 0.0)

    return f"""You are a crypto trading analyst. Analyze this signal data and give clear actionable advice.

MARKET CONTEXT:
Current Price: ${ctx.current_price:,.2f}
EMA 20: ${ctx.ema_20:,.2f}
EMA 50: ${ctx.ema_50:,.2f}
EMA Trend: {ctx.ema_trend}
RSI: {ctx.rsi_value:.1f} ({ctx.rsi_interpretation})
MACD: {ctx.macd_value:.4f} | Signal: {ctx.macd_signal:.4f} | Histogram: {ctx.macd_histogram:.4f} ({ctx.macd_cross})
Bollinger Position: {ctx.bb_position}

MODEL PREDICTION:
Action: {pred_action}
Confidence: {pred_conf:.1%}
Probabilities: BUY={probs.get("BUY", 0):.0%} SELL={probs.get("SELL", 0):.0%} HOLD={probs.get("HOLD", 0):.0%}
Regime: {regime}
LSTM contribution: {prediction.get("lstm_contribution", 0):.3f}
XGBoost contribution: {prediction.get("xgb_contribution", 0):.3f}

RISK:
Regime: {risk.get("regime", "unknown")}
VaR (95%): {risk.get("var_95", 0)}
Kelly Fraction: {risk.get("kelly_fraction", 0):.4f}

NEWS SENTIMENT: {news_sent} (score: {news_score:.2f})

Provide a concise 3-5 sentence analysis covering:
1. What technical indicators suggest
2. Whether model prediction aligns with technical setup
3. How news sentiment factors in
4. Overall signal quality

Then give your final actionable recommendation.

Output as JSON with these exact keys:
- "advice": one of "LONG", "SHORT", or "STAY_OUT"
- "summary": your 3-5 sentence analysis
- "conviction": "high", "medium", or "low"
- "reasoning": one-sentence explanation for your advice choice"""


# ---------------------------------------------------------------------------
# LLM caller — reuses the same API config as news_sentiment.LLMAnalyzer
# ---------------------------------------------------------------------------


def _call_llm_for_explain(prompt: str, news_config: NewsConfig) -> dict | None:
    """Send explanation prompt to LLM, return structured {advice, summary, conviction, reasoning}.

    Returns None on failure (caller falls back to structured text).
    """
    if not news_config.llm_api_url or not news_config.llm_api_key:
        return None

    try:
        payload = json.dumps({
            "model": news_config.llm_model or "claude-sonnet-4-6",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 500,
        }).encode()

        req = Request(
            news_config.llm_api_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {news_config.llm_api_key}",
            },
        )

        with urlopen(req, timeout=30) as resp:
            response_data = json.loads(resp.read().decode())

        # Handle both OpenAI and Anthropic-style responses
        content = ""
        if "choices" in response_data:
            content = response_data["choices"][0]["message"]["content"]
        elif "content" in response_data:
            content = response_data["content"][0]["text"]

        # Try to parse JSON response (the prompt asks for JSON)
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return {
                "advice": result.get("advice", "STAY_OUT"),
                "summary": result.get("summary", content),
                "conviction": result.get("conviction", "low"),
                "reasoning": result.get("reasoning", ""),
            }
        return {
            "advice": "STAY_OUT",
            "summary": content.strip(),
            "conviction": "low",
            "reasoning": "",
        }

    except Exception as exc:
        log.warning("LLM explain error: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Structured fallback (no LLM needed)
# ---------------------------------------------------------------------------


def _build_structured_fallback(
    ctx: IndicatorContext,
    prediction: dict[str, Any],
    risk: dict[str, Any],
    news: dict[str, Any],
) -> dict:
    """Build a rule-based explanation when LLM is unavailable.

    Returns dict with keys: advice, summary, conviction, reasoning.
    """
    lines = [f"Technical Analysis for ${ctx.current_price:,.2f}:"]

    # Trend
    if ctx.ema_trend != "neutral":
        lines.append(f"- EMA trend: {ctx.ema_trend} (20={ctx.ema_20:.2f}, 50={ctx.ema_50:.2f})")

    # RSI
    lines.append(f"- RSI at {ctx.rsi_value:.1f} ({ctx.rsi_interpretation})")

    # MACD
    if ctx.macd_cross != "no_cross":
        lines.append(f"- MACD: {ctx.macd_cross} cross (histogram={ctx.macd_histogram:.4f})")

    # Bollinger
    if ctx.bb_position != "inside":
        lines.append(f"- Price near Bollinger {ctx.bb_position} band")

    # Prediction
    pred_action = prediction.get("action", "HOLD")
    pred_conf = prediction.get("confidence", 0.0)
    lines.append(f"- ML model predicts {pred_action} with {pred_conf:.1%} confidence")

    # News
    news_sent = news.get("sentiment", "neutral")
    if news_sent != "neutral":
        lines.append(f"- News sentiment: {news_sent}")
    else:
        lines.append("- No significant news signal")

    # Regime
    regime = risk.get("regime", prediction.get("regime", "unknown"))
    if regime == "high_vol":
        lines.append(f"- High volatility regime — confidence adjusted downward")

    summary = "\n".join(lines)

    # Determine advice
    adv = pred_action
    if adv == "BUY":
        advice = "LONG"
    elif adv == "SELL":
        advice = "SHORT"
    else:
        advice = "STAY_OUT"

    return {
        "advice": advice,
        "summary": summary,
        "conviction": "low" if news_sent == "neutral" else "medium",
        "reasoning": f"ML model suggests {advice.lower()} with {pred_conf:.1%} confidence, "
                     f"regime is {regime}, news sentiment is {news_sent}.",
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def generate_explanation(
    candles_by_interval: dict[str, list[Candle]],
    prediction: dict[str, Any],
    risk: dict[str, Any],
    news: dict[str, Any],
    config: Config,
) -> dict:
    """Generate an AI analysis with advice {advice, summary, conviction, reasoning}.

    Uses LLM if configured (reuses news LLM API settings), otherwise
    returns a structured rule-based fallback.

    Args:
        candles_by_interval: Candle data keyed by interval (already fetched).
        prediction: Prediction dict from agent output (``result["prediction"]``).
        risk: Risk metrics dict from agent output (``result["risk"]``).
        news: News digest dict from agent output (``result["news"]``).
        config: Full Config object (uses ``news`` section for LLM settings).

    Returns:
        Dict with keys: advice ("LONG"/"SHORT"/"STAY_OUT"), summary (str),
        conviction ("high"/"medium"/"low"), reasoning (str).
    """
    # Extract raw indicators from base interval
    ctx = _extract_indicator_context(
        candles_by_interval, config.base_interval
    )

    if ctx is None:
        return {
            "advice": "STAY_OUT",
            "summary": "Insufficient data for explanation (need 60+ candles).",
            "conviction": "low",
            "reasoning": "Not enough historical data to generate analysis.",
        }

    # Try LLM first
    if config.news.mode == "llm" or (config.news.llm_api_url and config.news.llm_api_key):
        prompt = _build_explanation_prompt(ctx, prediction, risk, news)
        llm_result = _call_llm_for_explain(prompt, config.news)
        if llm_result:
            return llm_result

    # Fallback
    return _build_structured_fallback(ctx, prediction, risk, news)
