"""Natural language Q&A about market state, indicators, and ROI.

Uses a configured LLM (DeepSeek via NewsConfig) to answer user questions
grounded in live market data.  Falls back to structured data display if
no LLM is available.

Usage:
    from crypto_agent.advisor import MarketAdvisor
    advisor = MarketAdvisor(config)
    answer = await advisor.ask("Why is RSI showing overbought?")
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.request import Request, urlopen

import numpy as np

from crypto_agent.accuracy import AccuracyTracker
from crypto_agent.config import Config
from crypto_agent.indicators import calculate_indicators
from crypto_agent.market_data import fetch_all_intervals, fetch_binance_klines, fetch_ticker_price
from crypto_agent.news import fetch_news_digest

log = logging.getLogger(__name__)

QuestionCategory = Literal["market", "indicators", "roi", "general"]


# ---------------------------------------------------------------------------
# Question classifier
# ---------------------------------------------------------------------------

# Simple keyword-based classification
_MARKET_KEYWORDS = {
    "price", "market", "trend", "bull", "bear", "regime", "direction",
    "mood", "sentiment", "outlook", "forecast", "prediction",
}
_INDICATOR_KEYWORDS = {
    "rsi", "macd", "ema", "bollinger", "atr", "obv", "stochastic",
    "ichimoku", "fibonacci", "vwap", "mfi", "williams", "cmf",
    "psar", "keltner", "donchian", "cvd", "indicator", "overbought",
    "oversold", "momentum", "volatility",
}
_ROI_KEYWORDS = {
    "roi", "return", "profit", "loss", "pnl", "win", "accuracy",
    "performance", "sharpe", "drawdown", "equity", "gain",
    "track record", "how am i doing", "how are we doing",
}


def _classify(question: str) -> QuestionCategory:
    q = question.lower()
    # Check indicators first (more specific)
    if any(kw in q for kw in _INDICATOR_KEYWORDS):
        return "indicators"
    if any(kw in q for kw in _ROI_KEYWORDS):
        return "roi"
    if any(kw in q for kw in _MARKET_KEYWORDS):
        return "market"
    return "general"


# ---------------------------------------------------------------------------
# Context builders
# ---------------------------------------------------------------------------


def _get_price_context(symbol: str) -> dict:
    """Latest price + 24h change."""
    try:
        ticker = fetch_ticker_price(symbol)
        price = float(ticker.get("price", 0))
    except Exception:
        return {"price": None, "error": "Could not fetch price"}

    # Get 24h change from klines
    try:
        candles = fetch_binance_klines(symbol, "1h", 24)
        if len(candles) >= 2:
            change = (candles[-1].close - candles[0].close) / candles[0].close * 100
        else:
            change = None
    except Exception:
        change = None

    return {"price": price, "change_24h_pct": round(change, 2) if change else None}


def _get_indicator_context(symbol: str, base_interval: str = "1h") -> dict:
    """Compute all indicator values for Q&A context."""
    try:
        candles = fetch_binance_klines(symbol, base_interval, 100)
        if len(candles) < 60:
            return {"error": "Need 60+ candles for indicators"}
        snap = calculate_indicators(candles)
    except Exception as exc:
        return {"error": str(exc)}

    return {
        "rsi": round(snap.rsi, 1),
        "rsi_signal": "overbought" if snap.rsi >= 70 else "oversold" if snap.rsi <= 30 else "neutral",
        "macd": round(snap.macd, 4),
        "macd_signal": round(snap.macd_signal, 4),
        "macd_histogram": round(snap.macd_histogram, 4),
        "macd_cross": "bullish" if snap.macd_histogram > 0 and snap.macd > snap.macd_signal
                      else "bearish" if snap.macd_histogram < 0 and snap.macd < snap.macd_signal
                      else "no_cross",
        "ema_20": round(snap.ema_20, 2),
        "ema_50": round(snap.ema_50, 2),
        "ema_trend": "bullish" if snap.ema_20 > snap.ema_50 * 1.001
                     else "bearish" if snap.ema_20 < snap.ema_50 * 0.999
                     else "neutral",
        "bollinger_upper": round(snap.bollinger_upper, 2),
        "bollinger_lower": round(snap.bollinger_lower, 2),
        "bb_position": "above_upper" if candles[-1].close >= snap.bollinger_upper
                       else "below_lower" if candles[-1].close <= snap.bollinger_lower
                       else "inside",
        "atr": round(snap.atr, 4),
    }


def _get_roi_context() -> dict:
    """Compute ROI and performance stats from accuracy tracker."""
    try:
        tracker = AccuracyTracker()
        metrics = tracker.metrics()
        records = tracker._records
    except Exception as exc:
        return {"error": str(exc)}

    # Compute ROI from actual_returns of completed predictions
    completed = [r for r in records if r.actual_return is not None and r.predicted_action in ("BUY", "SELL")]

    roi_stats: dict[str, Any] = {
        "total_predictions": metrics.total_predictions,
        "overall_accuracy": round(metrics.overall_accuracy, 4),
        "per_class_accuracy": {k: round(v, 4) for k, v in metrics.per_class_accuracy.items()},
    }

    if completed:
        returns = np.array([r.actual_return for r in completed])
        roi_stats["trades_count"] = len(completed)
        roi_stats["win_rate"] = float(np.mean(returns > 0))
        roi_stats["avg_return"] = float(np.mean(returns))
        roi_stats["total_return"] = float(np.sum(returns))
        roi_stats["best_trade"] = float(np.max(returns))
        roi_stats["worst_trade"] = float(np.min(returns))

        # Sharpe-like (assuming 1h returns)
        if np.std(returns) > 0:
            roi_stats["sharpe_approx"] = round(
                float(np.mean(returns) / np.std(returns) * np.sqrt(24 * 365)), 2
            )
        else:
            roi_stats["sharpe_approx"] = 0.0

        # Profit factor
        wins = returns[returns > 0]
        losses = returns[returns < 0]
        gross_profit = float(np.sum(wins)) if len(wins) > 0 else 0.0
        gross_loss = abs(float(np.sum(losses))) if len(losses) > 0 else 1.0
        roi_stats["profit_factor"] = round(gross_profit / max(gross_loss, 0.0001), 3)

        # Recent performance
        recent = returns[-20:] if len(returns) >= 20 else returns
        roi_stats["recent_win_rate"] = float(np.mean(recent > 0))
        roi_stats["recent_avg_return"] = float(np.mean(recent))

    return roi_stats


def _get_news_context(symbol: str) -> dict:
    """Latest news sentiment."""
    try:
        digest = fetch_news_digest(symbol)
        return {
            "sentiment": digest.label,
            "score": round(digest.score, 4),
            "headlines": [
                {"title": item.title, "source": item.source}
                for item in digest.items[:5]
            ],
        }
    except Exception as exc:
        return {"error": str(exc)}


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def _build_prompt(
    question: str,
    category: QuestionCategory,
    contexts: dict[str, Any],
) -> str:
    """Build a grounded LLM prompt for the question + context."""
    sections = []

    # Price context
    price = contexts.get("price", {})
    if price.get("price"):
        change_str = f" ({price['change_24h_pct']:+.2f}% 24h)" if price.get("change_24h_pct") else ""
        sections.append(f"## Current Market\nPrice: ${price['price']:,.2f}{change_str}")

    # Indicator context
    ind = contexts.get("indicators", {})
    if ind and "error" not in ind:
        sections.append(
            f"## Indicators\n"
            f"RSI: {ind['rsi']} ({ind['rsi_signal']})\n"
            f"MACD: {ind['macd']} | Signal: {ind['macd_signal']} | Histogram: {ind['macd_histogram']} ({ind['macd_cross']})\n"
            f"EMA 20: ${ind['ema_20']} | EMA 50: ${ind['ema_50']} | Trend: {ind['ema_trend']}\n"
            f"Bollinger: upper=${ind['bollinger_upper']} lower=${ind['bollinger_lower']} position={ind['bb_position']}\n"
            f"ATR: {ind['atr']}"
        )

    # ROI context
    roi = contexts.get("roi", {})
    if roi and "error" not in roi and roi.get("trades_count", 0) > 0:
        sections.append(
            f"## Performance / ROI\n"
            f"Total predictions: {roi['total_predictions']}\n"
            f"Trades executed: {roi.get('trades_count', 0)}\n"
            f"Overall accuracy: {roi.get('overall_accuracy', 0):.1%}\n"
            f"Win rate: {roi.get('win_rate', 0):.1%}\n"
            f"Average return per trade: {roi.get('avg_return', 0):+.4f}\n"
            f"Total cumulative return: {roi.get('total_return', 0):+.4f}\n"
            f"Best trade: {roi.get('best_trade', 0):+.4f}\n"
            f"Worst trade: {roi.get('worst_trade', 0):+.4f}\n"
            f"Approx Sharpe (annualized): {roi.get('sharpe_approx', 0)}\n"
            f"Profit factor: {roi.get('profit_factor', 0)}\n"
            f"Recent 20-trade win rate: {roi.get('recent_win_rate', 0):.1%}\n"
            f"Recent 20-trade avg return: {roi.get('recent_avg_return', 0):+.4f}"
        )
    elif roi and "error" not in roi:
        sections.append(
            f"## Performance / ROI\n"
            f"Total predictions: {roi.get('total_predictions', 0)} (no completed trades yet)"
        )

    # News context
    news = contexts.get("news", {})
    if news and "error" not in news:
        headlines = "\n".join(
            f"- [{h['source']}] {h['title']}" for h in news.get("headlines", [])
        ) or "None"
        sections.append(
            f"## News\n"
            f"Overall sentiment: {news.get('sentiment', 'neutral')} (score: {news.get('score', 0)})\n"
            f"Top headlines:\n{headlines}"
        )

    context_block = "\n\n".join(sections)

    return f"""You are a crypto market analyst assistant. Answer the user's question based SOLELY on the data provided below. If the data doesn't contain enough information to answer, say so.

{context_block}

User question: {question}

Provide a concise, data-grounded answer. Include specific numbers from the data. If the question asks about ROI or performance, mention the win rate, returns, and Sharpe. If about indicators, explain what they mean for the current market.

Keep your answer to 3-6 sentences. Use simple language.

CRITICAL: Do NOT give financial advice. End every answer with: "This is for research purposes only, not financial advice."
"""


def _build_structured_answer(
    question: str,
    category: QuestionCategory,
    contexts: dict[str, Any],
) -> dict:
    """Build a structured (non-LLM) answer from context data."""
    lines: list[str] = []

    price = contexts.get("price", {})
    ind = contexts.get("indicators", {})
    roi = contexts.get("roi", {})
    news = contexts.get("news", {})

    # Question-specific context
    if category == "market" and price.get("price"):
        change = price.get("change_24h_pct")
        change_str = f" ({change:+.2f}% 24h)" if change is not None else ""
        lines.append(f"Current price: ${price['price']:,.2f}{change_str}")
        if ind and "error" not in ind:
            lines.append(f"EMA trend: {ind['ema_trend']} | RSI: {ind['rsi']} ({ind['rsi_signal']})")
            lines.append(f"MACD: {ind['macd_cross']} | Bollinger: {ind['bb_position']}")
        if news and "error" not in news:
            lines.append(f"News sentiment: {news.get('sentiment')} ({news.get('score')})")

    elif category == "indicators" and ind and "error" not in ind:
        lines.append(f"RSI: {ind['rsi']} — {ind['rsi_signal']}")
        lines.append(f"MACD histogram: {ind['macd_histogram']} — {ind['macd_cross']}")
        lines.append(f"EMA 20/50: {ind['ema_trend']} (20={ind['ema_20']}, 50={ind['ema_50']})")
        lines.append(f"Bollinger: price is {ind['bb_position']} the bands")
        lines.append(f"ATR (volatility): {ind['atr']}")

    elif category == "roi" and roi and "error" not in roi:
        if roi.get("trades_count", 0) > 0:
            lines.append(f"Total trades: {roi['trades_count']}")
            lines.append(f"Win rate: {roi.get('win_rate', 0):.1%}")
            lines.append(f"Total return: {roi.get('total_return', 0):+.4f}")
            lines.append(f"Avg return/trade: {roi.get('avg_return', 0):+.4f}")
            lines.append(f"Approx Sharpe: {roi.get('sharpe_approx', 0)}")
            lines.append(f"Profit factor: {roi.get('profit_factor', 0)}")
            lines.append(f"Recent 20-trade win rate: {roi.get('recent_win_rate', 0):.1%}")
        else:
            lines.append("No completed trades yet. Accuracy stats show predictions but no actual outcomes recorded.")
        lines.append(f"Overall accuracy: {roi.get('overall_accuracy', 0):.1%}")

    else:
        # General: show everything we have
        if price.get("price"):
            lines.append(f"Price: ${price['price']:,.2f}")
        if ind and "error" not in ind:
            lines.append(f"RSI: {ind['rsi']} | MACD: {ind['macd_cross']} | Trend: {ind['ema_trend']}")
        if news and "error" not in news:
            lines.append(f"News: {news.get('sentiment')} ({news.get('score')})")
        lines.append("Run 'ask' with a more specific question for details on indicators, ROI, or market.")

    return {
        "answer": "\n".join(lines),
        "format": "text",
    }


# ---------------------------------------------------------------------------
# LLM caller (shared with explain.py pattern)
# ---------------------------------------------------------------------------


def _call_llm(prompt: str, config: Config) -> str | None:
    """Send prompt to configured LLM, return answer text.

    Returns None on failure.
    """
    nc = config.news
    if not nc.llm_api_url or not nc.llm_api_key:
        return None

    try:
        payload = json.dumps({
            "model": nc.llm_model or "deepseek-chat",
            "messages": [
                {"role": "system", "content": "You are a crypto data analyst. Answer based only on the provided data. Never give financial advice."},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 600,
            "temperature": 0.3,
        }).encode()

        req = Request(
            nc.llm_api_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {nc.llm_api_key}",
            },
        )

        with urlopen(req, timeout=30) as resp:
            response_data = json.loads(resp.read().decode())

        if "choices" in response_data:
            return response_data["choices"][0]["message"]["content"].strip()
        elif "content" in response_data:
            return response_data["content"][0]["text"].strip()

        return str(response_data)

    except Exception as exc:
        log.warning("LLM call error: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class MarketAdvisor:
    """Natural language Q&A about market state, indicators, and ROI.

    Gathers live context, classifies the question, and returns a
    grounded answer using the configured LLM or structured fallback.

    Usage:
        advisor = MarketAdvisor(config)
        result = await advisor.ask("What's my ROI this week?")
        print(result["answer"])
    """

    def __init__(self, config: Config):
        self.config = config

    async def ask(self, question: str, symbol: str | None = None) -> dict[str, Any]:
        """Answer a natural language question about the market.

        Args:
            question: Free-text question.
            symbol: Trading pair (default from config).

        Returns:
            Dict with keys:
              - question: Original question.
              - answer: Text answer.
              - category: Question category.
              - format: "llm" or "text".
              - context_summary: Brief summary of what data was used.
        """
        sym = (symbol or self.config.symbol).upper()
        category = _classify(question)

        # Gather context based on category
        contexts: dict[str, Any] = {}

        # Price always
        contexts["price"] = _get_price_context(sym)

        # Indicators for market/indicator/general questions
        if category in ("market", "indicators", "general"):
            contexts["indicators"] = _get_indicator_context(sym, self.config.base_interval)

        # ROI for roi/general questions
        if category in ("roi", "general"):
            contexts["roi"] = _get_roi_context()

        # News for market/general
        if category in ("market", "general"):
            contexts["news"] = _get_news_context(sym)

        # Try LLM
        answer: str | None = None
        answer_format = "text"

        prompt = _build_prompt(question, category, contexts)
        llm_answer = _call_llm(prompt, self.config)
        if llm_answer:
            answer = llm_answer
            answer_format = "llm"

        # Fallback to structured
        if answer is None:
            result = _build_structured_answer(question, category, contexts)
            answer = result["answer"]
            answer_format = "text"

        # Build context summary
        used_parts = []
        if contexts.get("price"):
            used_parts.append("price data")
        if contexts.get("indicators"):
            used_parts.append("indicators")
        if contexts.get("roi"):
            used_parts.append("performance history")
        if contexts.get("news"):
            used_parts.append("news sentiment")

        return {
            "question": question,
            "answer": answer,
            "category": category,
            "format": answer_format,
            "context_summary": ", ".join(used_parts) or "no data available",
            "symbol": sym,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
