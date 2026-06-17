from __future__ import annotations

from dataclasses import asdict

from crypto_agent.indicators import calculate_indicators
from crypto_agent.market_data import fetch_binance_klines
from crypto_agent.news import fetch_news_digest, utc_now_label
from crypto_agent.signals import build_recommendation


def analyze(symbol: str, interval: str = "1h", limit: int = 240) -> dict[str, object]:
    candles = fetch_binance_klines(symbol, interval, limit)
    indicators = calculate_indicators(candles)
    news = fetch_news_digest(symbol)
    recommendation = build_recommendation(candles, indicators, news)
    latest = candles[-1]

    return {
        "generated_at": utc_now_label(),
        "symbol": symbol.upper(),
        "interval": interval,
        "price": latest.close,
        "candle_time": latest.close_time.isoformat(),
        "indicators": asdict(indicators),
        "news": {
            "sentiment": news.label,
            "score": round(news.score, 2),
            "headlines": [asdict(item) for item in news.items],
        },
        "recommendation": asdict(recommendation),
        "disclaimer": "Research signal only. This is not financial advice and does not guarantee profit.",
    }
