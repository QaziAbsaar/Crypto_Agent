from __future__ import annotations

import argparse
import json
import sys

from crypto_agent.agent import analyze


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a crypto symbol using market data, news, and indicators.")
    parser.add_argument("--symbol", default="BTCUSDT", help="Binance symbol, for example BTCUSDT or ETHUSDT.")
    parser.add_argument("--interval", default="1h", help="Binance candle interval, for example 15m, 1h, 4h, 1d.")
    parser.add_argument("--limit", type=int, default=240, help="Number of candles to fetch, 50-1000.")
    parser.add_argument("--json", action="store_true", help="Print raw JSON.")
    args = parser.parse_args()

    try:
        result = analyze(args.symbol, args.interval, args.limit)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_human(result)
    return 0


def print_human(result: dict[str, object]) -> None:
    recommendation = result["recommendation"]
    indicators = result["indicators"]
    news = result["news"]

    print(f"{result['symbol']} analysis ({result['interval']})")
    print(f"Generated: {result['generated_at']}")
    print(f"Latest close: {result['price']}")
    print()
    print(f"Signal: {recommendation['action']} | confidence {recommendation['confidence']} | risk {recommendation['risk']}")
    print(f"Score: {recommendation['score']}")
    print(f"Stop loss: {recommendation['stop_loss']} | Take profit: {recommendation['take_profit']}")
    print()
    levels = recommendation["support_resistance"]
    print("Support / Resistance")
    print(f"Support: {_format_level(levels['support'])}")
    print(f"Resistance: {_format_level(levels['resistance'])}")
    print()
    print("Indicators")
    print(f"RSI: {indicators['rsi']:.2f}")
    print(f"MACD histogram: {indicators['macd_histogram']:.8f}")
    print(f"EMA 20 / EMA 50: {indicators['ema_20']:.8f} / {indicators['ema_50']:.8f}")
    print(f"Bollinger lower / middle / upper: {indicators['bollinger_lower']:.8f} / {indicators['bollinger_middle']:.8f} / {indicators['bollinger_upper']:.8f}")
    print(f"ATR: {indicators['atr']:.8f}")
    print()
    print(f"News sentiment: {news['sentiment']} ({news['score']})")
    for item in news["headlines"][:5]:
        print(f"- [{item['source']}] {item['title']}")
    print()
    print("Reasons")
    for reason in recommendation["reasons"]:
        print(f"- {reason}")
    print()
    print(result["disclaimer"])


def _format_level(level: dict[str, float] | None) -> str:
    if not level:
        return "n/a"
    return f"{level['price']} ({level['distance_percent']}% away)"


if __name__ == "__main__":
    raise SystemExit(main())
