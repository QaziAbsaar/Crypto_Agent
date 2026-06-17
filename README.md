# Crypto News Agent

A small Python agent that combines live crypto market candles, crypto news RSS feeds, technical indicators, and support/resistance analysis to produce a cautious `BUY`, `SELL`, or `HOLD` signal.

This is research software, not financial advice. Crypto markets are volatile, and no model can guarantee profit.

## Features

- Fetches live OHLCV candle data from Binance public market data.
- Reads real news headlines from crypto RSS feeds such as Cointelegraph, CoinDesk, and Decrypt.
- Calculates common indicators:
  - RSI
  - MACD
  - EMA 20 / EMA 50
  - Bollinger Bands
  - ATR
- Detects nearby support and resistance levels from recent swing highs/lows.
- Scores price action, indicator alignment, trend, volatility, and news sentiment.
- Produces a readable recommendation with confidence, reasoning, and risk levels.

## Quick Start

```powershell
python -m crypto_agent.cli --symbol BTCUSDT --interval 1h --limit 240
```

Try another coin:

```powershell
python -m crypto_agent.cli --symbol ETHUSDT --interval 4h --limit 240
```

Output as JSON:

```powershell
python -m crypto_agent.cli --symbol SOLUSDT --json
```

## Notes

- Binance symbols use exchange format, for example `BTCUSDT`, `ETHUSDT`, `SOLUSDT`.
- News matching uses the base asset name from the symbol, so `BTCUSDT` searches for Bitcoin/BTC-related headlines.
- If a news feed or market API is temporarily unavailable, the agent returns a clear error instead of silently inventing data.
- The recommendation engine is intentionally conservative. It prefers `HOLD` when the signal is mixed.

## Project Layout

```text
crypto_agent/
  agent.py          # Orchestrates market data, news, indicators, and recommendation
  cli.py            # Command line interface
  indicators.py     # RSI, MACD, EMAs, Bollinger Bands, ATR
  market_data.py    # Binance candle fetcher
  news.py           # RSS feed fetcher and simple sentiment scoring
  signals.py        # Support/resistance and decision engine
tests/
  test_indicators.py
  test_signals.py
```
