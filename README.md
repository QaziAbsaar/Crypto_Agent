# Crypto Agent

Multi-timeframe ML-powered crypto prediction agent. Combines real-time market data, 18 technical indicators, machine learning ensemble (LSTM + XGBoost), NLP news sentiment, and risk management into a unified prediction signal.

> **Research software.** Crypto markets are volatile and no model guarantees profit.

---

## Features

### Data
- **Multi-timeframe**: 1m, 3m, 5m, 10m, 15m, 30m, 1h, 4h, 1d — signals aggregated across all
- **Real-time streaming**: WebSocket connection with auto-reconnect
- **18 indicators**: RSI, MACD, EMA, Bollinger Bands, ATR, OBV, StochRSI, Ichimoku, Fibonacci, VWAP, MFI, Williams %R, CMF, Parabolic SAR, Keltner Channels, Donchian Channels, CVD

### ML Prediction
- **LSTM**: Sequence model capturing temporal patterns (60-step lookback)
- **XGBoost**: Gradient-boosted classifier for feature-based prediction
- **Ensemble**: Weighted average with dynamic weight adjustment based on recent accuracy
- **Walk-forward training**: Expanding window validation prevents overfitting

### Risk Management
- **Regime detection**: bull/bear/ranging/high-vol classification
- **Kelly position sizing**: Fractional Kelly with volatility adjustment
- **Value at Risk**: Historical VaR 95%/99% + CVaR
- **Dynamic stop-loss**: Volatility-adjusted trailing stops

### News
- **Two-tier sentiment**: FinBERT (free, local) for dev, LLM API for production
- Multi-source RSS feeds (Cointelegraph, CoinDesk, Decrypt)
- Asset-aware filtering

### Backtesting
- Trade simulation with fees and slippage
- Sharpe ratio, max drawdown, win rate, profit factor
- Accuracy breakdown by market regime

---

## Quick Start

```bash
# Install
pip install -e .

# Snapshot analysis (rule-based fallback)
python -m crypto_agent.cli snapshot --symbol BTCUSDT

# With full ML pipeline (after training)
python -m crypto_agent.cli snapshot --symbol BTCUSDT --json

# Train models
python -m crypto_agent.cli train --symbol BTCUSDT --splits 4

# Live streaming
python -m crypto_agent.cli live --symbol BTCUSDT

# Backtest
python -m crypto_agent.cli backtest --symbol BTCUSDT --start 2024-01-01 --end 2025-01-01

# Show accuracy statistics
python -m crypto_agent.cli status
```

## Configuration

Config via `config/default.yaml`, environment variables (`CRYPTO_AGENT_*`), or `.env`:

```bash
# Use LLM for news (instead of default FinBERT)
CRYPTO_AGENT_NEWS__MODE="llm" \
CRYPTO_AGENT_NEWS__LLM_API_URL="https://api.anthropic.com/v1/messages" \
CRYPTO_AGENT_NEWS__LLM_API_KEY="sk-..." \
python -m crypto_agent.cli snapshot --symbol SOLUSDT
```

## Project Layout

```text
crypto_agent/
  agent.py          # Orchestrator (snapshot + live modes)
  cli.py            # CLI with subcommands
  config.py         # Pydantic-settings config
  market_data.py    # Binance REST + async fetch
  stream.py         # WebSocket streaming + candle aggregation
  indicators.py     # 18 vectorized indicators
  features.py       # Multi-timeframe feature fusion
  news_sentiment.py # Two-tier news sentiment
  signals.py        # Legacy rule-based scoring (fallback)
  risk.py           # Regime, Kelly, VaR, dynamic stops
  backtest.py       # Backtesting engine
  accuracy.py       # Prediction tracking + metrics
  models/
    __init__.py
    lstm_model.py   # LSTM model wrapper
    xgboost_model.py # XGBoost model wrapper
    predictor.py    # Ensemble orchestrator
    trainer.py      # Walk-forward training pipeline
tests/
  conftest.py       # Shared fixtures
  test_indicators.py
  test_signals.py
  test_stream.py
  test_predictor.py
  test_news_sentiment.py
  test_risk.py
  test_backtest.py
  test_accuracy.py
config/
  default.yaml      # Default configuration
models/             # Trained model artifacts
data/               # Prediction logs
```

## CLI Reference

| Command    | Description                                         |
|------------|-----------------------------------------------------|
| `snapshot` | Single analysis from REST API (default)             |
| `live`     | Real-time WebSocket streaming                       |
| `backtest` | Historical backtest with MA crossover baseline      |
| `train`    | Train LSTM + XGBoost with walk-forward              |
| `status`   | Show rolling accuracy, confusion matrix             |

## Dependencies

- numpy, pandas — data processing
- scikit-learn — feature preprocessing, PCA
- xgboost — gradient-boosted classifier
- tensorflow — LSTM sequence model
- websockets — real-time data
- httpx — async HTTP
- transformers + torch — FinBERT sentiment
- pydantic-settings — type-safe config
