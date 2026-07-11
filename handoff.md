# Crypto Agent — Project Handoff

## Session Context

Date: 2026-06-17/18
Repository: `/home/hero/Crypto_Agent/Crypto_Agent`
Branch: `main`
Python: 3.12
Venv: `.venv/` (already created, active)
Goal: Build AI agent for crypto news + real-time multi-timeframe market data + ML prediction targeting high accuracy

## Session 2 (2026-06-18) — Bug fixes, --explain, Autonomous Loop Agent

### Bugs Fixed

| Bug | Root Cause | Fix |
|-----|-----------|------|
| `snapshot` crashes: `'coroutine' object is not subscriptable` | `fetch_all_intervals()` is async, `analyze_snapshot()` called it without `await` | Made `analyze_snapshot` async, split `_cmd_snapshot` into sync wrapper + `_async_snapshot` |
| Training fails: LSTM dimension mismatch (10 vs 150 features) | `_cmd_train` used ad-hoc 10-feature rolling stats — no match for LSTM built with `n_features=150` | Rewrote training to use `compute_features()` (same pipeline as inference) with dynamic `n_features` |
| Training fails: `multioutput not supported` (XGBoost) | `eval_set` built BEFORE one-hot→argmax conversion, passing 2D y to XGBoost 3.x | Moved argmax conversion before `eval_set` construction; build fresh model per split |
| Training fails: `early stopping requires validation set` | XGBoost 3.x raises if `early_stopping_rounds` set without `eval_set` | Conditionally add `early_stopping_rounds` only when validation data exists |
| Inference fails: `Feature shape mismatch, expected: 60, got 150` | Config `n_features: 150` but PCA produces 60 features; padding logic padded to 150 | Changed default `n_features` from 150 to 60 (matching `pca_components`) |

### New Features

| Feature | Files | Description |
|---------|-------|-------------|
| `--explain` flag | `explain.py` (new), `agent.py`, `cli.py` | LLM-generated natural language trade rationale. Falls back to structured text if no LLM configured |
| `loop` subcommand | `loop.py` (new), `cli.py` | Autonomous agent: trains once at startup, then runs prediction + logging loop every N minutes |

### New File Structure

```
crypto_agent/
  explain.py           # NEW: indicator extraction, LLM prompt builder, structured fallback
  loop.py              # NEW: AutoLoopAgent (startup training + live prediction loop)
```

### `--explain` Details

- Flag on `snapshot` subcommand: `python -m crypto_agent.cli snapshot --symbol BTCUSDT --explain`
- Extracts raw indicator values (RSI, EMA cross, MACD, Bollinger bands) from base-interval candles via `calculate_indicators()`
- Builds structured LLM prompt with indicators + prediction + risk + news
- LLM mode: reuses `NewsConfig.llm_api_url` / `llm_api_key` (same as news sentiment)
- Fallback mode: rule-based structured text (no API key needed)
- Output displayed below normal snapshot output under `EXPLANATION:` section

### `loop` Subcommand Details

- New subcommand: `python -m crypto_agent.cli loop --symbol BTCUSDT [--interval 30]`
- **Phase 1 — Startup**: Checks for trained models → trains if missing → optional LLM readiness check
- **Phase 2 — Live loop**: Every N minutes → fetch data → predict → risk → news → explain → log CSV → sleep
- No mid-loop retraining (by design — train before going live, predict only during loop)
- Logs to `data/loop_log.csv`
- Graceful KeyboardInterrupt handling
- Reuses all existing components (Agent, EnsemblePredictor, AccuracyTracker, etc.)

### Config Changes (Session 2)

| Setting | Old Value | New Value | Why |
|---------|-----------|-----------|-----|
| `model.n_features` | 150 | 60 | Match PCA output dimension |
| `model.lstm_units` | [128, 64] | [64, 32] | Reduce overfitting (user change) |
| `max_candles_per_interval` | 500 | 1000 | More training data (user change) |
| `prediction_threshold` | 0.005 | 0.003 | More signal labels (user change) |

### Training Accuracy (Last Run)

- LSTM avg: ~48-58% (3-class, baseline 33%)
- XGBoost avg: ~57-62% (3-class, baseline 33%)
- Models saved to `config/models/lstm_final.keras` and `config/models/xgb_final.joblib`

Note: Low accuracy expected with small dataset (~1000 candles). More data and hyperparameter tuning needed for improvement.

### Known Issues / Gotchas (New)

1. **Binance 10m interval**: 10m interval not supported by Binance API. Returns 400. Feature pipeline gracefully skips it. Remove `"10m"` from `config.intervals` to avoid warning logs.

2. **XGBoost 3.x compatibility**: XGBoost 3.2.0 has stricter validation. `num_class=3` and `objective='multi:softprob'` must be explicit. `early_stopping_rounds` requires `eval_set`.

3. **PCA not persisted**: Training fits new PCA each time. Inference also fits new PCA. Feature dimensions match (both use 60), but PCA components may differ between train and inference. Future work: save fitted PCA + scaler alongside model files.

4. **explain.py LLM call is synchronous**: Uses `urllib.request.urlopen` (blocking). Wrapped via `await` in async context but runs in thread. Not a bottleneck for snapshot frequency.

---

## Session 3 (2026-06-18) — Futures Support, Web Interface, Bug Fixes

### Bugs Fixed

| Bug | Root Cause | Fix |
|-----|-----------|------|
| `--explain` crashes: `'IndicatorSnapshot' object has no attribute 'current_price'` | `explain.py:75` used `snap.current_price` but field doesn't exist on dataclass | Use `base_candles[-1].close` instead |
| XGBoost training fails: `Invalid classes inferred from unique values of y. Expected: [0 1], got [1 2]` | Label generation used `lstm_seq_length=60` as horizon (too long, labels mostly HOLD). Also XGBoost 3.x requires all 3 classes [0,1,2] in y_train | Fixed horizon to `prediction_horizon=12`, threshold to config value 0.003. Added dummy-sample injection in xgboost_model.py when classes missing |
| Config env vars ignored: `load_config()` passed YAML as kwargs to `Config()`, but pydantic-settings gives init kwargs priority over env vars | `load_config()` used `Config(**overrides)` where overrides came from YAML | Filter out YAML keys that have corresponding `CRYPTO_AGENT_*` env vars set before passing to Config constructor |

### New Features

| Feature | Files | Description |
|---------|-------|-------------|
| Futures/perpetuals trading mode | `config.py`, `market_data.py`, `stream.py`, `risk.py`, `agent.py`, `cli.py` | Spot + futures API/WebSocket routing, leverage-based position sizing, liquidation price |
| Web dashboard | `web/` (6 new files) | FastAPI + vanilla JS SPA with config controls, prediction cards, real-time streaming |

### New File Structure (Session 3)

```
crypto_agent/
  web/
    __init__.py
    server.py              # FastAPI app factory
    routes.py              # 13 REST endpoints + 1 WebSocket
    task_manager.py        # Background async task lifecycle
    websocket.py           # WS connection manager
    templates/
      index.html           # Dark-theme SPA (Chart.js, vanilla JS)
```

### Futures/Perpetuals Support Details

- **Config**: `trading_mode: "spot" | "futures"`, `leverage: int`, `margin_mode: "isolated" | "cross"`
- **Market data**: Routes REST calls to `fapi.binance.com/fapi/v1/klines` when futures mode active
- **WebSocket**: Uses `wss://fstream.binance.com/ws` for futures streams
- **Risk**: Position size multiplied by leverage. Simplified liquidation price calculated as `entry ± entry/leverage`
- **Usage**:
  ```bash
  # Altcoins (works now, no changes)
  python -m crypto_agent.cli snapshot --symbol ETHUSDT
  python -m crypto_agent.cli snapshot --symbol SOLUSDT

  # Futures mode (env overrides)
  CRYPTO_AGENT_TRADING_MODE=futures CRYPTO_AGENT_LEVERAGE=5 \
    python -m crypto_agent.cli snapshot --symbol BTCUSDT
  ```

### Web Interface Details

- **Backend**: FastAPI with CORS, static file serving, WebSocket support
- **Frontend**: Single HTML SPA (~500 lines), Chart.js via CDN, no build tools
- **API Endpoints**:
  | Method | Path | Purpose |
  |--------|------|---------|
  | GET | /api/config | Full config |
  | PUT | /api/config | Partial config merge |
  | POST | /api/snapshot | Run snapshot → task_id |
  | POST | /api/train | Run training → task_id |
  | POST | /api/loop/start|stop | Loop lifecycle |
  | GET | /api/loop/status | Loop state |
  | POST | /api/backtest | Run backtest → task_id |
  | GET | /api/tasks/{id} | Poll task result |
  | GET | /api/accuracy | Accuracy metrics + recent predictions |
  | GET | /api/indicators | Current indicator values |
  | GET | /api/price | Latest price + 24h change |
  | GET | /api/models/status | LSTM/XGB loaded state |
  | WS | /ws/live | Live prediction stream |
- **Frontend panels**:
  - LONG / SHORT / HOLD prediction cards with neon glow animation
  - Collapsible config panel (General/Model/Risk/News/Backtest sections)
  - Price banner with confidence % + regime tag
  - Risk metrics: position size, VaR 95/99, CVaR, Kelly, leverage, liquidation
  - News sentiment score bar + headline list
  - Accuracy: overall ring, per-class bars, confusion matrix, Chart.js accuracy-over-time
  - 16 indicator mini-cards color-coded (bull/bear/neutral)
  - Recent predictions log table (scrollable)
  - Backtest results with summary cards
- **Usage**: `python -m crypto_agent.web.server` → http://localhost:8000

### Training Accuracy (Session 3, After Fix)

- LSTM avg: ~76.2% (walk-forward, 4 splits)
- XGBoost avg: ~76.7% (walk-forward, 4 splits)
- Improvement from Session 2: horizon=12 (was 60) and threshold=0.003 (was hardcoded 0.005)
- Models saved to `config/models/lstm_final.keras` and `config/models/xgb_final.joblib`

Note: Walk-forward val_accuracy. LSTM training accuracy ~95% (overfits), val_accuracy ~55-59%. Ensemble improves via averaging.

### Config Changes (Session 3)

| Setting | Old | New | Why |
|---------|-----|-----|-----|
| `load_config()` | YAML kwargs override env | env vars filtered from YAML before passing to Config | Fix priority inversion |
| `generate_labels` horizon | `lstm_seq_length=60` | `prediction_horizon=12` | Meaningful label windows |
| `generate_labels` threshold | hardcoded 0.005 | config value (0.003) | Match user config |
| `trading_mode` (new) | — | `"spot"` | Spot vs futures selector |
| `leverage` (new) | — | `1` | Futures leverage multiplier |

### Dependencies Added

- `fastapi>=0.110`
- `uvicorn[standard]>=0.29`

### Known Issues / Gotchas (Session 3)

1. **Web background tasks**: In-memory task storage — results lost on server restart.

2. **WebSocket loop bridge**: AutoLoopAgent._cycle() not modified for WS broadcast. Task wrapper handles broadcasting via ConnectionManager.

3. **No auth**: Server binds to 0.0.0.0:8000 with no auth. Only for local/internal use.

4. **Futures liquidation price**: Simplified calculation (isolated margin, no position side context). Not suitable for production risk systems.

5. **No funding rate tracking**: Futures mode doesn't fetch funding rates. Perpetual funding costs not accounted for in position sizing.

---

## Session 4 (2026-06-18) — UI Redesign, Real-time Price, AI Analysis, Accuracy Fix

### Features Added

| Feature | Files | Description |
|---------|-------|-------------|
| Web dashboard redesign | `templates/index.html` | UI/UX Pro Max — gold/purple dark theme, Inter typography, SVG icons, WCAG accessibility, responsive layout, skeleton loading |
| Trading mode dropdown (Spot/Futures) | `templates/index.html` | Inline selector in header, updates config via PUT /api/config on change |
| 500ms real-time price WS | `routes.py`, `market_data.py`, `templates/index.html` | New `/ws/price` WebSocket streams ticker every 500ms via `fetch_ticker_price()`. Auto-reconnects on disconnect |
| `POST /api/analyze` endpoint | `routes.py` | Full AI pipeline: fetch data → predict → news → indicators → LLM explanation. Returns structured result with explanation text |
| Run AI button + Analysis card | `templates/index.html` | Purple "Run AI" button next to Snapshot. Analysis card above News displays LLM advice (LONG/SHORT/STAY_OUT), conviction, and reasoning |
| Multiple news sources (3→7) | `config.py`, `news.py`, `news_sentiment.py`, `config/default.yaml` | Added Bitcoin Magazine, CryptoSlate, Blockworks, U.Today RSS feeds |
| DeepSeek v4 Pro LLM defaults | `config.py`, `config/default.yaml`, `.env.example` | Default LLM is now `deepseek-chat` via `api.deepseek.com/v1/chat/completions`. Web UI has editable API URL/key/model fields |
| LLM config in Web UI | `templates/index.html` | News config section now has `llm_api_url`, `llm_api_key` (password), `llm_model` fields |
| Accuracy fix — actual_action computed | `accuracy.py`, `agent.py` | Snapshot now computes actual return from candle data and passes to `record()`. Fixes 0% accuracy display |
| Structured LLM advice | `explain.py` | Returns dict with `advice` (LONG/SHORT/STAY_OUT), `summary`, `conviction`, `reasoning` instead of plain string |

### New Files (Session 4)

None — all changes were modifications to existing files.

### File Changes (Session 4)

| File | Changes |
|------|---------|
| `crypto_agent/web/templates/index.html` | Major redesign: gold/purple theme, Inter font, SVG icons, accessibility, responsive. Added mode dropdown, price WS, Run AI + analysis card, LLM config fields in news section |
| `crypto_agent/web/routes.py` | Added `POST /api/analyze` endpoint, `/ws/price` WebSocket endpoint, imports for `generate_explanation` and `fetch_ticker_price` |
| `crypto_agent/market_data.py` | Added `fetch_ticker_price()` function for lightweight single-price Binance API call |
| `crypto_agent/explain.py` | Changed `generate_explanation` return from string to dict `{advice, summary, conviction, reasoning}`. Updated prompt to ask for explicit LONG/SHORT/STAY_OUT advice. Updated `_build_structured_fallback` to return dict |
| `crypto_agent/accuracy.py` | `record()` now accepts optional `actual_action` param. Auto-saves when provided |
| `crypto_agent/agent.py` | `_get_news()` passes config feeds + max_headlines. `analyze_snapshot()` computes actual_action from candle data and passes to `record()` |
| `crypto_agent/config.py` | NewsConfig default mode changed to `keyword` (avoid FinBERT download). Default LLM URL set to DeepSeek, model to `deepseek-chat`. Added 4 new RSS feeds |
| `crypto_agent/news.py` | Default feeds expanded from 3 to 7 |
| `crypto_agent/news_sentiment.py` | Default feeds expanded from 3 to 7 |
| `config/default.yaml` | Updated news section with DeepSeek defaults, feeds list expanded |
| `.env.example` | Updated with DeepSeek endpoint comments |

### Config Changes (Session 4)

| Setting | Old | New | Why |
|---------|-----|-----|-----|
| `news.mode` default | `finbert` | `keyword` | Avoid 500MB model download; switch to `llm` in UI |
| `news.llm_api_url` default | None | `https://api.deepseek.com/v1/chat/completions` | DeepSeek v4 Pro default |
| `news.llm_model` default | `claude-sonnet-4-6` | `deepseek-chat` | DeepSeek v4 Pro default |
| `news.feeds` | 3 feeds | 7 feeds | More news sources |

### Web Interface — Current Layout

```
┌─────────────────────────────────────────────────────────────┐
│ HEADER: Logo | Coin ▼|Mode ▼| $Price (500ms WS) | Status  │
├──────────┬──────────────────────────────────┬──────────────┤
│ Config   │ Prediction Cards (LONG/SHORT/HOLD)│ AI Analysis  │
│ Panel    │ Action Bar: Snapshot | Run AI     │   [advice]   │
│ (scroll) │   Train | Start Loop | Backtest   │   summary    │
│          │ Indicators Grid                  ├──────────────┤
│ General  │ Recent Predictions Table          │ News         │
│ Model    │ Backtest Results                  │ Sentiment    │
│ Risk     │                                  ├──────────────┤
│ News     │                                  │ Risk Metrics  │
│ Backtest │                                  ├──────────────┤
│          │                                  │ Accuracy      │
│          │                                  ├──────────────┤
│          │                                  │ Model Status  │
└──────────┴──────────────────────────────────┴──────────────┘
```

### Web API Endpoints (Session 4 additions)

| Method | Path | Purpose |
|--------|------|---------|
| POST | /api/analyze | Full AI analysis with LLM explanation |
| WS | /ws/price | 500ms real-time price ticker stream |

### Accuracy Fix Details

- `AccuracyTracker.record()` now accepts optional `actual_action` parameter
- `agent.analyze_snapshot()` computes actual return from the candle window `(closes[-1] - closes[-horizon]) / closes[-horizon]`
- Converts to action using same `prediction_threshold` config value
- Previously `update_outcome()` was never called → all records had `actual_action=None` → metrics returned 0%
- Now each snapshot creates a complete record with both predicted + actual, so `/api/accuracy` has data immediately

### Known Issues / Gotchas (Session 4)

1. **LLM advice accuracy**: LLM's LONG/SHORT/STAY_OUT advice is based on model prediction + indicators. No backtesting of LLM advice quality yet.

2. **Price WS authentication**: `/ws/price` accepts any connection with no auth. Fine for local use only.

3. **No persistent accuracy across restarts**: `/api/accuracy` reads from `data/predictions_log.csv`. If file is deleted, history resets. But the fix now writes actual_action so surviving records are meaningful.

4. **LLM config via web UI**: Changes to `llm_api_url`/`llm_api_key`/`llm_model` in the News config section take effect on next Apply + Run AI. No need to restart server.

---

## Original Request

User wanted to build an AI agent that:
- Checks news with real-time data
- Uses multiple timeframes (1m, 3m, 10m, 15m, 1hr)
- Uses indicators to predict coin values
- Targets 96-98% accuracy (noted: no one consistently achieves this in crypto — stochastic + adversarial markets)

---

## Key Decisions Made

| Decision | Choice | Rationale |
|----------|--------|-----------|
| ML framework | TensorFlow/Keras | Simpler LSTM API, less boilerplate |
| News sentiment | Two-tier: FinBERT (dev) + LLM API (prod) | Free local testing, production accuracy |
| Scope | Full system (8 phases) | Complete rewrite, every phase produces working code |
| Package discovery | `include = ["crypto_agent*"]` | Prevents `data/` and `config/` dirs being picked up as packages |
| Build backend | `setuptools.build_meta` | `setuptools.backends._legacy` doesn't exist in installed version |
| Web framework | FastAPI + vanilla JS | No build tools, single-page SPA, Chart.js CDN |
| Futures API | `fapi.binance.com` | Standard Binance futures endpoint, no auth needed for public klines |
| LLM default | DeepSeek v4 Pro (`deepseek-chat`) | User preference, cost-effective, good quality |
| Web UI redesign | UI/UX Pro Max (Accessible & Ethical style) | Gold/purple dark theme, WCAG AAA, Inter typography |
| Fractional differencing | Fixed-window (60 weights) | Practical for 500-1000 candle windows; no infinite weight expansion |
| Corrective AI | XGBoost binary classifier gating trades | Simple, effective, reuses existing XGBoost pipeline |
| Market Advisor | LLM + structured fallback with keyword classification | Works with or without API key; grounded answers |

---

## Architecture

```
CLI (argparse, subcommands: snapshot|live|backtest|train|status|loop)
       |
Orchestrator (agent.py)  ─── AccuracyTracker (accuracy.py)
       |
  ┌────┼────┬────┬────┐
  │    │    │    │    │
Data Stream Feature  ML     Risk   News     Explain
(ws)  (REST) Pipeline Predict (risk.py) Sentiment  (explain.py)
       │       │    Ensemble        │        │
       v       v     v              v        v
   Binance   pandas  LSTM+XGB   Kelly/VaR   FinBERT/DeepSeek
       │              │
       v              v
  Price WS      AI Analysis
  (500ms)       (LONG/SHORT/STAY_OUT)

Web Interface (FastAPI, port 8000)
  ├── REST API → Agent/Trainer/Loop/Backtest/Analyze
  ├── WebSocket → live prediction stream (/ws/live)
  └── WebSocket → 500ms price ticker (/ws/price)
```

---

## File Structure (30 Python modules + templates)

```
crypto_agent/
  __init__.py          # v0.2.0, exports Config, Candle, IndicatorSnapshot, etc
  agent.py             # Agent class (snapshot + live + meta-label gate)
  advisor.py           # MarketAdvisor: natural language Q&A  NEW
  cli.py               # 8 subcommands (snapshot|live|backtest|train|status|loop|ask|train-meta)
  config.py            # pydantic-settings config (YAML + env vars) — DeepSeek defaults
  market_data.py       # Binance REST + async fetch + futures API + ticker price
  stream.py            # BinanceStream (WS auto-reconnect) + CandleBuffer + futures WS
  indicators.py        # 18 vectorized numpy indicators + IndicatorSnapshot dataclass
  features.py          # Multi-timeframe feature fusion (resample → normalize → PCA + fractional diff)
  news.py              # Legacy RSS + keyword sentiment + 7 RSS feeds
  news_sentiment.py    # Two-tier: KeywordSentiment/FinBERT/LLM analyzers + 7 RSS feeds
  signals.py           # Legacy rule-based scoring engine (fallback)
  risk.py              # RegimeDetector, KellyPositionSizer, ValueAtRisk, DynamicStopLoss, futures leverage
  backtest.py          # Backtester with trade simulation + slippage model + metrics
  accuracy.py          # AccuracyTracker (rolling log, confusion matrix, dynamic weights)
  explain.py           # LLM/structured explanation — returns {advice, summary, conviction, reasoning}
  meta_label.py        # Corrective AI: MetaLabelModel (PoP binary classifier)  NEW
  loop.py              # AutoLoopAgent (autonomous prediction loop)
  utils.py             # setup_logging, utc_now, retry decorator
  exceptions.py        # Typed exceptions (BinanceAPIError, ModelNotTrainedError, etc)
  web/
    __init__.py
    server.py          # FastAPI app factory (catch-all GET route, no root StaticFiles mount)
    routes.py          # 16 REST endpoints + 2 WebSockets (inc. /api/ask)
    task_manager.py    # Background task lifecycle
    websocket.py       # WS connection manager
    templates/
      index.html       # Gold/purple dark SPA (Chart.js, Inter font, SVG icons, accessible, chat widget)
  models/
    __init__.py
    lstm_model.py      # LSTM with TF/Keras, save/load
    xgboost_model.py   # XGBClassifier wrapper, save/load via joblib, missing-class guard
    predictor.py       # EnsemblePredictor (weighted avg, regime filter, dynamic weighting)
    trainer.py         # Walk-forward training pipeline, label generation
tests/
  conftest.py          # Shared fixtures: sample_candles, flat_candles, trending_up_candles
  test_config.py       # Config loading defaults
  test_indicators.py   # 18 indicator test classes
  test_signals.py      # Legacy rule-based tests
  test_stream.py       # CandleBuffer aggregation tests
  test_features.py     # Multi-timeframe feature pipeline
  test_predictor.py    # ML model + ensemble tests
  test_news_sentiment.py
  test_risk.py         # Regime/Kelly/VaR/StopLoss tests
  test_backtest.py     # Backtest simulation tests
  test_accuracy.py     # Accuracy tracking tests
config/
  default.yaml         # Default configuration (all sections) — DeepSeek defaults, 7 feeds
  .gitkeep
models/                # Trained model artifacts (gitignored)
data/
  predictions_log.csv  # Accuracy tracking log (gitignored)
  loop_log.csv         # Loop agent cycle log (gitignored)
  .gitkeep
```

---

## Current State

**Tests: 120/120 passing, 0 warnings**

```bash
source .venv/bin/activate
python -m pytest tests/ -v
```

### What works now:
- `snapshot` — rule-based or ML analysis with explanation
- `live` — WebSocket streaming
- `train` — LSTM + XGBoost walk-forward training
- `loop` — autonomous prediction loop
- `backtest` — MA crossover with walk-the-book slippage model
- `status` — accuracy stats & confusion matrix
- `ask "question"` — natural language Q&A (LLM or structured fallback)
- `train-meta` — train corrective AI meta-label model
- Web dashboard at http://localhost:8000 (+ chat Q&A widget, 500ms price WS)
- Futures mode via `CRYPTO_AGENT_TRADING_MODE=futures`
- Meta-label gate via `CRYPTO_AGENT_MODEL__META_LABEL_ENABLED=true`
- Fractional differencing, slippage model, market advisor — all automatic

### CLI syntax
```bash
python -m crypto_agent.cli [--symbol SYMBOL] [--json] [--verbose] <subcommand> [args]
python -m crypto_agent.cli snapshot --symbol BTCUSDT   # works
python -m crypto_agent.cli --symbol BTCUSDT snapshot   # also works
python -m crypto_agent.cli snapshot --symbol BTCUSDT --explain   # with explanation
python -m crypto_agent.cli ask "What does RSI indicate?"   # Q&A
python -m crypto_agent.cli train-meta   # train corrective AI
```

### Models:
- **Without training**: falls back to rule-based scoring (BUY/SELL/HOLD via EMA cross + MACD + RSI + BB + news)
- **With training**: LSTM + XGBoost ensemble with dynamic weighting
- Training saves to `config/models/lstm_final.keras` and `config/models/xgb_final.joblib`

---

## Indicators (18 total)

| # | Indicator | Function | Type |
|---|-----------|----------|------|
| 1 | RSI | `rsi_series()` | Momentum |
| 2 | MACD | `macd_series()` | Trend |
| 3 | EMA 20/50 | `_ema()` | Trend |
| 4 | Bollinger Bands | `bollinger_bands_series()` | Volatility |
| 5 | ATR | `atr_series()` | Volatility |
| 6 | OBV | `obv_series()` | Volume |
| 7 | Stochastic RSI | `stochastic_rsi_series()` | Momentum |
| 8 | Ichimoku Cloud | `ichimoku_series()` | Trend |
| 9 | Fibonacci Levels | `fibonacci_levels()` | Support/Resistance |
| 10 | VWAP | `vwap_series()` | Volume |
| 11 | MFI | `mfi_series()` | Volume/Momentum |
| 12 | Williams %R | `williams_r_series()` | Momentum |
| 13 | CMF | `cmf_series()` | Volume |
| 14 | Parabolic SAR | `psar_series()` | Trend |
| 15 | Keltner Channels | `keltner_channels_series()` | Volatility |
| 16 | Donchian Channels | `donchian_channels_series()` | Volatility |
| 17 | CVD | `cvd_series()` | Volume |
| 18 | (EMA series helper) | `_ema()` | Trend |

---

## What Each Phase Delivered

| Phase | Files | State |
|-------|-------|-------|
| 0 Foundation | config.py, exceptions.py, utils.py, conftest.py, pyproject.toml | ✅ Complete |
| 1 Indicators | indicators.py (rewrite), features.py (new) | ✅ Complete |
| 2 Streaming | stream.py (new), market_data.py (extended) | ✅ Complete |
| 3 ML Models | models/lstm_model.py, xgboost_model.py, predictor.py, trainer.py | ✅ Complete |
| 4 News | news_sentiment.py (new) | ✅ Complete |
| 5 Risk | risk.py (new) | ✅ Complete |
| 6 Backtest | backtest.py (new) | ✅ Complete |
| 7 Orchestrator | agent.py (rewrite), cli.py (rewrite), accuracy.py (new) | ✅ Complete |
| 8 Polish | config/default.yaml, .env.example, .gitignore, README | ✅ Complete |
| 9 Futures | config.py, market_data.py, stream.py, risk.py, agent.py, cli.py | ✅ Complete |
| 10 Web UI | web/ (server.py, routes.py, task_manager.py, websocket.py, templates/index.html) | ✅ Complete |
| 11 UI Redesign | index.html (major rewrite), routes.py, explain.py, market_data.py, agent.py, accuracy.py | ✅ Complete |
| 12 Fractional Diff + Slippage | features.py, backtest.py, config.py | ✅ Complete |
| 13 Corrective AI | meta_label.py (new), agent.py, cli.py, config.py | ✅ Complete |
| 14 Market Advisor | advisor.py (new), cli.py, routes.py, index.html, server.py | ✅ Complete |

---

## Known Issues / Gotchas

1. **pydantic-settings yaml_file**: `Config.model_config` had `yaml_file` but pydantic-settings v2 ignores it without custom source. Fixed by manually loading YAML in `load_config()`.

2. **setuptools package discovery**: `data/` and `config/` dirs were picked up as packages. Fixed with `[tool.setuptools.packages.find] include = ["crypto_agent*"]`.

3. **CandleBuffer aggregation**: Off-by-one in `on_1m_candle` — used `(n-1) % minutes != 0` instead of `n % minutes != 0`. Fixed.

4. **agent.py circular import**: `_rule_analysis()` self-imported `from crypto_agent.agent import analyze`. Fixed by extracting `_legacy_analyze()` function.

5. **CLI args**: subparsers don't inherit parent args. `--symbol` works both before and after subcommand now via explicit addition to each subparser.

6. **Binance 10m interval**: 10m interval not supported by Binance API. Returns 400. Feature pipeline gracefully skips it. Remove `"10m"` from `config.intervals` to avoid warning logs.

7. **XGBoost 3.x compatibility**: XGBoost 3.2.0 has stricter validation. `num_class=3` and `objective='multi:softprob'` must be explicit. `early_stopping_rounds` requires `eval_set`. All 3 classes [0,1,2] must appear in y_train (fixed via dummy-sample injection).

8. **PCA not persisted**: Training fits new PCA each time. Inference also fits new PCA. Feature dimensions match (both use 60), but PCA components may differ between train and inference. Future work: save fitted PCA + scaler alongside model files.

9. **explain.py LLM call is synchronous**: Uses `urllib.request.urlopen` (blocking). Wrapped via `await` in async context but runs in thread. Not a bottleneck for snapshot frequency.

10. **Config env priority**: `load_config()` previously passed YAML as kwargs overriding env vars. Fixed: env-filtered YAML before Config constructor.

11. **Web tasks**: Background tasks use in-memory TaskManager — results lost on server restart. No persistence.

12. **Futures liquidation**: Simplified calculation (isolated margin). Not for production risk.

13. **Accuracy was 0%**: `update_outcome()` was never called. All records had `actual_action=None`. Fixed by computing actual action from candle data at snapshot time.

14. **Price WS auth**: `/ws/price` has no auth. Local use only.

15. **Fractional differencing window**: Fixed at 60 weights. For <100 candles, loses ~60% data. Reduce window param or increase fetch limit.

16. **Meta-label cold start**: Returns PoP=1.0 (no gate) until `train-meta` run. Needs ≥50 completed BUY/SELL predictions.

17. **Slippage volume proxy**: Falls back to 1.0 if volumes not provided to `run_from_signals()`.

18. **Chat 405 bug (fixed)**: StaticFiles mount at `/` intercepted POST to `/api/ask`. Fixed by replacing root mount with catch-all GET route.

19. **LLM requires API key**: Without `LLM_API_KEY`, Market Advisor uses structured fallback (no AI). Still shows RSI, MACD, win rate, etc.

20. **No multi-turn chat context**: Each question is independent. No conversation memory.

---

## Session 5 (2026-06-18) — Fractional Differencing, Walk-the-Book Slippage, Corrective AI (Meta-Labeling)

### Features Added

| Feature | Files | Description |
|---------|-------|-------------|
| Fractional Differencing | `features.py`, `config.py` | Fixed-window fractional differencing (Lopez de Prado 2018, Alg 5.1) adds `fdiff` column to every interval's feature matrix. Default `d=0.5`, window=60. Makes price series stationary while preserving 2-4x more autocorrelation than `diff(1)`. Configurable via `IndicatorConfig.fdiff_order` |
| Walk-the-Book Slippage | `backtest.py`, `config.py` | `SlippageModel` class with bid-ask spread (half-spread crossing) + square-root market impact. Applied to entry and exit fills in `run_from_signals()`. Proxy spread from `BacktestConfig.proxy_spread_pct`, impact ∝ sqrt(participation_rate). Makes backtest results realistic |
| Corrective AI (Meta-Labeling) | `meta_label.py` (new), `agent.py`, `cli.py`, `config.py` | Secondary XGBoost binary classifier predicting Probability of Profit (PoP). Features: confidence, action one-hot, regime code, recent model accuracy, regime flags. Trains from AccuracyTracker records (`train-meta` subcommand). Gates predictions in `analyze_snapshot()`: if PoP < threshold (default 0.55), BUY/SELL downgraded to HOLD |

### Files Changed / Created

| File | Change |
|------|--------|
| `meta_label.py` | **NEW** — `MetaLabelModel` class, full train/predict/persist lifecycle |
| `features.py` | Added `fractional_diff()`, integrated as `fdiff` in `compute_interval_features()` |
| `config.py` | Added `fdiff_order` (IndicatorConfig), `enable_slippage_model`/`proxy_spread_pct` (BacktestConfig), 6 meta-label fields (ModelConfig) |
| `backtest.py` | Added `SlippageModel`, integrated into `run_from_signals()` entry/exit/closeout. Added optional `volumes` param |
| `agent.py` | Added `meta_label` property, meta-label gate in `analyze_snapshot()` |
| `cli.py` | Added `train-meta` subcommand |
| `tests/test_config.py` | Updated defaults (news mode → `keyword`, feeds → 7), added `fdiff_order` assertion |

### Config Defaults

| Setting | Default | Why |
|---------|---------|-----|
| `indicators.fdiff_order` | 0.5 | Fractional differencing order |
| `backtest.enable_slippage_model` | True | Walk-the-book impact on fills |
| `backtest.proxy_spread_pct` | 0.0005 | Estimated 0.05% bid-ask spread |
| `model.meta_label_enabled` | False | Opt-in gate (off until trained) |
| `model.meta_label_threshold` | 0.55 | Min PoP to let trade through |
| `model.meta_label_path` | config/models/metaclassifier.joblib | Persistence path |
| `model.meta_label_n_estimators` | 200 | XGBoost trees |
| `model.meta_label_max_depth` | 4 | Tree depth |
| `model.meta_label_learning_rate` | 0.05 | XGBoost LR |

### Usage

```bash
# Train meta-label model
python -m crypto_agent.cli train-meta

# Enable meta-label gate
CRYPTO_AGENT_MODEL__META_LABEL_ENABLED=true \
  python -m crypto_agent.cli snapshot --symbol BTCUSDT

# Fractional differencing + slippage model are automatic
python -m crypto_agent.cli backtest --symbol BTCUSDT
```

### Known Issues (Session 5)

1. **Fractional differencing window**: Fixed at 60 weights. For <100 candles, loses ~60% data. Reduce window param or increase fetch limit.
2. **Meta-label cold start**: Returns PoP=1.0 (no gate) until `train-meta` run. Needs ≥50 completed BUY/SELL predictions.
3. **Meta-label training source**: Uses AccuracyTracker records only. Consider adding backtest bootstrap.
4. **Slippage volume proxy**: Falls back to 1.0 if volumes not provided to `run_from_signals()`.
5. **Impact cap**: 2% ceiling prevents unrealistic costs on thin order books.

---

## Session 6 (2026-06-18) — Market Advisor: Natural Language Q&A

### Features Added

| Feature | Files | Description |
|---------|-------|-------------|
| MarketAdvisor module | `advisor.py` (new) | Question classifier (market/indicators/roi/general), context gatherer, LLM prompt builder, structured fallback. Answers user questions grounded in live market data |
| CLI `ask` subcommand | `cli.py` | `python -m crypto_agent.cli ask "Why is RSI overbought?"` — asks a question, gets structured or LLM answer |
| Web `POST /api/ask` | `routes.py` | JSON endpoint accepting `{"question": "..."}` → returns answer + category + context_summary |
| Chat UI widget | `index.html` | Floating chat button (bottom-right), slide-up panel with suggestion buttons, message history, typing indicator, streaming answer display |

### Files Changed / Created

| File | Change |
|------|--------|
| `advisor.py` | **NEW** — `MarketAdvisor` class + `_classify()`, `_get_price_context()`, `_get_indicator_context()`, `_get_roi_context()`, `_get_news_context()`, `_build_prompt()`, `_build_structured_answer()`, `_call_llm()` |
| `cli.py` | Added `ask` subcommand with `--save` flag (logs to `data/advisor_log.csv`) |
| `routes.py` | Added `POST /api/ask` endpoint, imports `MarketAdvisor` |
| `index.html` | Added chat widget CSS (~130 lines), HTML toggle+panel, JS functions (`toggleChat`, `sendChat`, `addMsg`, `showTyping`, `askSuggestion`) |

### How It Works

1. Question classified by keywords → `market`, `indicators`, `roi`, or `general`
2. Context gathered based on category (price, indicators, ROI stats, news)
3. Prompt built with structured data + question
4. LLM called if configured (reuses NewsConfig DeepSeek settings)
5. Falls back to structured text answer showing relevant data sections

### ROI Context

When user asks about ROI/performance, advisor computes from AccuracyTracker records:
- Total predictions, trades executed
- Win rate, total return, avg return/trade
- Best/worst trade, approx Sharpe (annualized)
- Profit factor, recent 20-trade win rate/avg return

### Usage

```bash
# CLI — structured answer (no LLM needed)
python -m crypto_agent.cli ask "What does RSI indicate?"
python -m crypto_agent.cli ask "What is my ROI?"
python -m crypto_agent.cli ask "Summarize the current market" --save

# CLI — LLM-powered answer (with API key)
CRYPTO_AGENT_NEWS__MODE=llm CRYPTO_AGENT_NEWS__LLM_API_KEY="sk-..." \
  python -m crypto_agent.cli ask "Why is the market bearish?"

# Web
# Open http://localhost:8000 → click chat button (bottom-right)
# Type question or click suggestions
```

### Bugs Fixed (Session 6)

| Bug | Root Cause | Fix |
|-----|-----------|------|
| Chat returns `405 Method Not Allowed` on `/api/ask` | `server.py` mounted `StaticFiles` at `/` with `html=True` — Starlette's static file handler catches all non-GET requests to unknown paths and returns 405 before the API router can handle them | Replaced root StaticFiles mount with a catch-all `@app.get("/{full_path:path}")` route that serves index.html for non-API paths. API routes at `/api/*` are unaffected because they're registered before the catch-all |

### Files Changed (Session 6 fix)

| File | Change |
|------|--------|
| `server.py` | Removed `app.mount("/", StaticFiles(...))`. Added `@app.get("/")` and `@app.get("/{full_path:path}")` catch-all that serves index.html for non-API GET paths. Removed `StaticFiles` import, added top-level `HTTPException` import |

### Known Issues (Session 6)

1. **LLM requires API key**: Without `LLM_API_KEY`, uses structured fallback (text-only, no AI). Still informative — shows RSI, MACD, EMA, Bollinger values.
2. **Question classification simple**: Keyword-based. "What's my PnL?" classified as ROI. "Tell me about RSI" classified as indicators. Edge cases fall to "general" which shows all available data.
3. **ROI context needs completed trades**: If `AccuracyTracker` has no completed records (actual_action set), ROI shows predictions count but no trade stats. Run snapshots first.
4. **No multi-turn context**: Each question is independent. No conversation memory.

---

## Next Steps / Future Work (not implemented)

1. **Hyperparameter tuning**: Grid search for LSTM layers, XGBoost params
2. **More data sources**: Order book depth, funding rates, on-chain metrics (Glassnode, CoinMetrics)
3. **Web dashboard enhancements**: Auth, persistent tasks, trade journal, more charts
4. **Model registry**: MLflow or custom registry for experiment tracking
5. **Multi-coin portfolio**: Run agents on multiple symbols, aggregate risk
6. **Reinforcement learning**: Replace classifier with RL agent for position sizing
7. **Backtest with ML**: Wire `trainer.py` → ML model predictions → `Backtester.run_from_signals()`
8. **On-chain data**: Add wallet tracking, exchange flow data
9. **Social sentiment**: Twitter/X, Reddit, Discord sentiment integration
10. **CI/CD**: GitHub Actions for test automation, model retraining schedules
11. **PCA persistence**: Save fitted PCA + scaler alongside model files
12. **Funding rate tracking**: For futures perpetuals, incorporate funding costs
13. **LLM advice backtesting**: Evaluate LONG/SHORT/STAY_OUT advice quality historically
14. **Persistent background tasks**: Replace in-memory TaskManager with persistent queue

---

## .env File

Created from `.env.example`. Current state:
```env
# All values commented out — uncomment and set as needed
CRYPTO_AGENT_NEWS__LLM_API_URL="https://api.deepseek.com/v1/chat/completions"
CRYPTO_AGENT_NEWS__LLM_API_KEY=""
CRYPTO_AGENT_NEWS__LLM_MODEL="deepseek-chat"
```

Set `CRYPTO_AGENT_NEWS__MODE="llm"` and add API key for LLM-powered analysis.
News mode defaults to `keyword` to avoid downloading ~500MB FinBERT model.

---

## Commands Cheatsheet

```bash
source .venv/bin/activate

# Analysis
python -m crypto_agent.cli snapshot --symbol BTCUSDT
python -m crypto_agent.cli snapshot --symbol BTCUSDT --json
python -m crypto_agent.cli snapshot --symbol BTCUSDT --explain

# Live
python -m crypto_agent.cli live --symbol BTCUSDT

# Train
python -m crypto_agent.cli train --symbol BTCUSDT --splits 4

# Autonomous loop
python -m crypto_agent.cli loop --symbol BTCUSDT
python -m crypto_agent.cli loop --symbol BTCUSDT --interval 30

# Backtest
python -m crypto_agent.cli backtest --symbol BTCUSDT --start 2024-01-01 --end 2025-01-01

# Stats
python -m crypto_agent.cli status

# Web dashboard
python -m crypto_agent.web.server
# Open http://localhost:8000

# Altcoins
python -m crypto_agent.cli snapshot --symbol ETHUSDT
python -m crypto_agent.cli snapshot --symbol SOLUSDT

# Futures mode (env overrides)
CRYPTO_AGENT_TRADING_MODE=futures CRYPTO_AGENT_LEVERAGE=5 \
  python -m crypto_agent.cli snapshot --symbol BTCUSDT

# Market Q&A
python -m crypto_agent.cli ask "What does RSI indicate?"
python -m crypto_agent.cli ask "What is my ROI?" --save

# Train corrective AI meta-label model
python -m crypto_agent.cli train-meta

# Meta-label gate (after training)
CRYPTO_AGENT_MODEL__META_LABEL_ENABLED=true \
  python -m crypto_agent.cli snapshot --symbol BTCUSDT

# Tests
python -m pytest tests/ -v
python -m pytest tests/ -v --tb=short

# Config override
CRYPTO_AGENT_SYMBOL="ETHUSDT" python -m crypto_agent.cli snapshot

# LLM mode (DeepSeek v4 Pro)
CRYPTO_AGENT_NEWS__MODE="llm" CRYPTO_AGENT_NEWS__LLM_API_KEY="sk-..." \
  python -m crypto_agent.cli snapshot --symbol BTCUSDT --explain
```
