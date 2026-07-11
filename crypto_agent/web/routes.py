"""FastAPI route handlers for Crypto Agent web interface."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect

from crypto_agent.agent import Agent
from crypto_agent.advisor import MarketAdvisor
from crypto_agent.config import Config
from crypto_agent.explain import generate_explanation
from crypto_agent.indicators import calculate_indicators
from crypto_agent.market_data import fetch_klines_async, fetch_all_intervals, fetch_ticker_price
from crypto_agent.models.trainer import Trainer

log = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _config_to_dict(cfg: Config) -> dict:
    """Recursively convert Config to plain dict for JSON response."""
    d = cfg.model_dump()
    # Convert tuples/other non-serializable to lists
    for key, val in d.items():
        if isinstance(val, tuple):
            d[key] = list(val)
        elif isinstance(val, dict):
            for k2, v2 in val.items():
                if isinstance(v2, tuple):
                    val[k2] = list(v2)
    return d


def _deep_merge(base: dict, overrides: dict) -> None:
    """Deep merge overrides into base dict (modifies base in-place)."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@router.get("/config")
async def get_config(request: Request) -> dict:
    """Return full current configuration."""
    cfg: Config = request.app.state.config
    return _config_to_dict(cfg)


@router.put("/config")
async def update_config(request: Request, body: dict) -> dict:
    """Partial config update. Deep-merges body into current config."""
    cfg: Config = request.app.state.config
    current = cfg.model_dump()
    _deep_merge(current, body)
    # Rebuild Config from merged dict
    request.app.state.config = Config(**current)
    return _config_to_dict(request.app.state.config)


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------

@router.post("/snapshot")
async def run_snapshot(request: Request, body: dict | None = None) -> dict:
    """Run a snapshot analysis. Returns immediately with task_id."""
    symbol = (body or {}).get("symbol") or request.app.state.config.symbol
    explain = (body or {}).get("explain", False)
    task_mgr = request.app.state.task_manager
    ws_mgr = request.app.state.ws_manager

    async def _snapshot():
        agent = Agent(request.app.state.config)
        # Fetch candles once — reused for analysis and indicator display
        candles_by_interval = await fetch_all_intervals(
            symbol, request.app.state.config.intervals,
            request.app.state.config.max_candles_per_interval,
            use_futures=request.app.state.config.trading_mode == "futures",
        )
        result = await agent.analyze_snapshot(
            symbol, explain=explain, candles_by_interval=candles_by_interval,
        )

        # Compute indicator snapshot for the UI
        base_interval = request.app.state.config.base_interval
        base_candles = candles_by_interval.get(base_interval)
        if base_candles and len(base_candles) >= 60:
            try:
                ind_snap = calculate_indicators(base_candles)
                result["indicators"] = {
                    k: getattr(ind_snap, k)
                    for k in [
                        "rsi", "macd", "macd_signal", "macd_histogram",
                        "ema_20", "ema_50", "bollinger_upper", "bollinger_middle",
                        "bollinger_lower", "atr", "obv", "stochastic_rsi",
                        "ichimoku_conversion", "ichimoku_base", "ichimoku_span_a",
                        "ichimoku_span_b", "vwap", "mfi", "williams_r", "cmf",
                        "psar", "keltner_upper", "keltner_lower", "donchian_upper",
                        "donchian_lower", "cvd",
                    ]
                    if hasattr(ind_snap, k)
                }
            except Exception as exc:
                log.warning("Failed to compute indicator snapshot: %s", exc)

        return result

    task_id = f"snap_{id(_snapshot)}"
    task_mgr.create(task_id, _snapshot, "fetching candles and running analysis…")
    # Broadcast initial state
    await ws_mgr.broadcast({
        "type": "task_started",
        "task_id": task_id,
        "action": "snapshot",
        "symbol": symbol,
    })
    return {"task_id": task_id, "status": "running"}


# ---------------------------------------------------------------------------
# AI Analysis — full pipeline with LLM explanation
# ---------------------------------------------------------------------------

@router.post("/analyze")
async def run_ai_analysis(request: Request, body: dict | None = None) -> dict:
    """Run full AI analysis cycle: fetch data → predict → news → LLM explain.

    Returns prediction, indicators, risk, news, and LLM-generated analysis text.
    """
    symbol = (body or {}).get("symbol") or request.app.state.config.symbol
    cfg = request.app.state.config
    task_mgr = request.app.state.task_manager
    ws_mgr = request.app.state.ws_manager

    async def _analyze():
        agent = Agent(cfg)

        # Fetch candles once — reused for analysis, explain and indicators
        candles_by_interval = await fetch_all_intervals(
            symbol, cfg.intervals, cfg.max_candles_per_interval,
            use_futures=cfg.trading_mode == "futures",
        )

        # Run analysis with LLM explanation
        result = await agent.analyze_snapshot(
            symbol, explain=True, candles_by_interval=candles_by_interval,
        )

        # Compute indicator snapshot for dashboard
        base_interval = cfg.base_interval
        base_candles = candles_by_interval.get(base_interval)
        if base_candles and len(base_candles) >= 60:
            try:
                ind_snap = calculate_indicators(base_candles)
                result["indicators"] = {
                    k: getattr(ind_snap, k)
                    for k in [
                        "rsi", "macd", "macd_signal", "macd_histogram",
                        "ema_20", "ema_50", "bollinger_upper", "bollinger_middle",
                        "bollinger_lower", "atr", "obv", "stochastic_rsi",
                        "ichimoku_conversion", "ichimoku_base", "ichimoku_span_a",
                        "ichimoku_span_b", "vwap", "mfi", "williams_r", "cmf",
                        "psar", "keltner_upper", "keltner_lower", "donchian_upper",
                        "donchian_lower", "cvd",
                    ]
                    if hasattr(ind_snap, k)
                }
            except Exception as exc:
                log.warning("Failed to compute indicator snapshot: %s", exc)

        # Generate LLM explanation (if not already included by explain=True)
        if "explanation" not in result:
            try:
                result["explanation"] = await generate_explanation(
                    candles_by_interval=candles_by_interval,
                    prediction=result.get("prediction", {}),
                    risk=result.get("risk", {}),
                    news=result.get("news", {}),
                    config=cfg,
                )
            except Exception as exc:
                log.warning("Explanation generation failed: %s", exc)
                result["explanation"] = "Explanation unavailable."

        return result

    task_id = f"ai_{id(_analyze)}"
    task_mgr.create(task_id, _analyze, "running full AI analysis…")
    await ws_mgr.broadcast({
        "type": "task_started",
        "task_id": task_id,
        "action": "analyze",
        "symbol": symbol,
    })
    return {"task_id": task_id, "status": "running"}


# ---------------------------------------------------------------------------
# Ask — Natural Language Q&A
# ---------------------------------------------------------------------------


@router.post("/ask")
async def ask_question(request: Request, body: dict | None = None) -> dict:
    """Answer a natural language question about the market.

    Body:
      {"question": "Why is RSI overbought?", "symbol": "BTCUSDT"}

    Returns structured answer with context summary.
    """
    if not body or "question" not in body:
        raise HTTPException(400, "Missing 'question' in request body")

    question = body["question"]
    symbol = body.get("symbol") or request.app.state.config.symbol
    cfg = request.app.state.config

    try:
        advisor = MarketAdvisor(cfg)
        result = await advisor.ask(question, symbol=symbol)
        return result
    except Exception as exc:
        log.exception("Ask endpoint error")
        raise HTTPException(500, f"Failed to answer question: {exc}")


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

@router.post("/train")
async def run_train(request: Request, body: dict | None = None) -> dict:
    """Run model training. Returns task_id."""
    symbol = (body or {}).get("symbol") or request.app.state.config.symbol
    n_splits = (body or {}).get("splits", 4)
    task_mgr = request.app.state.task_manager
    cfg = request.app.state.config
    ws_mgr = request.app.state.ws_manager

    async def _train():
        task_mgr.set_progress(task_id, "fetching candles…")
        candles_by_interval = await fetch_all_intervals(
            symbol, cfg.intervals, cfg.max_candles_per_interval,
            use_futures=cfg.trading_mode == "futures",
        )
        base_candles = candles_by_interval.get(cfg.base_interval)
        if not base_candles or len(base_candles) < 100:
            raise RuntimeError(f"Insufficient candle data for {symbol}")

        task_mgr.set_progress(task_id, "computing features…")
        import pandas as pd
        from crypto_agent.features import compute_features
        feature_df, feature_pipeline = compute_features(
            candles_by_interval,
            base_interval=cfg.base_interval,
            n_pca_components=cfg.model.pca_components,
            return_pipeline=True,
        )
        features_2d = feature_df.values.astype(np.float32)

        # Align closes to feature rows by timestamp
        close_series = pd.Series(
            [c.close for c in base_candles],
            index=pd.DatetimeIndex([c.close_time for c in base_candles]),
        )
        closes_aligned = close_series.reindex(feature_df.index).values
        cfg.model.n_features = features_2d.shape[1]

        task_mgr.set_progress(task_id, f"training with {n_splits} walk-forward splits…")
        trainer = Trainer(cfg.model)
        results = trainer.train(
            features_2d, closes_aligned, n_splits=n_splits,
            prediction_horizon=cfg.prediction_horizon,
            prediction_threshold=cfg.prediction_threshold,
            feature_pipeline=feature_pipeline,
        )

        lstm_accs = [r.accuracy for r in results["lstm"]]
        xgb_accs = [r.accuracy for r in results["xgb"]]
        return {
            "lstm_avg_accuracy": float(np.mean(lstm_accs)) if lstm_accs else 0,
            "xgb_avg_accuracy": float(np.mean(xgb_accs)) if xgb_accs else 0,
            "lstm_results": [{"accuracy": r.accuracy, "loss": r.loss, "epoch": r.epoch} for r in results["lstm"]],
            "xgb_results": [{"accuracy": r.accuracy} for r in results["xgb"]],
        }

    task_id = f"train_{id(_train)}"
    task_mgr.create(task_id, _train, "starting training…")
    await ws_mgr.broadcast({"type": "task_started", "task_id": task_id, "action": "train"})
    return {"task_id": task_id, "status": "running"}


# ---------------------------------------------------------------------------
# Loop (start / stop / status)
# ---------------------------------------------------------------------------

_loop_agent_ref: dict[str, Any] = {}  # holds reference to running loop


@router.post("/loop/start")
async def start_loop(request: Request, body: dict | None = None) -> dict:
    """Start the autonomous loop in background."""
    global _loop_agent_ref
    if _loop_agent_ref.get("running"):
        raise HTTPException(409, "Loop already running")

    symbol = (body or {}).get("symbol") or request.app.state.config.symbol
    interval_min = (body or {}).get("interval_minutes", 60)
    task_mgr = request.app.state.task_manager
    cfg = request.app.state.config
    ws_mgr = request.app.state.ws_manager

    from crypto_agent.loop import AutoLoopAgent, LoopConfig

    loop_cfg = LoopConfig(interval_minutes=interval_min)

    async def _loop_run():
        global _loop_agent_ref
        agent = AutoLoopAgent(cfg, loop_cfg)
        _loop_agent_ref["agent"] = agent
        _loop_agent_ref["running"] = True
        _loop_agent_ref["symbol"] = symbol

        try:
            await agent.run(symbol)
        finally:
            _loop_agent_ref["running"] = False

    task_id = f"loop_{id(_loop_run)}"
    task_mgr.create(task_id, _loop_run, "starting loop…")
    await ws_mgr.broadcast({
        "type": "loop_started",
        "symbol": symbol,
        "interval_minutes": interval_min,
    })
    return {"task_id": task_id, "status": "running"}


@router.post("/loop/stop")
async def stop_loop(request: Request) -> dict:
    """Stop the running loop."""
    global _loop_agent_ref
    agent = _loop_agent_ref.get("agent")
    if agent and _loop_agent_ref.get("running"):
        await agent.stop()
        _loop_agent_ref["running"] = False
        ws_mgr = request.app.state.ws_manager
        await ws_mgr.broadcast({"type": "loop_stopped"})
        return {"status": "stopped"}
    return {"status": "not_running"}


@router.get("/loop/status")
async def loop_status(request: Request) -> dict:
    """Get loop state."""
    global _loop_agent_ref
    return {
        "running": _loop_agent_ref.get("running", False),
        "symbol": _loop_agent_ref.get("symbol", ""),
    }


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

@router.post("/backtest")
async def run_backtest(request: Request, body: dict | None = None) -> dict:
    """Run backtest. Returns task_id."""
    symbol = (body or {}).get("symbol") or request.app.state.config.symbol
    btc = request.app.state.config.backtest
    start = (body or {}).get("start_date") or btc.start_date
    end = (body or {}).get("end_date") or btc.end_date
    capital = (body or {}).get("initial_capital") or btc.initial_capital
    task_mgr = request.app.state.task_manager
    ws_mgr = request.app.state.ws_manager

    async def _backtest():
        from dataclasses import asdict

        from crypto_agent.backtest import Backtester
        from crypto_agent.config import BacktestConfig
        from crypto_agent.market_data import fetch_binance_klines

        task_mgr.set_progress(task_id, "fetching historical data…")
        candles = fetch_binance_klines(symbol, interval="1h", limit=1000)
        closes = np.array([c.close for c in candles])

        # Moving-average crossover baseline signal (same as CLI backtest command)
        sma50 = np.convolve(closes, np.ones(50) / 50, mode="same")
        sma200 = np.convolve(closes, np.ones(200) / 200, mode="same")
        signals = np.zeros((len(closes), 3))
        for i in range(200, len(closes)):
            if sma50[i] > sma200[i] and closes[i] > sma50[i]:
                signals[i, 0] = 0.55  # BUY
                signals[i, 1] = 0.15
                signals[i, 2] = 0.30
            elif sma50[i] < sma200[i] and closes[i] < sma50[i]:
                signals[i, 0] = 0.15
                signals[i, 1] = 0.55  # SELL
                signals[i, 2] = 0.30
            else:
                signals[i, 2] = 0.60  # HOLD
                signals[i, 0] = 0.20
                signals[i, 1] = 0.20

        task_mgr.set_progress(task_id, "running backtest simulation…")
        bt_config = BacktestConfig(start_date=start, end_date=end, initial_capital=capital)
        bt = Backtester(bt_config)
        result = bt.run_from_signals(closes, signals)

        summary = result.summary()
        return {
            "total_return_pct": summary["total_return_pct"],
            "sharpe_ratio": summary["sharpe_ratio"],
            "max_drawdown_pct": summary["max_drawdown_pct"],
            "win_rate": summary["win_rate"],
            "total_trades": summary["num_trades"],
            "profit_factor": summary["profit_factor"],
            "trades": [asdict(t) for t in result.trade_history[-10:]],
        }

    task_id = f"bt_{id(_backtest)}"
    task_mgr.create(task_id, _backtest, "starting backtest…")
    await ws_mgr.broadcast({"type": "task_started", "task_id": task_id, "action": "backtest"})
    return {"task_id": task_id, "status": "running"}


# ---------------------------------------------------------------------------
# Tasks (poll status)
# ---------------------------------------------------------------------------

@router.get("/tasks/{task_id}")
async def get_task(request: Request, task_id: str) -> dict:
    """Poll a background task's status and result."""
    task_mgr = request.app.state.task_manager
    info = task_mgr.get(task_id)
    if not info:
        raise HTTPException(404, f"Task {task_id} not found")
    resp = {
        "task_id": task_id,
        "status": info.status,
        "progress": info.progress,
    }
    if info.status == "completed":
        resp["result"] = info.result
    elif info.status == "error":
        resp["error"] = info.error
    return resp


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------

@router.get("/accuracy")
async def get_accuracy(request: Request) -> dict:
    """Return accuracy metrics and recent predictions."""
    cfg = request.app.state.config
    from crypto_agent.accuracy import AccuracyTracker
    tracker = AccuracyTracker()
    metrics = tracker.metrics(
        lstm_weight=cfg.model.ensemble_lstm_weight,
        xgb_weight=cfg.model.ensemble_xgb_weight,
    )
    recent = tracker.recent(20)

    return {
        "overall_accuracy": metrics.overall_accuracy,
        "per_class_accuracy": metrics.per_class_accuracy,
        "confusion_matrix": metrics.confusion_matrix,
        "brier_score": metrics.brier_score,
        "total_predictions": metrics.total_predictions,
        "accuracy_by_regime": metrics.accuracy_by_regime,
        "lstm_weight": metrics.lstm_weight,
        "xgb_weight": metrics.xgb_weight,
        "recent_predictions": [
            {
                "timestamp": r.timestamp,
                "symbol": r.symbol,
                "predicted_action": r.predicted_action,
                "confidence": r.confidence,
                "actual_action": r.actual_action,
                "regime": r.regime,
            }
            for r in recent
        ],
    }


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

@router.get("/indicators")
async def get_indicators(request: Request, symbol: str | None = None) -> dict:
    """Compute and return current indicator values."""
    cfg = request.app.state.config
    sym = symbol or cfg.symbol

    candles = await fetch_klines_async(
        sym, interval="1h", limit=100,
        use_futures=cfg.trading_mode == "futures",
    )
    if len(candles) < 60:
        raise HTTPException(400, f"Not enough candle data for {sym}")

    snap = calculate_indicators(candles)
    fields = [
        "rsi", "macd", "macd_signal", "macd_histogram",
        "ema_20", "ema_50", "bollinger_upper", "bollinger_middle", "bollinger_lower",
        "atr", "obv", "stochastic_rsi",
        "ichimoku_conversion", "ichimoku_base", "ichimoku_span_a", "ichimoku_span_b",
        "vwap", "mfi", "williams_r", "cmf",
        "psar", "keltner_upper", "keltner_lower",
        "donchian_upper", "donchian_lower", "cvd",
    ]
    result = {"price": candles[-1].close if candles else 0}
    for f in fields:
        if hasattr(snap, f):
            v = getattr(snap, f)
            result[f] = round(float(v), 4) if isinstance(v, (int, float)) else v
    return result


# ---------------------------------------------------------------------------
# Price
# ---------------------------------------------------------------------------

@router.get("/price")
async def get_price(request: Request, symbol: str | None = None) -> dict:
    """Get latest price + true 24h change (25 hourly candles)."""
    cfg = request.app.state.config
    sym = symbol or cfg.symbol
    use_futures = cfg.trading_mode == "futures"
    candles = await fetch_klines_async(sym, interval="1h", limit=50, use_futures=use_futures)
    if not candles:
        raise HTTPException(400, f"No price data for {sym}")
    current = candles[-1]
    # Candle ~24h ago (24 hourly candles back)
    prev = candles[-25] if len(candles) >= 25 else candles[0]
    change_pct = ((current.close - prev.close) / prev.close * 100) if prev.close else 0
    return {
        "symbol": sym,
        "price": current.close,
        "timestamp": current.close_time.isoformat(),
        "change_24h_pct": round(change_pct, 2),
    }


# ---------------------------------------------------------------------------
# Model status
# ---------------------------------------------------------------------------

@router.get("/models/status")
async def get_models_status(request: Request) -> dict:
    """Check if ML models are loaded/trained."""
    from pathlib import Path
    lstm_path = Path("config/models/lstm_final.keras")
    xgb_path = Path("config/models/xgb_final.joblib")
    return {
        "lstm_loaded": lstm_path.exists(),
        "xgb_loaded": xgb_path.exists(),
        "lstm_weight": request.app.state.config.model.ensemble_lstm_weight,
        "xgb_weight": request.app.state.config.model.ensemble_xgb_weight,
    }


# ---------------------------------------------------------------------------
# WebSocket endpoint
# ---------------------------------------------------------------------------

@router.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    """WebSocket endpoint for live prediction streaming."""
    ws_mgr = ws.app.state.ws_manager
    await ws_mgr.connect(ws)
    try:
        while True:
            data = await ws.receive_text()
            if data == "ping":
                await ws.send_text("pong")
    except WebSocketDisconnect:
        await ws_mgr.disconnect(ws)
    except Exception:
        await ws_mgr.disconnect(ws)


# ---------------------------------------------------------------------------
# Price WebSocket — 500ms real-time ticker
# ---------------------------------------------------------------------------

@router.websocket("/ws/price")
async def websocket_price(ws: WebSocket):
    """WebSocket endpoint streaming price ticker every 500ms."""
    await ws.accept()
    cfg = ws.app.state.config
    try:
        while True:
            try:
                sym = cfg.symbol
                # fetch_ticker_price is blocking urllib — run off the event
                # loop so the whole server doesn't stall every tick.
                data = await asyncio.to_thread(
                    fetch_ticker_price, sym, cfg.trading_mode == "futures",
                )
                price = float(data.get("price", 0))
                await ws.send_json({
                    "type": "price",
                    "symbol": sym,
                    "price": price,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                })
            except Exception:
                await ws.send_json({"type": "price", "symbol": cfg.symbol, "price": 0, "error": True})
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
