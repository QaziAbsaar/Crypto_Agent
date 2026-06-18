"""Autonomous loop agent.

Two-phase lifecycle:

Phase 1 — Startup:
  1. Check if trained models exist.
  2. If missing → run training pipeline.
  3. If models exist → optional LLM readiness check.
  4. Log startup decision.

Phase 2 — Live loop:
  Every ``interval_minutes``:
    1. Fetch candles (all intervals) + news.
    2. Run ML prediction + risk.
    3. Generate explanation (reuses ``explain.py``).
    4. Log cycle to CSV.
    5. Sleep.

Usage:
    agent = AutoLoopAgent(config)
    await agent.run("BTCUSDT")
"""

from __future__ import annotations

import asyncio
import csv
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from crypto_agent.agent import Agent
from crypto_agent.config import Config, load_config
from crypto_agent.explain import generate_explanation
from crypto_agent.market_data import fetch_all_intervals
from crypto_agent.news import fetch_news_digest
from crypto_agent.risk import compute_risk_metrics

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


@dataclass
class LoopConfig:
    """Autonomous loop agent configuration."""

    interval_minutes: int = 60
    json_output: bool = False
    prediction_log_path: str = "data/loop_log.csv"


# ---------------------------------------------------------------------------
# AutoLoopAgent
# ---------------------------------------------------------------------------


class AutoLoopAgent:
    """Single unified agent: startup training + continuous prediction loop."""

    def __init__(self, config: Config, loop_config: LoopConfig | None = None):
        self.config = config
        self.loop_config = loop_config or LoopConfig()
        self._agent = Agent(config)
        self._running = False
        self._log_path = Path(self.loop_config.prediction_log_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self, symbol: str) -> None:
        """Run the autonomous agent (startup + live loop)."""
        sym = symbol.upper()

        # Phase 1: Startup — ensure models are trained
        startup_result = await self._startup(sym)
        self._print_startup(startup_result)

        # Phase 2: Live loop
        self._running = True
        self._init_log()
        log.info("Starting live loop (interval=%d min)", self.loop_config.interval_minutes)

        while self._running:
            try:
                result = await self._cycle(sym)
                self._log_cycle(result)
                if self.loop_config.json_output:
                    import json
                    print(json.dumps(result, default=str))
                else:
                    self._print_cycle(result)
            except Exception as exc:
                log.error("Cycle failed: %s", exc)
                if self.loop_config.json_output:
                    print(f'{{"error": "{exc}"}}')

            await asyncio.sleep(self.loop_config.interval_minutes * 60)

    async def stop(self) -> None:
        """Gracefully stop the loop."""
        self._running = False

    # ------------------------------------------------------------------
    # Phase 1: Startup
    # ------------------------------------------------------------------

    async def _startup(self, symbol: str) -> dict[str, Any]:
        """Ensure trained models exist, train if needed.

        Returns startup status dict.
        """
        lstm_path = Path("config/models/lstm_final.keras")
        xgb_path = Path("config/models/xgb_final.joblib")
        models_exist = lstm_path.exists() and xgb_path.exists()

        if not models_exist:
            log.info("No trained models found. Running initial training…")
            try:
                train_result = await self._train(symbol)
                return {"action": "trained", **train_result}
            except Exception as exc:
                log.error("Initial training failed: %s", exc)
                return {"action": "train_failed", "error": str(exc)}

        # Models exist — check readiness via LLM (optional)
        log.info("Models found. Evaluating readiness…")
        try:
            readiness = await self._check_readiness(symbol)
            if not readiness.get("ready", True):
                log.warning("Readiness check says not ready: %s", readiness.get("reason", ""))
                # Optionally retrain here — for now, proceed anyway
        except Exception as exc:
            log.warning("Readiness check skipped: %s", exc)

        return {"action": "ready", "models": "loaded"}

    async def _train(self, symbol: str) -> dict[str, Any]:
        """Run training pipeline."""
        from crypto_agent.models.trainer import Trainer
        from crypto_agent.features import compute_features
        import pandas as pd

        intervals = self.config.intervals
        candles_by_interval = await fetch_all_intervals(
            symbol, intervals, self.config.max_candles_per_interval
        )

        feature_df = compute_features(
            candles_by_interval,
            base_interval=self.config.base_interval,
            n_pca_components=self.config.model.pca_components,
        )

        base_candles = candles_by_interval.get(self.config.base_interval, [])
        if not base_candles or feature_df.empty:
            raise RuntimeError("Insufficient data for training")

        close_series = pd.Series(
            [c.close for c in base_candles],
            index=pd.DatetimeIndex([c.close_time for c in base_candles]),
        )
        closes_aligned = close_series.reindex(feature_df.index).values
        features_2d = feature_df.values.astype(np.float32)
        self.config.model.n_features = features_2d.shape[1]

        trainer = Trainer(self.config.model)
        results = trainer.train(
            features_2d, closes_aligned, n_splits=4,
            prediction_horizon=self.config.prediction_horizon,
            prediction_threshold=self.config.prediction_threshold,
        )

        lstm_accs = [r.accuracy for r in results.get("lstm", [])]
        xgb_accs = [r.accuracy for r in results.get("xgb", [])]

        # Force agent to reload predictor on next access
        self._agent._predictor = None

        return {
            "lstm_avg_accuracy": float(np.mean(lstm_accs)) if lstm_accs else 0,
            "xgb_avg_accuracy": float(np.mean(xgb_accs)) if xgb_accs else 0,
        }

    async def _check_readiness(self, symbol: str) -> dict[str, Any]:
        """Optional LLM readiness check.

        Reuses the news LLM config. If no LLM configured, returns ready=True.
        """
        from crypto_agent.news_sentiment import NewsConfig

        news_config = self.config.news
        if not news_config.llm_api_url or not news_config.llm_api_key:
            return {"ready": True, "reason": "no LLM configured"}

        # Get accuracy metrics
        metrics = self._agent.accuracy.metrics()
        overall_acc = metrics.overall_accuracy

        # Get current news
        try:
            news = fetch_news_digest(symbol)
        except Exception:
            news = None

        news_summary = f"sentiment={news.label}, score={news.score}" if news else "unavailable"

        prompt = f"""You are a crypto trading model evaluator. Assess whether the current model is ready for live trading.

Model Metrics:
- Overall Accuracy: {overall_acc:.1%}
- Total Predictions: {metrics.total_predictions}

Current Market News: {news_summary}

Respond with JSON:
- "ready": true/false
- "reason": brief explanation (one sentence)
- "action": "proceed" | "retrain" | "investigate"
"""

        try:
            import json
            from urllib.request import Request, urlopen

            payload = json.dumps({
                "model": news_config.llm_model or "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200,
            }).encode()

            req = Request(
                news_config.llm_api_url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {news_config.llm_api_key}",
                },
            )

            with urlopen(req, timeout=15) as resp:
                response_data = json.loads(resp.read().decode())

            content = ""
            if "choices" in response_data:
                content = response_data["choices"][0]["message"]["content"]
            elif "content" in response_data:
                content = response_data["content"][0]["text"]

            import re
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return {
                    "ready": result.get("ready", True),
                    "reason": result.get("reason", ""),
                    "action": result.get("action", "proceed"),
                }
        except Exception as exc:
            log.warning("LLM readiness check failed: %s", exc)

        return {"ready": True, "reason": "check failed, proceeding"}

    # ------------------------------------------------------------------
    # Phase 2: Live cycle
    # ------------------------------------------------------------------

    async def _cycle(self, symbol: str) -> dict[str, Any]:
        """Single prediction cycle."""
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

        # 1. Fetch data
        candles_by_interval = await fetch_all_intervals(
            symbol, self.config.intervals, self.config.max_candles_per_interval
        )
        if not candles_by_interval:
            raise RuntimeError("Failed to fetch candle data")

        base_candles = candles_by_interval.get(self.config.base_interval, [])
        if not base_candles:
            raise RuntimeError(f"No {self.config.base_interval} candles available")

        price = base_candles[-1].close

        # 2. Feature computation + prediction (reuse Agent internals)
        from crypto_agent.features import compute_feature_snapshot

        try:
            feature_df = compute_feature_snapshot(candles_by_interval)
        except Exception as exc:
            log.warning("Feature computation failed: %s", exc)
            return {"timestamp": timestamp, "price": price, "error": str(exc)}

        if not self._agent.predictor.is_ready():
            return {"timestamp": timestamp, "price": price, "error": "models not ready"}

        if feature_df.shape[1] < self.config.model.n_features:
            padded = np.zeros((1, self.config.model.n_features))
            padded[0, :feature_df.shape[1]] = feature_df.values[0]
            feature_2d = padded
        else:
            feature_2d = feature_df.values

        seq_len = self.config.model.lstm_seq_length
        feature_3d = np.tile(feature_2d, (seq_len, 1)).T
        feature_3d = np.expand_dims(feature_3d, axis=0)

        # 3. Predict
        prediction = self._agent.predictor.predict(feature_2d, feature_3d)

        # 4. Risk
        closes = np.array([c.close for c in base_candles])
        risk = compute_risk_metrics(
            closes,
            confidence=prediction.confidence,
            config=self.config.risk,
        )

        # 5. News
        try:
            news = self._agent._get_news(symbol)
        except Exception as exc:
            log.warning("News fetch failed: %s", exc)
            from crypto_agent.news import NewsDigest
            news = NewsDigest(items=[], score=0.0, label="neutral")

        # 6. Explanation
        pred_dict = {
            "action": prediction.action,
            "confidence": prediction.confidence,
            "probabilities": prediction.probabilities,
            "regime": prediction.regime,
            "lstm_contribution": prediction.lstm_contribution,
            "xgb_contribution": prediction.xgb_contribution,
        }
        risk_dict = {
            "regime": risk.regime,
            "var_95": risk.var_95,
            "var_99": risk.var_99,
            "cvar_95": risk.cvar_95,
            "kelly_fraction": risk.kelly_fraction,
            "position_size_pct": risk.position_size_pct,
        }
        news_dict = {
            "sentiment": news.label,
            "score": news.score,
            "headlines": [{"title": item.title, "source": item.source} for item in news.items[:5]],
        }

        explanation = await generate_explanation(
            candles_by_interval=candles_by_interval,
            prediction=pred_dict,
            risk=risk_dict,
            news=news_dict,
            config=self.config,
        )

        # 7. Record for accuracy tracking
        self._agent.accuracy.record(
            symbol=symbol,
            predicted_action=prediction.action,
            confidence=prediction.confidence,
            regime=risk.regime,
        )

        return {
            "timestamp": timestamp,
            "price": round(price, 2),
            "prediction": pred_dict,
            "risk": risk_dict,
            "news": news_dict,
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _init_log(self) -> None:
        """Create CSV log file with headers if not exists."""
        if self._log_path.exists():
            return
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timestamp", "price", "action", "confidence",
                "regime", "news_sentiment", "explanation",
            ])

    def _log_cycle(self, result: dict[str, Any]) -> None:
        """Append cycle result to CSV log."""
        try:
            with open(self._log_path, "a", newline="") as f:
                writer = csv.writer(f)
                pred = result.get("prediction", {})
                news = result.get("news", {})
                writer.writerow([
                    result.get("timestamp", ""),
                    result.get("price", ""),
                    pred.get("action", ""),
                    pred.get("confidence", ""),
                    pred.get("regime", ""),
                    news.get("sentiment", ""),
                    (result.get("explanation", "") or "")[:200],
                ])
        except Exception as exc:
            log.warning("Failed to log cycle: %s", exc)

    # ------------------------------------------------------------------
    # Printing
    # ------------------------------------------------------------------

    def _print_startup(self, result: dict[str, Any]) -> None:
        """Print startup phase result."""
        action = result.get("action", "unknown")
        if action == "trained":
            print(f"\n  Models trained: LSTM acc={result.get('lstm_avg_accuracy', 0):.1%}, "
                  f"XGB acc={result.get('xgb_avg_accuracy', 0):.1%}")
        elif action == "ready":
            print(f"\n  Models loaded. Starting prediction loop…")
        elif action == "train_failed":
            print(f"\n  Training failed: {result.get('error', 'unknown error')}")
        print()

    def _print_cycle(self, result: dict[str, Any]) -> None:
        """Print single cycle output."""
        if "error" in result:
            print(f"[{result.get('timestamp', '?')}] ERROR: {result['error']}")
            return

        pred = result.get("prediction", {})
        news = result.get("news", {})
        ts = result.get("timestamp", "?")
        price = result.get("price", 0)
        action = pred.get("action", "?")
        conf = pred.get("confidence", 0)
        regime = pred.get("regime", "?")
        news_sent = news.get("sentiment", "?")
        expl = result.get("explanation", "")

        print(f"[{ts}] ${price:,.2f} | {action} ({conf:.1%}) | "
              f"regime={regime} | news={news_sent}")

        if expl:
            first_line = expl.split("\n")[0]
            print(f"  → {first_line[:120]}")


