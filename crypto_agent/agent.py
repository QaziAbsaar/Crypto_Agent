"""Main orchestrator: wires market data, features, ML prediction, risk, news.

Two modes:
  - **Snapshot**: Single analysis from REST API (backward compatible).
  - **Live**: Real-time WebSocket streaming with continuous prediction.

Usage:
    from crypto_agent.agent import Agent
    agent = Agent()
    result = await agent.analyze_snapshot("BTCUSDT")
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

import numpy as np

from crypto_agent.accuracy import AccuracyTracker, PredictionRecord
from crypto_agent.config import Config, load_config
from crypto_agent.features import (
    INTERVAL_MINUTES,
    compute_features,
    load_pipeline,
)
from crypto_agent.market_data import (
    Candle,
    fetch_all_intervals,
    fetch_binance_klines,
)
from crypto_agent.meta_label import MetaLabelModel
from crypto_agent.models.predictor import EnsemblePredictor, Prediction
from crypto_agent.news import NewsDigest, base_asset, fetch_news_digest
from crypto_agent.risk import RegimeDetector, compute_risk_metrics
from crypto_agent.signals import build_recommendation as build_rule_recommendation
from crypto_agent.stream import BinanceStream, CandleBuffer

log = logging.getLogger(__name__)

# NOTE: Binance has no "10m" kline interval — do not add it here, the API
# returns 400 Bad Request for it. (10m can still be aggregated locally
# from 1m candles by CandleBuffer.)
DEFAULT_INTERVALS = ["1m", "3m", "5m", "15m", "30m", "1h", "4h", "1d"]


class Agent:
    """Crypto prediction agent — orchestrates data → features → ML → risk."""

    def __init__(self, config: Config | None = None):
        self.config = config or load_config()
        self.intervals = self.config.intervals or DEFAULT_INTERVALS
        self.base_interval = self.config.base_interval

        # Sub-components (lazy-loaded)
        self._predictor: EnsemblePredictor | None = None
        self._accuracy: AccuracyTracker | None = None
        self._meta_label: MetaLabelModel | None = None
        self._buffer: CandleBuffer | None = None
        self._stream: BinanceStream | None = None
        self._news_analyzer = None
        self._feature_pipeline: dict | None = None
        self._pipeline_checked = False

    # ------------------------------------------------------------------
    # Lazy properties
    # ------------------------------------------------------------------

    @property
    def predictor(self) -> EnsemblePredictor:
        if self._predictor is None:
            self._predictor = EnsemblePredictor(
                self.config.model,
                lstm_path="config/models/lstm_final.keras",
                xgb_path="config/models/xgb_final.joblib",
            )
        return self._predictor

    @property
    def accuracy(self) -> AccuracyTracker:
        if self._accuracy is None:
            self._accuracy = AccuracyTracker()
        return self._accuracy

    @property
    def feature_pipeline(self) -> dict | None:
        """Fitted feature pipeline (PCA + columns) saved at training time.

        Guarantees inference runs in the exact feature space the models
        were trained on. None if no training has happened yet.
        """
        if not self._pipeline_checked:
            self._feature_pipeline = load_pipeline()
            self._pipeline_checked = True
            if self._feature_pipeline:
                n = self._feature_pipeline.get("n_features")
                if n:
                    self.config.model.n_features = int(n)
                log.info("Loaded feature pipeline (%d features)", n or -1)
        return self._feature_pipeline

    def reset_models(self) -> None:
        """Force reload of predictor + feature pipeline (e.g. after retrain)."""
        self._predictor = None
        self._feature_pipeline = None
        self._pipeline_checked = False

    @property
    def meta_label(self) -> MetaLabelModel:
        if self._meta_label is None:
            self._meta_label = MetaLabelModel(
                enabled=self.config.model.meta_label_enabled,
                threshold=self.config.model.meta_label_threshold,
                model_path=self.config.model.meta_label_path,
                n_estimators=self.config.model.meta_label_n_estimators,
                max_depth=self.config.model.meta_label_max_depth,
                learning_rate=self.config.model.meta_label_learning_rate,
            )
            self._meta_label.load()
        return self._meta_label

    # ------------------------------------------------------------------
    # Snapshot analysis (synchronous, backward-compatible)
    # ------------------------------------------------------------------

    async def analyze_snapshot(
        self,
        symbol: str | None = None,
        explain: bool = False,
        candles_by_interval: dict[str, list[Candle]] | None = None,
    ) -> dict[str, Any]:
        """Single snapshot analysis using REST API.

        Fetches candles for all intervals, computes features, runs
        ML prediction, gets news, and returns structured result.

        Falls back to rule-based scoring if ML models aren't trained.

        Args:
            symbol: Trading pair (default from config).
            explain: If True, generates LLM/structured explanation
                     (requires ``candles_by_interval`` internally).
            candles_by_interval: Pre-fetched candles (skips re-fetching —
                useful for callers that already have the data).
        """
        sym = (symbol or self.config.symbol).upper()
        log.info("Analyzing snapshot for %s", sym)

        # Fetch candles for all intervals concurrently (unless provided)
        if candles_by_interval is None:
            candles_by_interval = await fetch_all_intervals(
                sym, self.intervals, self.config.max_candles_per_interval,
                use_futures=self.config.trading_mode == "futures",
            )

        if not candles_by_interval or self.base_interval not in candles_by_interval:
            raise RuntimeError(f"Failed to fetch any candle data for {sym}")

        base_candles = candles_by_interval[self.base_interval]
        latest = base_candles[-1]
        closes = np.array([c.close for c in base_candles])

        # Resolve pending prediction outcomes now that time has passed
        self._resolve_pending_outcomes(sym, base_candles)

        # Compute multi-timeframe features in the training feature space
        pipeline = self.feature_pipeline
        try:
            feature_df = compute_features(
                candles_by_interval,
                base_interval=self.base_interval,
                n_pca_components=self.config.model.pca_components,
                fitted_pca=pipeline.get("pca") if pipeline else None,
                fitted_columns=pipeline.get("columns") if pipeline else None,
            )
        except Exception as exc:
            log.warning("Feature computation failed: %s. Falling back to rules.", exc)
            return self._rule_analysis(sym, base_candles)

        # ML prediction
        if self.predictor.is_ready() and not feature_df.empty:
            feature_2d, feature_3d = self._build_model_inputs(feature_df)
            prediction = self.predictor.predict(feature_2d, feature_3d)
        else:
            # Fallback: rule-based prediction
            log.info("ML models not trained. Using rule-based scoring.")
            return self._rule_analysis(sym, base_candles)

        # Risk metrics
        risk = compute_risk_metrics(
            closes,
            confidence=prediction.confidence,
            config=self.config.risk,
            leverage=self.config.leverage,
            trading_mode=self.config.trading_mode,
            current_price=latest.close,
        )

        # Corrective AI: meta-label gate (downgrade low-PoP trades to HOLD)
        meta_gated = False
        if self.meta_label.enabled and prediction.action != "HOLD":
            # Build feature vector from this prediction + risk regime
            meta_record = PredictionRecord(
                timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                symbol=sym,
                predicted_action=prediction.action,
                confidence=prediction.confidence,
                actual_return=None,
                actual_action=None,
                regime=risk.regime,
                model_version="0.2.0",
            )
            meta_features = self.meta_label.extract_features(
                meta_record,
                self.accuracy.recent(20),
            )
            pop = self.meta_label.predict_pop(meta_features)
            if self.meta_label.should_reject(prediction.action, pop):
                log.info(
                    "Meta-label gate: %s (PoP=%.2f) → HOLD",
                    prediction.action, pop,
                )
                prediction.confidence = max(prediction.confidence * 0.5, 1 - pop)
                prediction.action = "HOLD"
                meta_gated = True

        # News
        news = self._get_news(sym)

        # Record prediction as *pending* — its outcome is resolved on a
        # later run once the prediction horizon has elapsed, using the real
        # forward price move (see _resolve_pending_outcomes).
        self.accuracy.record(
            symbol=sym,
            predicted_action=prediction.action,
            confidence=prediction.confidence,
            regime=risk.regime,
        )

        result = self._format_output(
            symbol=sym,
            price=latest.close,
            prediction=prediction,
            risk=risk,
            news=news,
        )

        # Optional explanation
        if explain:
            from crypto_agent.explain import generate_explanation

            result["explanation"] = await generate_explanation(
                candles_by_interval=candles_by_interval,
                prediction=result["prediction"],
                risk=result["risk"],
                news=result["news"],
                config=self.config,
            )

        return result

    # ------------------------------------------------------------------
    # Live streaming
    # ------------------------------------------------------------------

    async def run_live(self, symbol: str | None = None) -> None:
        """Run live streaming analysis.

        Connects to Binance WebSocket, receives 1m candles, aggregates
        to higher intervals, computes features on each new candle,
        runs prediction.
        """
        sym = (symbol or self.config.symbol).upper()
        log.info("Starting live mode for %s", sym)

        use_futures = self.config.trading_mode == "futures"
        self._buffer = CandleBuffer(maxlen=self.config.max_candles_per_interval)
        self._stream = BinanceStream(sym, self._on_candle, interval="1m", use_futures=use_futures)

        # Pre-fetch historical data for all intervals
        log.info("Pre-fetching historical data…")
        intervals_data = await fetch_all_intervals(sym, self.intervals, 500, use_futures=use_futures)
        for interval, candles in intervals_data.items():
            for candle in candles:
                if interval == "1m":
                    self._buffer.on_1m_candle(candle)
                else:
                    self._buffer.on_completed_candle(candle, interval)

        log.info("Starting WebSocket stream…")
        await self._stream.run()

    async def _on_candle(self, candle: Candle) -> None:
        """Handle a new 1m candle from WebSocket."""
        if self._buffer is None:
            return

        self._buffer.on_1m_candle(candle)

        # Build candles dict from buffer
        candles_by_interval = {
            interval: self._buffer.get_buffer(interval)
            for interval in self.intervals
        }

        pipeline = self.feature_pipeline
        try:
            feature_df = compute_features(
                candles_by_interval,
                base_interval=self.base_interval,
                n_pca_components=self.config.model.pca_components,
                fitted_pca=pipeline.get("pca") if pipeline else None,
                fitted_columns=pipeline.get("columns") if pipeline else None,
            )
        except Exception as exc:
            log.warning("Live feature computation error: %s", exc)
            return

        if feature_df.empty:
            return

        closes = np.array([c.close for c in self._buffer.get_buffer("1m")])

        # ML prediction
        if self.predictor.is_ready():
            feature_2d, feature_3d = self._build_model_inputs(feature_df)
            prediction = self.predictor.predict(feature_2d, feature_3d)
        else:
            log.info("Live mode: models not ready, skipping ML prediction")
            return

        # Risk
        risk = compute_risk_metrics(
            closes, confidence=prediction.confidence, config=self.config.risk,
            leverage=self.config.leverage, trading_mode=self.config.trading_mode,
        )

        # Log prediction
        log.info(
            "LIVE %s | %s (%.1f%%) | regime=%s | pos_size=%.1f%%",
            prediction.action,
            f"{prediction.confidence:.1%}",
            prediction.confidence * 100,
            risk.regime,
            risk.position_size_pct,
        )

        # Record
        self.accuracy.record(
            symbol="",
            predicted_action=prediction.action,
            confidence=prediction.confidence,
            regime=risk.regime,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_model_inputs(
        self, feature_df: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build (XGBoost 2D, LSTM 3D) inputs from the feature matrix.

        XGBoost gets the most recent row: shape (1, n_features).
        LSTM gets the last ``seq_len`` real rows: shape (1, seq_len,
        n_features) — an actual temporal sequence, not a tiled copy of a
        single vector. If history is shorter than seq_len, the earliest
        row is repeated to pad the front.
        """
        values = feature_df.values.astype(np.float32)
        n_target = self.config.model.n_features

        # Pad/trim feature dimension only if no pipeline guaranteed the width
        n = values.shape[1]
        if n < n_target:
            padded = np.zeros((values.shape[0], n_target), dtype=np.float32)
            padded[:, :n] = values
            values = padded
        elif n > n_target:
            values = values[:, :n_target]

        feature_2d = values[-1:].copy()

        seq_len = self.config.model.lstm_seq_length
        if len(values) >= seq_len:
            seq = values[-seq_len:]
        else:
            pad_rows = np.repeat(values[:1], seq_len - len(values), axis=0)
            seq = np.vstack([pad_rows, values])
        feature_3d = seq[np.newaxis, :, :]  # (1, seq_len, n_features)

        return feature_2d, feature_3d

    def _resolve_pending_outcomes(
        self, symbol: str, base_candles: list[Candle]
    ) -> None:
        """Resolve pending prediction outcomes using real forward returns."""
        try:
            base_minutes = INTERVAL_MINUTES.get(self.base_interval, 1)
            horizon_minutes = self.config.prediction_horizon * base_minutes
            resolved = self.accuracy.resolve_pending(
                base_candles,
                horizon_minutes=horizon_minutes,
                threshold=self.config.prediction_threshold,
                symbol=symbol,
            )
            if resolved:
                log.info("Resolved %d pending prediction outcomes", resolved)
        except Exception as exc:
            log.warning("Failed to resolve pending outcomes: %s", exc)

    def _rule_analysis(
        self,
        symbol: str,
        candles: list[Candle] | None = None,
    ) -> dict[str, Any]:
        """Fallback: legacy single-interval analysis."""
        from crypto_agent.agent import _legacy_analyze
        return _legacy_analyze(symbol)

    def _get_news(self, symbol: str) -> Any:
        """Fetch and analyze news using the configured sentiment mode.

        Honors ``config.news.mode`` (keyword / finbert / llm) via
        NewsSentimentAnalyzer. Falls back to a neutral digest on failure.
        """
        try:
            if self._news_analyzer is None:
                from crypto_agent.news_sentiment import NewsSentimentAnalyzer
                self._news_analyzer = NewsSentimentAnalyzer(self.config.news)
            return self._news_analyzer.analyze(
                symbol,
                feeds=self.config.news.feeds,
                max_items=self.config.news.max_headlines,
            )
        except Exception as exc:
            log.warning("News fetch failed: %s", exc)
            return NewsDigest(items=[], score=0.0, label="neutral")

    def _format_output(
        self,
        symbol: str,
        price: float,
        prediction: Prediction,
        risk: Any,
        news: NewsDigest,
    ) -> dict[str, Any]:
        """Format agent output as structured dict."""
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "symbol": symbol,
            "price": round(price, 2),
            "prediction": {
                "action": prediction.action,
                "confidence": round(prediction.confidence, 4),
                "probabilities": prediction.probabilities,
                "regime": prediction.regime,
                "lstm_contribution": round(prediction.lstm_contribution, 4),
                "xgb_contribution": round(prediction.xgb_contribution, 4),
            },
            "risk": {
                "regime": risk.regime,
                "var_95": risk.var_95,
                "var_99": risk.var_99,
                "cvar_95": risk.cvar_95,
                "kelly_fraction": risk.kelly_fraction,
                "position_size_pct": round(risk.position_size_pct, 2),
                "leverage": risk.leverage,
                "liquidation_price": round(risk.liquidation_price, 2) if risk.liquidation_price else None,
            },
            "news": {
                "sentiment": news.label,
                "score": round(news.score, 4),
                "headlines": [asdict(item) for item in news.items[:5]],
            },
            "accuracy": asdict(self.accuracy.metrics()),
            "disclaimer": "Research signal only. This is not financial advice and does not guarantee profit.",
        }

    # ------------------------------------------------------------------
    # Sync convenience (matches original signature)
    # ------------------------------------------------------------------


def _legacy_analyze(symbol: str, interval: str = "1h", limit: int = 240) -> dict[str, Any]:
    """Backward-compatible single-interval analysis (rule-based).

    Used by both the module-level ``analyze()`` and the Agent's
    rule-based fallback.
    """
    candles = fetch_binance_klines(symbol, interval, limit)
    from crypto_agent.indicators import calculate_indicators as _calc_ind
    indicators = _calc_ind(candles)
    news = fetch_news_digest(symbol)
    recommendation = build_rule_recommendation(candles, indicators, news)
    latest = candles[-1]

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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


# Backward-compatible alias
analyze = _legacy_analyze
