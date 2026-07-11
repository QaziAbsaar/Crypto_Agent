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
from crypto_agent.features import compute_feature_snapshot, compute_features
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

DEFAULT_INTERVALS = ["1m", "3m", "5m", "10m", "15m", "30m", "1h", "4h", "1d"]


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
        self, symbol: str | None = None, explain: bool = False
    ) -> dict[str, Any]:
        """Single snapshot analysis using REST API.

        Fetches candles for all intervals, computes features, runs
        ML prediction, gets news, and returns structured result.

        Falls back to rule-based scoring if ML models aren't trained.

        Args:
            symbol: Trading pair (default from config).
            explain: If True, generates LLM/structured explanation string
                     (requires ``candles_by_interval`` internally).
        """
        sym = (symbol or self.config.symbol).upper()
        log.info("Analyzing snapshot for %s", sym)

        # Fetch candles for all intervals concurrently
        candles_by_interval = await fetch_all_intervals(
            sym, self.intervals, self.config.max_candles_per_interval,
            use_futures=self.config.trading_mode == "futures",
        )

        if not candles_by_interval:
            raise RuntimeError(f"Failed to fetch any candle data for {sym}")

        latest = candles_by_interval[self.base_interval][-1]
        closes = np.array([c.close for c in candles_by_interval[self.base_interval]])

        # Compute multi-timeframe features
        try:
            feature_df = compute_feature_snapshot(candles_by_interval)
        except Exception as exc:
            log.warning("Feature computation failed: %s. Falling back to rules.", exc)
            return self._rule_analysis(sym, candles_by_interval[self.base_interval])

        # ML prediction
        if self.predictor.is_ready():
            if feature_df.shape[1] < self.config.model.n_features:
                # Pad with zeros if feature count mismatch
                padded = np.zeros((1, self.config.model.n_features))
                padded[0, :feature_df.shape[1]] = feature_df.values[0]
                feature_2d = padded
            else:
                feature_2d = feature_df.values

            # Create 3D sequence for LSTM (duplicate the 2D vector)
            seq_len = self.config.model.lstm_seq_length
            feature_3d = np.tile(feature_2d, (seq_len, 1)).T  # (seq_len, n_features)
            feature_3d = np.expand_dims(feature_3d, axis=0)  # (1, seq_len, n_features)

            prediction = self.predictor.predict(feature_2d, feature_3d)
        else:
            # Fallback: rule-based prediction
            log.info("ML models not trained. Using rule-based scoring.")
            return self._rule_analysis(sym, candles_by_interval[self.base_interval])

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

        # Record prediction for accuracy tracking
        # Compute actual action from recent price change within candle window
        if len(closes) > self.config.prediction_horizon:
            lookback = min(self.config.prediction_horizon, len(closes) - 1)
            actual_return = (closes[-1] - closes[-(lookback + 1)]) / closes[-(lookback + 1)]
            threshold = self.config.prediction_threshold
            if actual_return >= threshold:
                actual_action = "BUY"
            elif actual_return <= -threshold:
                actual_action = "SELL"
            else:
                actual_action = "HOLD"
        else:
            actual_action = None

        self.accuracy.record(
            symbol=sym,
            predicted_action=prediction.action,
            confidence=prediction.confidence,
            regime=risk.regime,
            actual_action=actual_action,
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

        completed = self._buffer.on_1m_candle(candle)

        # When any higher interval completes, run prediction
        # but at minimum run on every 1m candle
        if "1m" not in completed:
            return

        # Build candles dict from buffer
        candles_by_interval = {
            interval: self._buffer.get_buffer(interval)
            for interval in self.intervals
        }

        try:
            feature_df = compute_feature_snapshot(candles_by_interval)
        except Exception as exc:
            log.warning("Live feature computation error: %s", exc)
            return

        if feature_df.empty:
            return

        closes = np.array([c.close for c in self._buffer.get_buffer("1m")])

        # ML prediction
        if self.predictor.is_ready():
            feature_2d = feature_df.values
            seq_len = self.config.model.lstm_seq_length
            n_features = feature_2d.shape[1]
            feature_3d = np.tile(feature_2d, (seq_len, 1)).T
            feature_3d = np.expand_dims(feature_3d, axis=0)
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

    def _rule_analysis(
        self,
        symbol: str,
        candles: list[Candle] | None = None,
    ) -> dict[str, Any]:
        """Fallback: legacy single-interval analysis."""
        from crypto_agent.agent import _legacy_analyze
        return _legacy_analyze(symbol)

    def _get_news(self, symbol: str) -> NewsDigest:
        """Fetch and analyze news using configured feeds."""
        try:
            return fetch_news_digest(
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
