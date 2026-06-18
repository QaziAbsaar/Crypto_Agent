"""Ensemble predictor: combines LSTM + XGBoost with regime-aware filtering.

Flow:
  1. Retrieve latest feature vector(s)
  2. Run LSTM (needs sequence history) and XGBoost (single vector)
  3. Weighted average, adjustable by recent accuracy
  4. Regime filter adjusts confidence
  5. Return Prediction with action, confidence, probabilities
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from crypto_agent.config import ModelConfig
from crypto_agent.models.lstm_model import LSTMModel
from crypto_agent.models.xgboost_model import XGBoostModel

log = logging.getLogger(__name__)

# Class labels
BUY = 0
SELL = 1
HOLD = 2

ACTION_LABELS = {BUY: "BUY", SELL: "SELL", HOLD: "HOLD"}


@dataclass
class Prediction:
    """Structured prediction output."""

    action: str  # BUY / SELL / HOLD
    confidence: float  # 0.0 - 1.0
    probabilities: dict[str, float]  # {"BUY": 0.7, "SELL": 0.1, "HOLD": 0.2}
    lstm_contribution: float
    xgb_contribution: float
    regime: str  # bull, bear, ranging, high_vol


@dataclass
class ModelAccuracy:
    """Rolling accuracy tracker for dynamic weighting."""

    lstm_correct: int = 0
    lstm_total: int = 0
    xgb_correct: int = 0
    xgb_total: int = 0

    def lstm_accuracy(self) -> float:
        return self.lstm_correct / max(self.lstm_total, 1)

    def xgb_accuracy(self) -> float:
        return self.xgb_correct / max(self.xgb_total, 1)


class RegimeDetector:
    """Detect market regime from feature data.

    Uses ADX proxy (ATR/price ratio trend), volatility (ATR %), and
    return distribution to classify regime.
    """

    @staticmethod
    def detect(features: np.ndarray, feature_names: list[str] | None = None) -> str:
        """Detect market regime.

        Simplified heuristic using mean ATR and return dispersion.
        For production, replace with proper ADX calculation on features.
        """
        if features.ndim > 1:
            # Use last row
            row = features[-1]
        else:
            row = features

        # Estimate volatility from feature magnitude
        std_val = float(np.std(row))
        mean_val = float(np.mean(np.abs(row)))

        if mean_val > 0 and std_val / mean_val > 2.0:
            return "high_vol"
        elif std_val > 1.5:
            return "ranging"
        elif std_val < 0.5:
            return "low_vol"
        else:
            return "ranging"


class EnsemblePredictor:
    """Combines LSTM and XGBoost for unified prediction."""

    def __init__(
        self,
        config: ModelConfig,
        lstm_path: str | None = None,
        xgb_path: str | None = None,
    ):
        self.config = config
        self.lstm = LSTMModel(config, lstm_path)
        self.xgb = XGBoostModel(config, xgb_path)
        self.regime_detector = RegimeDetector()
        self.accuracy = ModelAccuracy()

        # Try loading pre-trained models
        loaded_any = False
        if lstm_path:
            try:
                self.lstm.load(lstm_path)
                loaded_any = True
            except Exception as exc:
                log.warning("Could not load LSTM: %s", exc)
        if xgb_path:
            try:
                self.xgb.load(xgb_path)
                loaded_any = True
            except Exception as exc:
                log.warning("Could not load XGBoost: %s", exc)

        if not loaded_any:
            log.info("No pre-trained models loaded. Call train() or load() first.")

    def _get_weights(self) -> tuple[float, float]:
        """Get ensemble weights, adjusted by recent accuracy if enabled."""
        lstm_w = self.config.ensemble_lstm_weight
        xgb_w = self.config.ensemble_xgb_weight

        if self.config.dynamic_weighting and self.accuracy.lstm_total >= 10:
            lstm_acc = self.accuracy.lstm_accuracy()
            xgb_acc = self.accuracy.xgb_accuracy()
            total = lstm_acc + xgb_acc
            if total > 0:
                lstm_w = lstm_acc / total
                xgb_w = xgb_acc / total

        return lstm_w, xgb_w

    def predict(self, features_2d: np.ndarray, features_3d: np.ndarray) -> Prediction:
        """Run ensemble prediction.

        Args:
            features_2d: (1, n_features) for XGBoost.
            features_3d: (1, seq_len, n_features) for LSTM.

        Returns:
            Prediction with weighted ensemble probabilities.
        """
        lstm_probs: np.ndarray | None = None
        xgb_probs: np.ndarray | None = None

        # LSTM prediction
        if self.lstm.is_trained():
            lstm_probs = self.lstm.predict(features_3d)[0]

        # XGBoost prediction
        if self.xgb.is_trained():
            xgb_probs = self.xgb.predict(features_2d)[0]

        # Ensemble: weighted average
        lstm_w, xgb_w = self._get_weights()

        if lstm_probs is not None and xgb_probs is not None:
            ensemble = lstm_w * lstm_probs + xgb_w * xgb_probs
        elif lstm_probs is not None:
            ensemble = lstm_probs
            xgb_w = 0.0
        elif xgb_probs is not None:
            ensemble = xgb_probs
            lstm_w = 0.0
        else:
            # No models — uniform distribution
            ensemble = np.array([1 / 3, 1 / 3, 1 / 3])

        class_idx = int(np.argmax(ensemble))
        action = ACTION_LABELS[class_idx]
        confidence = float(ensemble[class_idx])

        # Regime filtering
        regime = self.regime_detector.detect(features_2d)
        if regime == "high_vol":
            confidence *= 0.6
        elif regime == "low_vol":
            confidence = min(confidence * 1.1, 1.0)

        return Prediction(
            action=action,
            confidence=round(confidence, 4),
            probabilities={
                "BUY": float(ensemble[BUY]),
                "SELL": float(ensemble[SELL]),
                "HOLD": float(ensemble[HOLD]),
            },
            lstm_contribution=float(lstm_probs[class_idx]) if lstm_probs is not None else 0.0,
            xgb_contribution=float(xgb_probs[class_idx]) if xgb_probs is not None else 0.0,
            regime=regime,
        )

    def record_outcome(
        self, prediction: Prediction, actual_class: int
    ) -> None:
        """Record prediction outcome for dynamic weight adjustment."""
        if not self.config.dynamic_weighting:
            return

        actual_label = ACTION_LABELS.get(actual_class, "HOLD")

        # LSTM
        if prediction.lstm_contribution > 0:
            self.accuracy.lstm_total += 1
            if prediction.action == actual_label:
                self.accuracy.lstm_correct += 1

        # XGBoost
        if prediction.xgb_contribution > 0:
            self.accuracy.xgb_total += 1
            if prediction.action == actual_label:
                self.accuracy.xgb_correct += 1

        # Trim history to window
        window = self.config.dynamic_weighting_window
        if self.accuracy.lstm_total > window:
            ratio = window / self.accuracy.lstm_total
            self.accuracy.lstm_correct = int(self.accuracy.lstm_correct * ratio)
            self.accuracy.lstm_total = window
        if self.accuracy.xgb_total > window:
            ratio = window / self.accuracy.xgb_total
            self.accuracy.xgb_correct = int(self.accuracy.xgb_correct * ratio)
            self.accuracy.xgb_total = window

    def is_ready(self) -> bool:
        """At least one model must be trained."""
        return self.lstm.is_trained() or self.xgb.is_trained()
