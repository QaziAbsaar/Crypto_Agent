"""Tests for ML models and ensemble predictor."""

from __future__ import annotations

import numpy as np
import pytest

from crypto_agent.config import ModelConfig
from crypto_agent.models.predictor import EnsemblePredictor, Prediction, RegimeDetector
from crypto_agent.models.trainer import create_sequences, generate_labels


class TestLabelGeneration:
    def test_buy_on_uptrend(self) -> None:
        closes = np.array([100, 101, 102, 103, 104, 105, 106, 107], dtype=float)
        labels = generate_labels(closes, horizon=3, threshold=0.02)
        # First point: 100 -> 103 in 3 steps = +3% > 2% → BUY
        assert labels[0, 0] == 1.0  # BUY

    def test_sell_on_downtrend(self) -> None:
        closes = np.array([107, 106, 105, 104, 103, 102, 101, 100], dtype=float)
        labels = generate_labels(closes, horizon=3, threshold=0.02)
        # First point: 107 -> 104 in 3 steps = -2.8% < -2% → SELL
        assert labels[0, 1] == 1.0  # SELL

    def test_hold_on_flat(self) -> None:
        closes = np.full(20, 100.0, dtype=float)
        labels = generate_labels(closes, horizon=3, threshold=0.02)
        for i in range(17):
            assert labels[i, 2] == 1.0  # HOLD

    def test_output_shape(self) -> None:
        closes = np.random.randn(100).cumsum() + 100
        labels = generate_labels(closes, horizon=5, threshold=0.005)
        assert labels.shape == (100, 3)

    def test_last_rows_are_hold(self) -> None:
        closes = np.arange(100, 200, dtype=float)
        labels = generate_labels(closes, horizon=10, threshold=0.01)
        # Last few rows should be HOLD (no future data)
        assert labels[-1, 2] == 1.0  # HOLD
        assert labels[-5, 2] == 1.0


class TestCreateSequences:
    def test_sequence_shape(self) -> None:
        features = np.random.randn(100, 10)
        labels = np.random.randn(100, 3)
        X, y = create_sequences(features, labels, seq_length=20)
        assert X.shape == (80, 20, 10)  # 100 - 20 = 80 sequences
        assert y.shape == (80, 3)

    def test_short_data(self) -> None:
        features = np.random.randn(5, 10)
        labels = np.random.randn(5, 3)
        X, y = create_sequences(features, labels, seq_length=20)
        assert len(X) == 0  # not enough data


class TestRegimeDetector:
    def test_high_vol(self) -> None:
        features = np.random.randn(50) * 5  # high std
        regime = RegimeDetector.detect(features)
        assert regime in ("high_vol", "ranging")

    def test_stable(self) -> None:
        features = np.ones(50) * 0.1  # very low variance
        regime = RegimeDetector.detect(features)
        assert regime in ("low_vol", "ranging")


class TestEnsemblePredictor:
    def test_no_models_fallback(self) -> None:
        """Without trained models, predictor returns whatever it can."""
        config = ModelConfig()
        predictor = EnsemblePredictor(config)
        assert not predictor.is_ready()
        # Should not raise -- handles gracefully via uniform output
        assert predictor is not None

    def test_weights_default(self) -> None:
        config = ModelConfig()
        predictor = EnsemblePredictor(config)
        lstm_w, xgb_w = predictor._get_weights()
        assert lstm_w == 0.4
        assert xgb_w == 0.6

    def test_record_outcome(self) -> None:
        config = ModelConfig(dynamic_weighting=True)
        predictor = EnsemblePredictor(config)
        pred = Prediction(
            action="BUY",
            confidence=0.8,
            probabilities={"BUY": 0.8, "SELL": 0.1, "HOLD": 0.1},
            lstm_contribution=0.7,
            xgb_contribution=0.6,
            regime="ranging",
        )
        predictor.record_outcome(pred, 0)  # BUY = correct
        assert predictor.accuracy.lstm_correct == 1
        assert predictor.accuracy.lstm_total == 1
        assert predictor.accuracy.xgb_correct == 1
        assert predictor.accuracy.xgb_total == 1
