"""Training pipeline: walk-forward validation, label generation, model persistence.

Walk-forward training:
  1. Split historical data into expanding windows
  2. For each window: train both models, validate, record metrics
  3. Final model trained on ALL available data
  4. Log training run metrics
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from crypto_agent.config import ModelConfig
from crypto_agent.models.lstm_model import LSTMModel, build_lstm
from crypto_agent.models.xgboost_model import XGBoostModel

log = logging.getLogger(__name__)

# Class labels
BUY, SELL, HOLD = 0, 1, 2


@dataclass
class TrainResult:
    """Results from a single training run."""

    model_name: str
    accuracy: float
    loss: float
    epoch: int
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class WalkForwardSplit:
    """A single walk-forward train/val split."""

    train_start: str
    train_end: str
    val_start: str
    val_end: str


# ---------------------------------------------------------------------------
# Label generation
# ---------------------------------------------------------------------------


def generate_labels(
    closes: np.ndarray,
    horizon: int = 12,
    threshold: float = 0.005,
) -> np.ndarray:
    """Generate 3-class labels (BUY/SELL/HOLD) from price series.

    For each point, looks ``horizon`` periods ahead:
      - BUY:  future_price >= current_price * (1 + threshold)
      - SELL: future_price <= current_price * (1 - threshold)
      - HOLD: otherwise

    Returns one-hot encoded array of shape (len(closes), 3).
    """
    n = len(closes)
    labels = np.zeros((n, 3), dtype=np.float32)

    for i in range(n - horizon):
        future_return = closes[i + horizon] / closes[i] - 1
        if future_return >= threshold:
            labels[i, BUY] = 1.0
        elif future_return <= -threshold:
            labels[i, SELL] = 1.0
        else:
            labels[i, HOLD] = 1.0

    # Last `horizon` rows have no future — mark as HOLD
    for i in range(max(0, n - horizon), n):
        labels[i, HOLD] = 1.0

    return labels


# ---------------------------------------------------------------------------
# Sequence builder
# ---------------------------------------------------------------------------


def create_sequences(
    features: np.ndarray,
    labels: np.ndarray,
    seq_length: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Create (X, y) sequences for LSTM training.

    X shape: (samples, seq_length, n_features)
    y shape: (samples, 3)
    """
    X, y = [], []
    for i in range(len(features) - seq_length):
        X.append(features[i : i + seq_length])
        y.append(labels[i + seq_length - 1])
    return np.array(X), np.array(y)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class Trainer:
    """Walk-forward training pipeline for both LSTM and XGBoost."""

    def __init__(
        self,
        config: ModelConfig,
        models_dir: str = "config/models",
    ):
        self.config = config
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self.lstm = LSTMModel(config)
        self.xgb = XGBoostModel(config)

        self.lstm_results: list[TrainResult] = []
        self.xgb_results: list[TrainResult] = []

    def build_default_splits(
        self,
        total_rows: int,
        n_splits: int = 4,
        val_ratio: float = 0.15,
    ) -> list[tuple[int, int, int, int]]:
        """Build walk-forward split indices from total row count."""
        splits: list[tuple[int, int, int, int]] = []
        train_end = int(total_rows * 0.4)  # start with 40% train
        step = int(total_rows * (0.6 / n_splits))

        for _ in range(n_splits):
            val_end = min(train_end + int(total_rows * val_ratio), total_rows)
            if val_end <= train_end:
                break
            splits.append((0, train_end, train_end, val_end))
            train_end += step
            if train_end >= total_rows:
                break

        return splits

    def train(
        self,
        features_2d: np.ndarray,
        closes: np.ndarray,
        n_splits: int = 4,
        prediction_horizon: int = 12,
        prediction_threshold: float = 0.005,
        feature_pipeline: dict | None = None,
    ) -> dict[str, list[TrainResult]]:
        """Run walk-forward training for both models.

        Args:
            features_2d: Feature matrix (samples, n_features).
            closes: Close prices for label generation.
            n_splits: Number of walk-forward windows.
            prediction_horizon: Candles ahead to look for label generation.
            prediction_threshold: Min price change to trigger BUY/SELL label.
            feature_pipeline: Fitted feature pipeline dict (PCA + columns)
                to persist alongside the models so inference reproduces the
                exact training feature space.

        Returns:
            Dict with "lstm" and "xgb" result lists.
        """
        # Generate labels
        labels = generate_labels(
            closes,
            horizon=prediction_horizon,
            threshold=prediction_threshold,
        )

        # Drop the trailing `horizon` rows: they have no future price, so
        # generate_labels marks them HOLD — training on them injects noise.
        if len(features_2d) > prediction_horizon:
            features_2d = features_2d[:-prediction_horizon]
            labels = labels[:-prediction_horizon]

        # Build sequences for LSTM
        X_seq, y_seq = create_sequences(
            features_2d, labels, self.config.lstm_seq_length
        )

        # Build walk-forward splits
        splits = self.build_default_splits(len(features_2d), n_splits)

        self.lstm_results = []
        self.xgb_results = []

        for i, (tr_s, tr_e, val_s, val_e) in enumerate(splits):
            log.info("Walk-forward split %d/%d: train [%d:%d] val [%d:%d]",
                      i + 1, len(splits), tr_s, tr_e, val_s, val_e)

            # --- Train LSTM ---
            if len(X_seq) > self.config.lstm_seq_length:
                log.info("Training LSTM split %d…", i + 1)
                # Sequence i spans features[i : i+seq_len]; stop training
                # sequences seq_len early so no train window bleeds into
                # the validation region.
                seq_len = self.config.lstm_seq_length
                lstm_tr_e = max(tr_s, tr_e - seq_len)
                lstm_history = self.lstm.train(
                    X_seq[tr_s:lstm_tr_e],
                    y_seq[tr_s:lstm_tr_e],
                    X_seq[val_s:val_e] if val_e <= len(X_seq) else None,
                    y_seq[val_s:val_e] if val_e <= len(y_seq) else None,
                )
                lstm_acc = lstm_history.get("val_accuracy", lstm_history.get("accuracy", [0]))[-1]
                lstm_loss = lstm_history.get("val_loss", lstm_history.get("loss", [0]))[-1]
                self.lstm_results.append(TrainResult(
                    model_name="lstm",
                    accuracy=float(lstm_acc),
                    loss=float(lstm_loss),
                    epoch=len(lstm_history.get("loss", [])),
                ))

            # --- Train XGBoost ---
            # XGBoost sees one row per timestep, so its labels must be the
            # row-aligned `labels` array. (y_seq is shifted by seq_len-1 for
            # the LSTM — using it here would misalign every label.)
            log.info("Training XGBoost split %d…", i + 1)
            xgb_history = self.xgb.train(
                features_2d[tr_s:tr_e],
                labels[tr_s:tr_e],
                features_2d[val_s:val_e] if val_e <= len(features_2d) else None,
                labels[val_s:val_e] if val_e <= len(labels) else None,
            )

            # XGBoost doesn't return accuracy directly from history — estimate
            xgb_acc = 0.0
            if self.xgb.is_trained():
                if val_e <= len(features_2d) and val_e <= len(labels):
                    preds = self.xgb.predict(features_2d[val_s:val_e])
                    pred_classes = np.argmax(preds, axis=1)
                    true_classes = np.argmax(labels[val_s:val_e], axis=1)
                    xgb_acc = float(np.mean(pred_classes == true_classes))

            self.xgb_results.append(TrainResult(
                model_name="xgboost",
                accuracy=xgb_acc,
                loss=0.0,
                epoch=1,
            ))

            log.info("Split %d: LSTM acc=%.3f, XGB acc=%.3f",
                      i + 1, self.lstm_results[-1].accuracy, self.xgb_results[-1].accuracy)

        # Final training on ALL data
        log.info("Training final models on full dataset…")
        self.lstm.train(X_seq, y_seq)
        self.xgb.train(features_2d, labels)

        # Save final models
        lstm_path = str(self.models_dir / "lstm_final.keras")
        xgb_path = str(self.models_dir / "xgb_final.joblib")
        self.lstm.save(lstm_path)
        self.xgb.save(xgb_path)

        # Persist the feature pipeline so inference reproduces the exact
        # training feature space (same columns, same PCA axes).
        if feature_pipeline is not None:
            from crypto_agent.features import save_pipeline
            save_pipeline(
                feature_pipeline,
                str(self.models_dir / "feature_pipeline.joblib"),
            )

        log.info("Training complete. Models saved to %s", self.models_dir)

        return {"lstm": self.lstm_results, "xgb": self.xgb_results}
