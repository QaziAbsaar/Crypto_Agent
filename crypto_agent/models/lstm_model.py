"""LSTM sequence prediction model.

Architecture:
  Input(seq_len × n_features)
    → LSTM(128, return_sequences=True) → Dropout(0.3)
    → LSTM(64) → Dropout(0.3)
    → Dense(32, relu)
    → Dense(3, softmax)  [BUY / SELL / HOLD]
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from crypto_agent.config import ModelConfig
from crypto_agent.exceptions import ModelLoadError, ModelNotTrainedError

log = logging.getLogger(__name__)


def build_lstm(
    seq_length: int = 60,
    n_features: int = 150,
    n_units: list[int] | None = None,
    dropout: float = 0.3,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """Build and compile the LSTM model."""
    if n_units is None:
        n_units = [128, 64]

    model = tf.keras.Sequential(name="crypto_lstm")
    model.add(
        tf.keras.layers.Input(shape=(seq_length, n_features), name="input")
    )

    for i, units in enumerate(n_units):
        return_seq = i < len(n_units) - 1
        model.add(
            tf.keras.layers.LSTM(units, return_sequences=return_seq, name=f"lstm_{i}")
        )
        model.add(tf.keras.layers.Dropout(dropout, name=f"dropout_{i}"))

    model.add(tf.keras.layers.Dense(32, activation="relu", name="dense"))
    model.add(
        tf.keras.layers.Dense(3, activation="softmax", name="output")
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


class LSTMModel:
    """LSTM model wrapper with predict/save/load."""

    def __init__(self, config: ModelConfig, model_path: str | None = None):
        self.config = config
        self.model_path = Path(model_path) if model_path else None
        self._model: tf.keras.Model | None = None

    @property
    def model(self) -> tf.keras.Model:
        if self._model is None:
            raise ModelNotTrainedError("LSTM model not loaded or trained")
        return self._model

    def build(self) -> tf.keras.Model:
        """Build a fresh model (random weights)."""
        self._model = build_lstm(
            seq_length=self.config.lstm_seq_length,
            n_features=self.config.n_features,
            n_units=self.config.lstm_units,
            dropout=self.config.lstm_dropout,
            learning_rate=self.config.lstm_learning_rate,
        )
        log.info("Built LSTM: %s", self._model.summary())
        return self._model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, list[float]]:
        """Train the model. X shape: (samples, seq_len, n_features)."""
        if self._model is None:
            self.build()

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=self.config.lstm_patience,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5,
                patience=5,
                min_lr=1e-6,
            ),
        ]

        validation_data = (X_val, y_val) if X_val is not None else None

        history = self.model.fit(
            X_train,
            y_train,
            epochs=self.config.lstm_epochs,
            batch_size=self.config.lstm_batch_size,
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )

        return history.history

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            features: Shape (samples, seq_len, n_features) or (seq_len, n_features).

        Returns:
            Array of shape (samples or 1, 3) with [p_buy, p_sell, p_hold].
        """
        if features.ndim == 2:
            features = np.expand_dims(features, axis=0)
        return self.model.predict(features, verbose=0)

    def save(self, path: str | Path | None = None) -> str:
        """Save model weights to disk."""
        save_path = Path(path or self.model_path or "models/lstm.keras")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(str(save_path))
        log.info("LSTM model saved to %s", save_path)
        return str(save_path)

    def load(self, path: str | Path | None = None) -> None:
        """Load model weights from disk."""
        load_path = Path(path or self.model_path)
        if not load_path.exists():
            raise ModelLoadError(f"Model not found: {load_path}")
        self._model = tf.keras.models.load_model(str(load_path))
        log.info("LSTM model loaded from %s", load_path)

    def is_trained(self) -> bool:
        return self._model is not None
