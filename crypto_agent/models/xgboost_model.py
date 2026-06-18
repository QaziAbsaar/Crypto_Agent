"""XGBoost feature-based classifier.

XGBoost operates on a single feature vector (not sequences),
making it complementary to the LSTM.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import xgboost as xgb

from crypto_agent.config import ModelConfig
from crypto_agent.exceptions import ModelLoadError, ModelNotTrainedError

log = logging.getLogger(__name__)


def build_xgboost(params: dict[str, Any] | None = None) -> xgb.XGBClassifier:
    """Build an XGBoost classifier with sensible defaults."""
    default_params = {
        "n_estimators": 500,
        "max_depth": 8,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "objective": "multi:softprob",
        "num_class": 3,
        "eval_metric": "mlogloss",
        "random_state": 42,
        "verbosity": 1,
    }
    if params:
        default_params.update(params)
    return xgb.XGBClassifier(**default_params)


class XGBoostModel:
    """XGBoost model wrapper with predict/save/load."""

    def __init__(self, config: ModelConfig, model_path: str | None = None):
        self.config = config
        self.model_path = Path(model_path) if model_path else None
        self._model: xgb.XGBClassifier | None = None

    @property
    def model(self) -> xgb.XGBClassifier:
        if self._model is None:
            raise ModelNotTrainedError("XGBoost model not loaded or trained")
        return self._model

    def build(self, early_stopping: int | None = None) -> xgb.XGBClassifier:
        """Build a fresh model."""
        params = {
            "n_estimators": self.config.xgb_n_estimators,
            "max_depth": self.config.xgb_max_depth,
            "learning_rate": self.config.xgb_learning_rate,
            "subsample": self.config.xgb_subsample,
            "colsample_bytree": self.config.xgb_colsample_bytree,
        }
        if early_stopping is not None and early_stopping > 0:
            params["early_stopping_rounds"] = early_stopping
        self._model = build_xgboost(params)
        return self._model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, list[float]]:
        """Train the classifier.

        X shape: (samples, n_features)
        y shape: (samples,) with class labels 0, 1, 2 (BUY=0, SELL=1, HOLD=2)

        Always builds a fresh model (walk-forward requires resetting per split).
        """
        # Build fresh model each call — walk-forward needs clean state per split
        es = self.config.xgb_early_stopping_rounds if (X_val is not None and y_val is not None) else None
        self.build(early_stopping=es)

        # Convert one-hot to class labels BEFORE building eval_set
        if y_train.ndim == 2 and y_train.shape[1] == 3:
            y_train = np.argmax(y_train, axis=1)
        if y_val is not None and y_val.ndim == 2 and y_val.shape[1] == 3:
            y_val = np.argmax(y_val, axis=1)

        # XGBoost sklearn wrapper requires all classes [0,1,2] in y
        # If any class missing, add a dummy sample for that class
        n_classes = getattr(self.config, 'num_class', 3) if hasattr(self, 'config') else 3
        unique = np.unique(y_train)
        missing = [c for c in range(n_classes) if c not in unique]
        if missing:
            dummy_X = np.tile(X_train[0], (len(missing), 1))
            dummy_y = np.array(missing, dtype=y_train.dtype)
            X_train = np.vstack([X_train, dummy_X])
            y_train = np.append(y_train, dummy_y)
            log.warning("Added %d dummy samples for missing classes: %s", len(missing), missing)

        eval_set = None
        if X_val is not None and y_val is not None:
            eval_set = [(X_val, y_val)]

        self.model.fit(
            X_train,
            y_train,
            eval_set=eval_set,
            verbose=True,
        )
        return {"train_logloss": list(self.model.evals_result()["validation_0"]["mlogloss"]) if eval_set else []}  # type: ignore[union-attr]

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            features: Shape (samples, n_features).

        Returns:
            Array of shape (samples, 3) with [p_buy, p_sell, p_hold].
        """
        if features.ndim == 1:
            features = features.reshape(1, -1)
        return self.model.predict_proba(features)

    def save(self, path: str | Path | None = None) -> str:
        """Save model to disk via joblib."""
        save_path = Path(path or self.model_path or "models/xgboost.joblib")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, str(save_path))
        log.info("XGBoost model saved to %s", save_path)
        return str(save_path)

    def load(self, path: str | Path | None = None) -> None:
        """Load model from disk."""
        load_path = Path(path or self.model_path)
        if not load_path.exists():
            raise ModelLoadError(f"Model not found: {load_path}")
        self._model = joblib.load(str(load_path))
        log.info("XGBoost model loaded from %s", load_path)

    def is_trained(self) -> bool:
        return self._model is not None
