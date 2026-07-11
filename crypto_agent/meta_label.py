"""Corrective AI: Meta-Labeling (Probability of Profit filter).

Trains a secondary binary classifier that predicts whether a trade signal
from the primary ensemble is likely to be profitable.  Low-probability
signals are downgraded to HOLD, filtering out false positives.

Reference:
    Lopez de Prado (2018) — *Advances in Financial Machine Learning*, ch. 3

Architecture:
    Primary Model → predicts BUY/SELL/HOLD + confidence
                         ↓
            MetaLabelModel → PoP (Probability of Profit)
                         ↓
            Only execute if PoP >= threshold (default 0.55)
"""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb

from crypto_agent.accuracy import PredictionRecord

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Feature encoding helpers
# ---------------------------------------------------------------------------

REGIME_MAP: dict[str, int] = {
    "bull_trend": 0,
    "bear_trend": 1,
    "ranging": 2,
    "high_volatility": 3,
    "high_vol": 3,
    "low_volatility": 4,
}

ACTION_MAP: dict[str, int] = {
    "BUY": 0,
    "SELL": 1,
    "HOLD": 2,
}

N_FEATURES = 9  # confidence + 3 action OH + regime_code + recent_acc + 3 regime OH


def _regime_code(regime: str) -> int:
    return REGIME_MAP.get(regime, 2)  # default 'ranging'


def _action_onehot(action: str) -> tuple[float, float, float]:
    idx = ACTION_MAP.get(action, 2)
    return (1.0, 0.0, 0.0) if idx == 0 else (0.0, 1.0, 0.0) if idx == 1 else (0.0, 0.0, 1.0)


def _regime_onehot(code: int) -> tuple[float, float, float]:
    """bull, bear, high_vol flags (ranging/low_vol = all zeros)."""
    return (1.0, 0.0, 0.0) if code == 0 else (0.0, 1.0, 0.0) if code == 1 else (0.0, 0.0, 1.0) if code == 3 else (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# Meta-label model
# ---------------------------------------------------------------------------


class MetaLabelModel:
    """Secondary binary classifier predicting Probability of Profit (PoP).

    Trained on historical prediction records from AccuracyTracker.
    Features capture model confidence, predicted action, market regime,
    and recent model accuracy.

    Usage:
        meta = MetaLabelModel(config)
        meta.train_from_records(accuracy_tracker._records)
        meta.save()

        pop = meta.predict_pop(feature_vector)
        if meta.should_reject("BUY", pop):
            action = "HOLD"  # gate triggered
    """

    def __init__(
        self,
        enabled: bool = False,
        threshold: float = 0.55,
        model_path: str = "config/models/metaclassifier.joblib",
        n_estimators: int = 200,
        max_depth: int = 4,
        learning_rate: float = 0.05,
    ):
        self.enabled = enabled
        self.threshold = threshold
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate

        self._model: xgb.XGBClassifier | None = None
        self._fitted = False

    # ------------------------------------------------------------------
    # Feature extraction
    # ------------------------------------------------------------------

    def extract_features(
        self,
        record: PredictionRecord,
        recent_records: list[PredictionRecord] | None = None,
    ) -> np.ndarray:
        """Build feature vector from a prediction record.

        Features (9-dim):
          [0]  confidence
          [1-3] action one-hot  (BUY, SELL, HOLD)
          [4]  regime code     (0-4)
          [5]  recent accuracy  (rolling win rate over last 20)
          [6-8] regime flags    (bull, bear, high_vol one-hot)

        Returns:
            Array of shape (9,).
        """
        is_buy, is_sell, is_hold = _action_onehot(record.predicted_action)
        rcode = _regime_code(record.regime)
        rbull, rbear, rhvol = _regime_onehot(rcode)

        # Recent accuracy: proportion of correct predictions in last 20 records
        recent_acc = 0.5  # default
        if recent_records:
            completed = [r for r in recent_records if r.actual_action is not None]
            if completed:
                correct = sum(
                    1 for r in completed[-20:]
                    if r.predicted_action == r.actual_action
                )
                recent_acc = correct / min(len(completed[-20:]), 20)

        return np.array([
            record.confidence,
            is_buy, is_sell, is_hold,
            float(rcode),
            recent_acc,
            rbull, rbear, rhvol,
        ], dtype=np.float32)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def prepare_training_data(
        self,
        records: list[PredictionRecord],
        min_records: int = 100,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Convert prediction records into (X, y) for meta classifier.

        Only BUY/SELL predictions with a completed actual_return are used
        (HOLD actions don't generate trades).  Label = 1 if trade was
        profitable (actual_return > 0), 0 otherwise.

        Args:
            records: Full list of PredictionRecord from AccuracyTracker.
            min_records: Minimum required samples; returns (None, None) if
                         insufficient.

        Returns:
            (X, y) arrays or (None, None) if not enough data.
        """
        # Filter to completed BUY/SELL predictions
        tradable = [
            r for r in records
            if r.actual_return is not None
            and r.predicted_action in ("BUY", "SELL")
        ]

        # Also include HOLD that correctly avoided a loss (return near 0)
        hold_good = [
            r for r in records
            if r.actual_return is not None
            and r.predicted_action == "HOLD"
            and abs(r.actual_return) < 0.005  # correctly held during chop
        ]
        # Sample HOLDs up to 50% of BUY/SELL count to avoid class imbalance
        max_hold = max(len(tradable) // 2, 0)
        hold_good = hold_good[:max_hold]

        candidates = tradable + hold_good

        if len(candidates) < min_records:
            log.warning(
                "Insufficient meta-label training data: %d records (need %d)",
                len(candidates), min_records,
            )
            return None, None

        X_list: list[np.ndarray] = []
        y_list: list[int] = []

        for i, rec in enumerate(candidates):
            recent = candidates[max(0, i - 20):i]
            features = self.extract_features(rec, recent)
            # Label: profitable if actual_return > 0
            label = 1 if rec.actual_return is not None and rec.actual_return > 0 else 0
            X_list.append(features)
            y_list.append(label)

        X = np.array(X_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int32)

        log.info(
            "Meta-label training data: %d samples (%.1f%% profitable)",
            len(y), np.mean(y) * 100,
        )
        return X, y

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train binary XGBoost classifier.

        Args:
            X: Feature matrix (n_samples, n_features).
            y: Labels (1 = profitable, 0 = loss).
        """
        self._model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
        )
        self._model.fit(X, y)
        self._fitted = True
        log.info(
            "Meta-label model trained: %d trees, %d features, %.0f pos / %.0f neg",
            self.n_estimators, X.shape[1], float(np.sum(y == 1)), float(np.sum(y == 0)),
        )

    def train_from_records(
        self,
        records: list[PredictionRecord],
        min_records: int = 100,
    ) -> bool:
        """Convenience: prepare data from record list and train.

        Args:
            records: Prediction records (e.g. from AccuracyTracker).
            min_records: Minimum samples required to train.

        Returns:
            True if training succeeded, False if insufficient data.
        """
        X, y = self.prepare_training_data(records, min_records=min_records)
        if X is None or y is None:
            return False
        self.train(X, y)
        return True

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict_pop(self, features: np.ndarray) -> float:
        """Probability of Profit for a single feature vector.

        Returns value in [0, 1].  1.0 if model not trained (no gate).

        Args:
            features: (9,) feature array.

        Returns:
            PoP score.
        """
        if self._model is None or not self._fitted:
            return 1.0
        # Reshape for single-sample prediction
        proba = self._model.predict_proba(features.reshape(1, -1))
        return float(proba[0, 1])  # probability of class 1 (profitable)

    def should_reject(self, action: str, pop: float) -> bool:
        """Check whether a trade signal should be downgraded to HOLD.

        Args:
            action: Predicted action (BUY/SELL/HOLD).
            pop: Probability of Profit from ``predict_pop``.

        Returns:
            True if the trade should be gated (→ HOLD).
        """
        if not self.enabled or action == "HOLD":
            return False
        return pop < self.threshold

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | None = None) -> None:
        """Persist trained model to disk."""
        path = path or self.model_path
        if self._model is None:
            log.warning("No meta-label model to save")
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._model, path)
        log.info("Meta-label model saved to %s", path)

    def load(self, path: str | None = None) -> bool:
        """Load trained model from disk.

        Returns:
            True if model loaded successfully.
        """
        path = path or self.model_path
        p = Path(path)
        if not p.exists():
            log.info("No meta-label model at %s — gate disabled until trained", path)
            return False
        self._model = joblib.load(path)
        self._fitted = True
        log.info("Meta-label model loaded from %s", path)
        return True
