"""Prediction accuracy tracking: rolling log, confusion matrix, dynamic weighting.

Persists to ``data/predictions_log.csv``.
"""

from __future__ import annotations

import bisect
import csv
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class PredictionRecord:
    """A single prediction record."""

    timestamp: str
    symbol: str
    predicted_action: str
    confidence: float
    actual_return: float | None  # set after horizon elapses
    actual_action: str | None
    regime: str
    model_version: str


@dataclass
class AccuracyMetrics:
    """Aggregate accuracy metrics."""

    overall_accuracy: float
    per_class_accuracy: dict[str, float]
    confusion_matrix: dict[str, dict[str, int]]
    brier_score: float
    total_predictions: int
    accuracy_by_regime: dict[str, float]
    lstm_weight: float
    xgb_weight: float


class AccuracyTracker:
    """Track prediction accuracy, maintain rolling log, compute metrics.

    Args:
        log_path: Path to CSV log file. None = no persistence.
        log_window: Number of recent predictions to use for metrics.
    """

    def __init__(
        self,
        log_path: str | None = "data/predictions_log.csv",
        log_window: int = 1000,
    ):
        self.log_path = Path(log_path) if log_path else None
        self.log_window = log_window
        self._records: list[PredictionRecord] = []

        # Load existing log
        if self.log_path and self.log_path.exists():
            self._load()

    def record(
        self,
        symbol: str,
        predicted_action: str,
        confidence: float,
        regime: str,
        model_version: str = "0.2.0",
        actual_action: str | None = None,
    ) -> None:
        """Record a prediction.

        If ``actual_action`` is provided (e.g. from snapshot candle data),
        accuracy is immediately computable. Otherwise call ``update_outcome`` later.
        """
        record = PredictionRecord(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            symbol=symbol,
            predicted_action=predicted_action,
            confidence=confidence,
            actual_return=None,
            actual_action=actual_action,
            regime=regime,
            model_version=model_version,
        )
        self._records.append(record)
        self._trim()
        # Always persist — pending records must survive process restarts
        # so their outcomes can be resolved on later runs.
        self._save()

    def update_outcome(
        self,
        actual_return: float,
        threshold: float = 0.005,
    ) -> PredictionRecord | None:
        """Update the most recent un-updated prediction with actual outcome.

        Args:
            actual_return: The actual return over the prediction horizon.
            threshold: Threshold for classifying actual_return as BUY/SELL/HOLD.

        Returns:
            The updated record, or None if no pending record found.
        """
        for record in reversed(self._records):
            if record.actual_return is None:
                record.actual_return = actual_return
                if actual_return >= threshold:
                    record.actual_action = "BUY"
                elif actual_return <= -threshold:
                    record.actual_action = "SELL"
                else:
                    record.actual_action = "HOLD"
                self._save()
                return record
        return None

    def resolve_pending(
        self,
        candles: list[Any],
        horizon_minutes: int,
        threshold: float = 0.005,
        symbol: str | None = None,
    ) -> int:
        """Resolve pending predictions using real forward price moves.

        For each pending record whose prediction horizon has elapsed:
        entry price = close of the first candle closing at/after the
        prediction timestamp; exit price = close of the first candle
        closing at/after timestamp + horizon. The realized return is then
        classified into BUY/SELL/HOLD with ``threshold``.

        Args:
            candles: Base-interval candles (objects with ``close_time``
                and ``close``), oldest first.
            horizon_minutes: Prediction horizon in minutes.
            threshold: Return threshold for BUY/SELL classification.
            symbol: If set, only resolve records for this symbol.

        Returns:
            Number of records resolved.
        """
        if not candles:
            return 0

        close_times = [c.close_time for c in candles]
        now = datetime.now(timezone.utc)
        # Entry/exit candles must be reasonably close to their targets
        max_gap = timedelta(minutes=max(5, horizon_minutes // 4))
        resolved = 0

        for record in self._records:
            if record.actual_action is not None:
                continue
            if symbol and record.symbol and record.symbol.upper() != symbol.upper():
                continue
            try:
                ts = datetime.fromisoformat(record.timestamp)
            except ValueError:
                continue
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)

            target = ts + timedelta(minutes=horizon_minutes)
            if now < target:
                continue  # horizon not elapsed yet

            i_entry = bisect.bisect_left(close_times, ts)
            i_exit = bisect.bisect_left(close_times, target)
            if i_entry >= len(candles) or i_exit >= len(candles):
                continue  # candle history doesn't cover the exit yet
            if close_times[i_entry] - ts > max_gap:
                continue  # history no longer covers the entry point
            if close_times[i_exit] - target > max_gap:
                continue

            entry_price = candles[i_entry].close
            exit_price = candles[i_exit].close
            if not entry_price:
                continue

            actual_return = (exit_price - entry_price) / entry_price
            record.actual_return = round(actual_return, 6)
            if actual_return >= threshold:
                record.actual_action = "BUY"
            elif actual_return <= -threshold:
                record.actual_action = "SELL"
            else:
                record.actual_action = "HOLD"
            resolved += 1

        if resolved:
            self._save()
        return resolved

    def metrics(
        self,
        window: int | None = None,
        lstm_weight: float = 0.4,
        xgb_weight: float = 0.6,
    ) -> AccuracyMetrics:
        """Compute accuracy metrics over recent predictions.

        Args:
            window: Number of recent records to evaluate. Defaults to all.
            lstm_weight: Current LSTM ensemble weight.
            xgb_weight: Current XGBoost ensemble weight.

        Returns:
            AccuracyMetrics with overall/per-class/brier/regime breakdown.
        """
        completed = [r for r in self._records if r.actual_action is not None]
        if window:
            completed = completed[-window:]
        if not completed:
            return AccuracyMetrics(
                overall_accuracy=0.0,
                per_class_accuracy={},
                confusion_matrix={},
                brier_score=0.0,
                total_predictions=0,
                accuracy_by_regime={},
                lstm_weight=lstm_weight,
                xgb_weight=xgb_weight,
            )

        # Confusion matrix
        classes = ["BUY", "SELL", "HOLD"]
        confusion: dict[str, dict[str, int]] = {
            c: {cc: 0 for cc in classes} for c in classes
        }
        correct = 0
        brier_sum = 0.0
        regime_correct: dict[str, int] = defaultdict(int)
        regime_total: dict[str, int] = defaultdict(int)

        for record in completed:
            predicted = record.predicted_action
            actual = record.actual_action or "HOLD"
            confusion[actual][predicted] += 1
            if predicted == actual:
                correct += 1
            brier_sum += (1.0 - record.confidence) ** 2
            regime_correct[record.regime] += 1 if predicted == actual else 0
            regime_total[record.regime] += 1

        total = len(completed)
        overall_acc = correct / total
        brier_score = brier_sum / total

        # Per-class accuracy
        per_class: dict[str, float] = {}
        for cls in classes:
            total_cls = sum(confusion[cls].values())
            per_class[cls] = confusion[cls][cls] / total_cls if total_cls > 0 else 0.0

        # Accuracy by regime
        acc_by_regime: dict[str, float] = {}
        for regime, total_count in regime_total.items():
            acc_by_regime[regime] = regime_correct[regime] / total_count

        return AccuracyMetrics(
            overall_accuracy=round(overall_acc, 4),
            per_class_accuracy={k: round(v, 4) for k, v in per_class.items()},
            confusion_matrix=confusion,
            brier_score=round(brier_score, 4),
            total_predictions=total,
            accuracy_by_regime=acc_by_regime,
            lstm_weight=lstm_weight,
            xgb_weight=xgb_weight,
        )

    def _trim(self) -> None:
        """Trim records to log_window."""
        if len(self._records) > self.log_window:
            self._records = self._records[-self.log_window:]

    def _save(self) -> None:
        """Persist records to CSV."""
        if not self.log_path:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=[
                    "timestamp", "symbol", "predicted_action", "confidence",
                    "actual_return", "actual_action", "regime", "model_version",
                ])
                writer.writeheader()
                for record in self._records:
                    writer.writerow({
                        "timestamp": record.timestamp,
                        "symbol": record.symbol,
                        "predicted_action": record.predicted_action,
                        "confidence": record.confidence,
                        "actual_return": record.actual_return,
                        "actual_action": record.actual_action,
                        "regime": record.regime,
                        "model_version": record.model_version,
                    })
        except Exception as exc:
            log.warning("Failed to save accuracy log: %s", exc)

    def _load(self) -> None:
        """Load records from CSV."""
        if not self.log_path or not self.log_path.exists():
            return
        try:
            with open(self.log_path) as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self._records.append(PredictionRecord(
                        timestamp=row["timestamp"],
                        symbol=row["symbol"],
                        predicted_action=row["predicted_action"],
                        confidence=float(row["confidence"]),
                        actual_return=float(row["actual_return"]) if row.get("actual_return") else None,
                        actual_action=row.get("actual_action") or None,
                        regime=row.get("regime", "unknown"),
                        model_version=row.get("model_version", "0.1.0"),
                    ))
            log.info("Loaded %d prediction records from %s", len(self._records), self.log_path)
        except Exception as exc:
            log.warning("Failed to load accuracy log: %s", exc)

    def recent(self, n: int = 10) -> list[PredictionRecord]:
        """Return the most recent N records."""
        return self._records[-n:]
