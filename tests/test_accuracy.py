"""Tests for accuracy tracking."""

from __future__ import annotations

import pytest

from crypto_agent.accuracy import AccuracyTracker


class TestAccuracyTracker:
    def test_record_prediction(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        tracker.record("BTCUSDT", "BUY", 0.8, "bull_trend")
        assert len(tracker._records) == 1
        assert tracker._records[0].predicted_action == "BUY"

    def test_update_outcome(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        tracker.record("BTCUSDT", "BUY", 0.8, "bull_trend")
        tracker.record("BTCUSDT", "SELL", 0.6, "bear_trend")

        # Update most recent (SELL)
        updated = tracker.update_outcome(0.02)  # +2% return
        assert updated is not None
        assert updated.actual_action == "BUY"  # 2% > 0.5% threshold

        # Update the older one (BUY)
        updated2 = tracker.update_outcome(-0.03)  # -3% return
        assert updated2 is not None
        assert updated2.actual_action == "SELL"  # -3% < -0.5% threshold

    def test_metrics_empty(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        metrics = tracker.metrics()
        assert metrics.total_predictions == 0
        assert metrics.overall_accuracy == 0.0

    def test_metrics_after_predictions(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        # Add some predictions with outcomes
        tracker.record("BTCUSDT", "BUY", 0.8, "bull_trend")
        tracker.record("BTCUSDT", "BUY", 0.7, "bull_trend")
        tracker.record("BTCUSDT", "HOLD", 0.6, "ranging")

        # Manually set actual actions
        tracker._records[0].actual_action = "BUY"
        tracker._records[0].actual_return = 0.01
        tracker._records[1].actual_action = "SELL"  # wrong
        tracker._records[1].actual_return = -0.01
        tracker._records[2].actual_action = "HOLD"
        tracker._records[2].actual_return = 0.001

        metrics = tracker.metrics()
        assert metrics.total_predictions == 3
        assert metrics.overall_accuracy == pytest.approx(2 / 3, abs=0.01)

    def test_accuracy_by_regime(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        # All bull_trend predictions, all correct
        for _ in range(5):
            tracker.record("BTCUSDT", "BUY", 0.7, "bull_trend")
        for r in tracker._records:
            r.actual_action = "BUY"
            r.actual_return = 0.01

        metrics = tracker.metrics()
        assert metrics.accuracy_by_regime.get("bull_trend", 0) == 1.0

    def test_confusion_matrix(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        # 2 correct BUY, 1 wrong (BUY predicted but actual SELL)
        tracker.record("BTCUSDT", "BUY", 0.8, "bull_trend")
        tracker.record("BTCUSDT", "BUY", 0.7, "bull_trend")
        tracker.record("BTCUSDT", "BUY", 0.6, "ranging")

        tracker._records[0].actual_action = "BUY"
        tracker._records[1].actual_action = "BUY"
        tracker._records[2].actual_action = "SELL"

        metrics = tracker.metrics()
        cm = metrics.confusion_matrix
        assert cm["BUY"]["BUY"] >= 2
        assert cm["SELL"]["BUY"] >= 1

    def test_recent(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        for i in range(10):
            tracker.record("BTCUSDT", "BUY", 0.5 + i * 0.05, "ranging")
        recent = tracker.recent(3)
        assert len(recent) == 3
        assert recent[0].confidence < recent[-1].confidence  # ascending order = recent last

    def test_update_outcome_no_pending(self) -> None:
        tracker = AccuracyTracker(log_path=None)
        result = tracker.update_outcome(0.01)
        assert result is None
