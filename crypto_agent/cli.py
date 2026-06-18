"""Command-line interface with subcommands.

Subcommands:
  snapshot   Single analysis from REST API (default)
  live       Real-time streaming analysis
  backtest   Run historical backtest
  train      Train ML models
  status     Show model accuracy stats
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from crypto_agent.config import load_config
from crypto_agent.utils import setup_logging

log = logging.getLogger(__name__)


def _add_symbol_arg(subparser: argparse.ArgumentParser) -> None:
    """Add --symbol to a subparser (subparsers don't inherit parent args)."""
    subparser.add_argument(
        "--symbol",
        default="BTCUSDT",
        help="Binance symbol (e.g., BTCUSDT, ETHUSDT)",
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Multi-timeframe ML-powered crypto prediction agent",
    )
    parser.add_argument(
        "--symbol",
        default="BTCUSDT",
        help="Binance symbol (e.g., BTCUSDT, ETHUSDT)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON output",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging",
    )

    sub = parser.add_subparsers(dest="command", help="Subcommand")

    # --- snapshot ---
    snap = sub.add_parser("snapshot", help="Single analysis snapshot (default)")
    _add_symbol_arg(snap)
    snap.add_argument("--interval", default="1h", help="Candle interval for legacy mode")
    snap.add_argument("--limit", type=int, default=240, help="Candle limit (legacy mode)")
    snap.add_argument("--explain", action="store_true", help="Generate LLM-powered natural language explanation")

    # --- live ---
    live = sub.add_parser("live", help="Real-time streaming analysis")
    _add_symbol_arg(live)

    # --- backtest ---
    bt = sub.add_parser("backtest", help="Run historical backtest")
    _add_symbol_arg(bt)
    bt.add_argument("--start", default="2024-01-01", help="Start date")
    bt.add_argument("--end", default="2025-01-01", help="End date")
    bt.add_argument("--capital", type=float, default=10_000.0, help="Initial capital")

    # --- train ---
    train = sub.add_parser("train", help="Train ML models")
    _add_symbol_arg(train)
    train.add_argument("--force", action="store_true", help="Force retrain")
    train.add_argument("--splits", type=int, default=4, help="Walk-forward splits")

    # --- status ---
    status = sub.add_parser("status", help="Show model accuracy stats")
    _add_symbol_arg(status)

    # --- loop ---
    loop_parser = sub.add_parser("loop", help="Autonomous prediction loop (train + predict + log)")
    _add_symbol_arg(loop_parser)
    loop_parser.add_argument(
        "--interval", type=int, default=None,
        help="Loop interval in minutes (overrides config default 60)",
    )

    args = parser.parse_args()
    setup_logging("DEBUG" if args.verbose else "INFO")

    # Default command: snapshot
    if not args.command or args.command == "snapshot":
        return _cmd_snapshot(args)
    elif args.command == "live":
        return _cmd_live(args)
    elif args.command == "backtest":
        return _cmd_backtest(args)
    elif args.command == "train":
        return _cmd_train(args)
    elif args.command == "status":
        return _cmd_status(args)
    elif args.command == "loop":
        return _cmd_loop(args)
    else:
        parser.print_help()
        return 1


def _cmd_snapshot(args: argparse.Namespace) -> int:
    """Run single snapshot analysis."""
    return asyncio.run(_async_snapshot(args))


async def _async_snapshot(args: argparse.Namespace) -> int:
    """Async snapshot implementation."""
    try:
        from crypto_agent.agent import Agent

        config = load_config()
        config.symbol = args.symbol

        agent = Agent(config)
        result = await agent.analyze_snapshot(explain=args.explain)

        if args.json:
            print(json.dumps(result, indent=2, default=str))
        else:
            _print_snapshot(result)

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        log.exception("Snapshot failed")
        return 1


def _cmd_live(args: argparse.Namespace) -> int:
    """Run live streaming analysis."""
    try:
        from crypto_agent.agent import Agent

        config = load_config()
        config.symbol = args.symbol

        agent = Agent(config)
        asyncio.run(agent.run_live())
        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        log.exception("Live mode failed")
        return 1


def _cmd_backtest(args: argparse.Namespace) -> int:
    """Run historical backtest."""
    try:
        import numpy as np
        from crypto_agent.backtest import Backtester
        from crypto_agent.config import BacktestConfig
        from crypto_agent.market_data import fetch_binance_klines
        from crypto_agent.features import compute_features

        config = BacktestConfig(
            start_date=args.start,
            end_date=args.end,
            initial_capital=args.capital,
        )

        # Fetch historical data
        print(f"Fetching data for {args.symbol}…")
        candles_1h = fetch_binance_klines(args.symbol, "1h", 1000)
        closes = np.array([c.close for c in candles_1h])

        # Generate simple signals (moving average crossover as baseline)
        sma50 = np.convolve(closes, np.ones(50) / 50, mode="same")
        sma200 = np.convolve(closes, np.ones(200) / 200, mode="same")

        signals = np.zeros((len(closes), 3))
        for i in range(200, len(closes)):
            if sma50[i] > sma200[i] and closes[i] > sma50[i]:
                signals[i, 0] = 0.55  # BUY
                signals[i, 1] = 0.15
                signals[i, 2] = 0.30
            elif sma50[i] < sma200[i] and closes[i] < sma50[i]:
                signals[i, 0] = 0.15
                signals[i, 1] = 0.55  # SELL
                signals[i, 2] = 0.30
            else:
                signals[i, 2] = 0.60  # HOLD
                signals[i, 0] = 0.20
                signals[i, 1] = 0.20

        bt = Backtester(config)
        result = bt.run_from_signals(closes, signals)

        print(f"\nBacktest Results for {args.symbol}")
        print(f"Period: {args.start} to {args.end}")
        print(f"Initial Capital: ${args.capital:,.2f}")
        print(f"Final Return: {result.total_return_pct:.2f}%")
        print(f"Sharpe Ratio: {result.sharpe_ratio:.3f}")
        print(f"Max Drawdown: {result.max_drawdown_pct:.2f}%")
        print(f"Win Rate: {result.win_rate:.1%}")
        print(f"Total Trades: {result.num_trades}")
        print(f"Profit Factor: {result.profit_factor:.3f}")

        if result.trade_history:
            print(f"\nRecent Trades (last 5):")
            for trade in result.trade_history[-5:]:
                print(f"  {trade.side.upper():5s} | "
                      f"entry={trade.entry_price:.2f} exit={trade.exit_price:.2f} | "
                      f"PnL={trade.pnl_pct:+.2f}% | {trade.reason}")

        if result.accuracy_by_regime:
            print(f"\nAccuracy by Regime:")
            for regime, acc in result.accuracy_by_regime.items():
                print(f"  {regime}: {acc:.1%}")

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        log.exception("Backtest failed")
        return 1


def _cmd_train(args: argparse.Namespace) -> int:
    """Train ML models."""
    return asyncio.run(_async_train(args))


async def _async_train(args: argparse.Namespace) -> int:
    """Async training implementation using proper feature pipeline."""
    try:
        from crypto_agent.models.trainer import Trainer
        from crypto_agent.market_data import fetch_all_intervals
        from crypto_agent.features import compute_features
        import numpy as np
        import pandas as pd

        config = load_config()
        config.symbol = args.symbol
        print(f"Training models for {config.symbol}…")

        # Fetch multi-interval candles (same as inference pipeline)
        intervals = config.intervals or ["1m", "5m", "15m", "1h", "4h", "1d"]
        candles_by_interval = await fetch_all_intervals(
            config.symbol, intervals, config.max_candles_per_interval
        )

        if not candles_by_interval:
            print("Failed to fetch candle data")
            return 1

        # Compute features using the real indicator pipeline (with PCA)
        feature_df = compute_features(
            candles_by_interval,
            base_interval=config.base_interval,
            n_pca_components=config.model.pca_components,
        )

        if feature_df.empty or len(feature_df) < 100:
            print(f"Not enough features for training: {len(feature_df)} rows")
            return 1

        # Align close prices to feature rows by matching index
        base_candles = candles_by_interval.get(config.base_interval, [])
        if not base_candles:
            print(f"No base interval ({config.base_interval}) candles")
            return 1

        close_series = pd.Series(
            [c.close for c in base_candles],
            index=pd.DatetimeIndex(
                [c.close_time for c in base_candles]
            ),
        )
        closes_aligned = close_series.reindex(feature_df.index).values
        features_2d = feature_df.values.astype(np.float32)

        # Dynamically set n_features to match actual pipeline output
        config.model.n_features = features_2d.shape[1]
        log.info("Feature matrix: %d samples × %d features", *features_2d.shape)

        # Train
        trainer = Trainer(config.model)
        results = trainer.train(
            features_2d, closes_aligned,
            n_splits=args.splits,
            prediction_horizon=config.prediction_horizon,
            prediction_threshold=config.prediction_threshold,
        )

        print(f"\nTraining Results:")
        lstm_accs = [r.accuracy for r in results["lstm"]]
        xgb_accs = [r.accuracy for r in results["xgb"]]
        if lstm_accs:
            print(f"LSTM: avg accuracy = {np.mean(lstm_accs):.3f}")
        if xgb_accs:
            print(f"XGBoost: avg accuracy = {np.mean(xgb_accs):.3f}")
        print(f"Models saved to config/models/")

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        log.exception("Training failed")
        return 1


def _cmd_status(args: argparse.Namespace) -> int:
    """Show model accuracy stats."""
    try:
        from crypto_agent.accuracy import AccuracyTracker

        tracker = AccuracyTracker()
        metrics = tracker.metrics()

        print("\nAccuracy Statistics")
        print(f"Total predictions: {metrics.total_predictions}")
        print(f"Overall accuracy: {metrics.overall_accuracy:.1%}")
        print(f"Brier score: {metrics.brier_score:.4f}")

        if metrics.per_class_accuracy:
            print(f"\nPer-Class Accuracy:")
            for cls, acc in metrics.per_class_accuracy.items():
                print(f"  {cls}: {acc:.1%}")

        if metrics.accuracy_by_regime:
            print(f"\nAccuracy by Regime:")
            for regime, acc in metrics.accuracy_by_regime.items():
                print(f"  {regime}: {acc:.1%}")

        if metrics.confusion_matrix:
            print(f"\nConfusion Matrix:")
            print(f"{'':>8} {'BUY':>8} {'SELL':>8} {'HOLD':>8}")
            for actual, row in metrics.confusion_matrix.items():
                print(f"{actual:>8} {row['BUY']:>8} {row['SELL']:>8} {row['HOLD']:>8}")

        # Show recent predictions
        recent = tracker.recent(5)
        if recent:
            print(f"\nRecent Predictions:")
            for r in recent:
                actual = r.actual_action or "pending"
                ret = f"{r.actual_return:+.2%}" if r.actual_return is not None else "?"
                print(f"  {r.timestamp} | predicted={r.predicted_action:5s} "
                      f"conf={r.confidence:.2f} | actual={actual:5s} ({ret})")

        return 0

    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# Loop
# ---------------------------------------------------------------------------


def _cmd_loop(args: argparse.Namespace) -> int:
    """Run autonomous prediction loop."""
    return asyncio.run(_async_loop(args))


async def _async_loop(args: argparse.Namespace) -> int:
    """Async loop implementation."""
    try:
        from crypto_agent.loop import AutoLoopAgent, LoopConfig

        config = load_config()
        config.symbol = args.symbol

        loop_config = LoopConfig()
        if args.interval:
            loop_config.interval_minutes = args.interval

        agent = AutoLoopAgent(config, loop_config)
        await agent.run(args.symbol)
        return 0

    except KeyboardInterrupt:
        print("\nLoop stopped by user.")
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        log.exception("Loop failed")
        return 1


# ---------------------------------------------------------------------------
# Human-readable output
# ---------------------------------------------------------------------------


def _print_snapshot(result: dict) -> None:
    """Pretty-print snapshot results."""
    pred = result.get("prediction", {})
    risk = result.get("risk", {})
    news = result.get("news", {})
    acc = result.get("accuracy", {})
    rec = result.get("recommendation", {})

    print(f"\n{'='*60}")
    print(f"  {result.get('symbol', 'UNKNOWN')} Analysis")
    print(f"  Generated: {result.get('generated_at', '?')}")
    print(f"  Price: ${result.get('price', 0):,.2f}")
    print(f"{'='*60}")

    if pred:
        print(f"\n  PREDICTION: {pred.get('action', '?')}  "
              f"(conf={pred.get('confidence', 0):.1%})")
        print(f"  Regime: {pred.get('regime', '?')}")
        probs = pred.get("probabilities", {})
        print(f"  Probs: BUY={probs.get('BUY', 0):.2f} "
              f"SELL={probs.get('SELL', 0):.2f} "
              f"HOLD={probs.get('HOLD', 0):.2f}")
    elif rec:
        print(f"\n  SIGNAL: {rec.get('action', '?')}  "
              f"(score={rec.get('score', 0):.1f}, "
              f"conf={rec.get('confidence', 0):.1%})")
        print(f"  Risk: {rec.get('risk', '?')}")

    if risk:
        print(f"\n  RISK")
        print(f"  Position size: {risk.get('position_size_pct', 0):.1f}%")
        print(f"  VaR (95%): {risk.get('var_95', 0):.4f}")
        print(f"  Kelly fraction: {risk.get('kelly_fraction', 0):.4f}")
        lev = risk.get("leverage", 1)
        if lev and lev > 1:
            print(f"  Leverage: {lev}x")
            liq = risk.get("liquidation_price")
            if liq:
                print(f"  Liquidation: ${liq:,.2f}")

    if news:
        print(f"\n  NEWS SENTIMENT: {news.get('sentiment', '?')} "
              f"({news.get('score', 0):.2f})")
        for item in news.get("headlines", [])[:3]:
            print(f"    [{item.get('source', '?')}] {item.get('title', '?')[:80]}")

    if acc:
        print(f"\n  ACCURACY (overall: {acc.get('overall_accuracy', 0):.1%})")
        per_class = acc.get("per_class_accuracy", {})
        if per_class:
            print(f"  BUY={per_class.get('BUY', 0):.1%} "
                  f"SELL={per_class.get('SELL', 0):.1%} "
                  f"HOLD={per_class.get('HOLD', 0):.1%}")

    if "indicators" in result:
        ind = result["indicators"]
        print(f"\n  INDICATORS (last)")
        print(f"  RSI: {ind.get('rsi', 0):.1f} | "
              f"MACD: {ind.get('macd_histogram', 0):.4f} | "
              f"ATR: {ind.get('atr', 0):.4f}")

    explanation = result.get("explanation")
    if explanation:
        print(f"\n  EXPLANATION:")
        for line in explanation.split("\n"):
            print(f"    {line}")

    print(f"\n  {result.get('disclaimer', '')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    raise SystemExit(main())
