"""Real-time WebSocket streaming from Binance.

Provides:
  - ``BinanceStream``: async WS client with auto-reconnect (exponential backoff)
  - ``CandleBuffer``: ring buffers per interval, auto-aggregates 1m→higher TFs

Usage:
    async def on_candle(candle: Candle) -> None:
        print(f"New 1m candle: {candle.close}")

    stream = BinanceStream("BTCUSDT", on_candle)
    await stream.run()
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import websockets

from crypto_agent.exceptions import WebSocketDisconnectedError
from crypto_agent.market_data import Candle

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Interval definitions
# ---------------------------------------------------------------------------

BINANCE_INTERVAL_MAP: dict[str, str] = {
    "1m": "1m",
    "3m": "3m",
    "5m": "5m",
    "10m": "10m",
    "15m": "15m",
    "30m": "30m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
}

INTERVAL_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "10m": 10,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}

WS_BASE_URL = "wss://stream.binance.com:9443/ws"
WS_FUTURES_URL = "wss://fstream.binance.com/ws"

# ---------------------------------------------------------------------------
# CandleBuffer — multi-interval aggregation
# ---------------------------------------------------------------------------


@dataclass
class CandleBuffer:
    """Ring buffers per interval. Auto-aggregates 1m→higher TFs.

    Maintains last ``maxlen`` complete candles per interval.
    On receiving a new 1m candle, returns dict of newly-completed
    higher-interval candles.
    """

    maxlen: int = 500
    _buffers: dict[str, deque[Candle]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for interval in INTERVAL_MINUTES:
            self._buffers[interval] = deque(maxlen=self.maxlen)

    @property
    def latest_1m(self) -> Candle | None:
        """Most recent 1m candle, if any."""
        buf = self._buffers.get("1m")
        return buf[-1] if buf else None

    def get_buffer(self, interval: str) -> list[Candle]:
        """Get all candles for an interval as a list (newest last)."""
        return list(self._buffers.get(interval, []))

    def on_1m_candle(self, candle: Candle) -> dict[str, Candle]:
        """Push a 1m candle. Returns newly-completed higher-TF candles.

        Returns dict like ``{"5m": aggregated_candle, ...}`` for each
        interval that just completed.
        """
        buf = self._buffers["1m"]
        buf.append(candle)

        completed: dict[str, Candle] = {}

        for interval, minutes in INTERVAL_MINUTES.items():
            if interval == "1m":
                continue
            interval_buf = self._buffers[interval]

            # Check if we have enough 1m candles to form a new higher-TF candle
            needed = minutes
            if len(buf) < needed:
                continue

            # Only aggregate if this 1m candle completes the window
            # A window completes when len(buf) % minutes == 0
            n_1m = len(buf)
            if n_1m % needed != 0:
                continue

            # Aggregate the last `needed` 1m candles
            window = list(buf)[-needed:]
            aggregated = self._aggregate(window)
            interval_buf.append(aggregated)
            completed[interval] = aggregated

        return completed

    def on_completed_candle(self, candle: Candle, interval: str) -> None:
        """Directly push an already-complete candle for any interval.

        Used when loading historical data (not from 1m aggregation).
        """
        if interval in self._buffers:
            self._buffers[interval].append(candle)

    @staticmethod
    def _aggregate(window: list[Candle]) -> Candle:
        """Aggregate a list of 1m candles into one higher-TF candle."""
        open_time = window[0].open_time
        close_time = window[-1].close_time
        open_p = window[0].open
        close = window[-1].close
        high = max(c.high for c in window)
        low = min(c.low for c in window)
        volume = sum(c.volume for c in window)
        return Candle(
            open_time=open_time,
            open=open_p,
            high=high,
            low=low,
            close=close,
            volume=volume,
            close_time=close_time,
        )


# ---------------------------------------------------------------------------
# BinanceStream — async WebSocket client
# ---------------------------------------------------------------------------


class BinanceStream:
    """Async WebSocket stream for Binance klines.

    Args:
        symbol: Trading pair (e.g., "BTCUSDT").
        on_candle: Async callback receiving each completed 1m candle.
        interval: Candle interval for the WS stream (default "1m").
        max_retries: Max reconnection attempts (0 = forever).
    """

    def __init__(
        self,
        symbol: str,
        on_candle: Callable[[Candle], Coroutine[Any, Any, None]],
        interval: str = "1m",
        max_retries: int = 0,
        use_futures: bool = False,
    ) -> None:
        self.symbol = symbol.upper()
        self.on_candle = on_candle
        self.interval = interval
        self.max_retries = max_retries
        self.use_futures = use_futures
        self._ws: websockets.WebSocketClientProtocol | None = None
        self._running = False

    def _stream_name(self) -> str:
        """Binance stream name format: btcusdt@kline_1m."""
        return f"{self.symbol.lower()}@kline_{self.interval}"

    def _parse_kline_message(self, data: dict[str, object]) -> Candle | None:
        """Parse a kline WebSocket message into a Candle.

        Returns None if the kline is not yet closed.
        """
        kline: dict[str, object] | None = data.get("k")  # type: ignore[type-arg]
        if not kline:
            return None

        is_final = kline.get("x", False)
        if not is_final:
            return None  # only process completed candles

        try:
            return Candle(
                open_time=datetime.fromtimestamp(
                    int(kline["t"]) / 1000, tz=timezone.utc
                ),
                open=float(kline["o"]),
                high=float(kline["h"]),
                low=float(kline["l"]),
                close=float(kline["c"]),
                volume=float(kline["v"]),
                close_time=datetime.fromtimestamp(
                    int(kline["T"]) / 1000, tz=timezone.utc
                ),
            )
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("Failed to parse kline: %s", exc)
            return None

    async def connect(self) -> None:
        """Connect to Binance WebSocket and listen for klines.

        Auto-reconnects with exponential backoff on disconnect.
        """
        base = WS_FUTURES_URL if self.use_futures else WS_BASE_URL
        url = f"{base}/{self._stream_name()}"
        retry_count = 0
        backoff = 1.0
        self._running = True

        while self._running:
            try:
                log.info("Connecting to %s", url)
                async with websockets.connect(
                    url,
                    ping_interval=30,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    self._ws = ws
                    retry_count = 0
                    backoff = 1.0
                    log.info("Connected to Binance WS: %s", self.symbol)

                    async for message in ws:
                        try:
                            data = json.loads(message)
                            candle = self._parse_kline_message(data)
                            if candle is not None:
                                await self.on_candle(candle)
                        except json.JSONDecodeError:
                            log.warning("Invalid WS message: %s", message[:100])
                        except Exception:
                            log.exception("Error in WS callback")

            except websockets.ConnectionClosed as exc:
                log.warning("WS connection closed: %s", exc)
            except OSError as exc:
                log.error("WS connection error: %s", exc)
            except Exception:
                log.exception("Unexpected WS error")

            if not self._running:
                break

            retry_count += 1
            if self.max_retries and retry_count > self.max_retries:
                raise WebSocketDisconnectedError(
                    f"Disconnected after {self.max_retries} retries"
                )

            jitter = 0.1 * (1 if retry_count == 0 else 2**retry_count)
            delay = min(backoff + jitter, 60.0)
            log.info("Reconnecting in %.1fs (attempt %d)…", delay, retry_count)
            await asyncio.sleep(delay)
            backoff = min(backoff * 2, 60.0)

    async def run(self) -> None:
        """Convenience: connect (blocks until stopped)."""
        await self.connect()

    async def stop(self) -> None:
        """Gracefully stop the stream."""
        self._running = False
        if self._ws:
            await self._ws.close()
            self._ws = None
