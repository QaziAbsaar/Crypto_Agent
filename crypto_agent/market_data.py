from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import httpx

log = logging.getLogger(__name__)

BINANCE_BASE_URL = "https://api.binance.com"
BINANCE_FUTURES_URL = "https://fapi.binance.com"

def _base_url(use_futures: bool = False) -> str:
    return BINANCE_FUTURES_URL if use_futures else BINANCE_BASE_URL


def fetch_ticker_price(symbol: str, use_futures: bool = False) -> dict:
    """Fetch latest ticker price from Binance (spot or futures). Very lightweight."""
    base = _base_url(use_futures)
    path = "/fapi/v1/ticker/price" if use_futures else "/api/v3/ticker/price"
    params = urlencode({"symbol": symbol.upper()})
    url = f"{base}{path}?{params}"
    request = Request(url, headers={"User-Agent": "crypto-agent/0.2"})
    with urlopen(request, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _klines_url(use_futures: bool = False) -> str:
    """Return klines endpoint URL for spot or futures."""
    base = BINANCE_FUTURES_URL if use_futures else BINANCE_BASE_URL
    path = "/fapi/v1/klines" if use_futures else "/api/v3/klines"
    return f"{base}{path}"


@dataclass(frozen=True)
class Candle:
    open_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: datetime


def fetch_binance_klines(symbol: str, interval: str = "1h", limit: int = 240,
                        use_futures: bool = False) -> list[Candle]:
    """Fetch OHLCV candles from Binance public market data (synchronous)."""
    if limit < 50:
        raise ValueError("limit must be at least 50 so indicators have enough history")
    if limit > 1000:
        raise ValueError("Binance supports a maximum limit of 1000 candles")

    params = urlencode({"symbol": symbol.upper(), "interval": interval, "limit": limit})
    url = f"{_klines_url(use_futures)}?{params}"
    request = Request(url, headers={"User-Agent": "crypto-agent/0.2"})

    with urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if isinstance(payload, dict) and "msg" in payload:
        raise RuntimeError(f"Binance error: {payload['msg']}")

    return [_parse_kline(row) for row in payload]


async def fetch_klines_async(
    symbol: str,
    interval: str = "1h",
    limit: int = 240,
    client: httpx.AsyncClient | None = None,
    use_futures: bool = False,
) -> list[Candle]:
    """Fetch OHLCV candles from Binance (async).

    Reuses an optional httpx client for connection pooling.
    """
    if limit < 50:
        raise ValueError("limit must be at least 50")
    if limit > 1000:
        raise ValueError("Binance supports a maximum limit of 1000 candles")

    params: dict[str, Any] = {
        "symbol": symbol.upper(),
        "interval": interval,
        "limit": limit,
    }
    url = _klines_url(use_futures)

    if client:
        response = await client.get(url, params=params, timeout=20)
    else:
        async with httpx.AsyncClient(timeout=20)    as cl:
            response = await cl.get(url, params=params)

    response.raise_for_status()
    payload = response.json()

    if isinstance(payload, dict) and "msg" in payload:
        raise RuntimeError(f"Binance error: {payload['msg']}")

    return [_parse_kline(row) for row in payload]


async def fetch_klines_paginated(
    symbol: str,
    interval: str = "1m",
    total: int = 3000,
    client: httpx.AsyncClient | None = None,
    use_futures: bool = False,
) -> list[Candle]:
    """Fetch more than 1000 candles by paging backwards with ``endTime``.

    Binance caps each request at 1000 candles; this stitches consecutive
    pages together (oldest first) until ``total`` candles are collected
    or history runs out.
    """
    if total <= 1000:
        return await fetch_klines_async(symbol, interval, max(total, 50), client, use_futures)

    own_client = client is None
    cl = client or httpx.AsyncClient(timeout=30)
    url = _klines_url(use_futures)
    pages: list[list[Candle]] = []
    collected = 0
    end_time_ms: int | None = None

    try:
        while collected < total:
            limit = min(1000, total - collected)
            if limit < 50:
                limit = 50  # API floor used elsewhere; extra rows trimmed below
            params: dict[str, Any] = {
                "symbol": symbol.upper(),
                "interval": interval,
                "limit": limit,
            }
            if end_time_ms is not None:
                params["endTime"] = end_time_ms

            response = await cl.get(url, params=params, timeout=30)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict) and "msg" in payload:
                raise RuntimeError(f"Binance error: {payload['msg']}")

            page = [_parse_kline(row) for row in payload]
            if not page:
                break  # no more history
            pages.append(page)
            collected += len(page)
            # Next page ends just before the oldest candle we have
            end_time_ms = int(page[0].open_time.timestamp() * 1000) - 1
            if len(page) < limit:
                break  # history exhausted
    finally:
        if own_client:
            await cl.aclose()

    # Pages were fetched newest→oldest; flatten oldest-first and trim
    candles: list[Candle] = [c for page in reversed(pages) for c in page]
    return candles[-total:]


async def fetch_all_intervals(
    symbol: str,
    intervals: list[str],
    limit: int = 500,
    use_futures: bool = False,
) -> dict[str, list[Candle]]:
    """Fetch candles for multiple intervals concurrently.

    Returns dict mapping interval to candle list.
    """
    async with httpx.AsyncClient(timeout=30) as client:
        tasks = {
            interval: fetch_klines_async(symbol, interval, limit, client, use_futures)
            for interval in intervals
        }
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        candles_by_interval: dict[str, list[Candle]] = {}
        for interval, result in zip(tasks, results):
            if isinstance(result, Exception):
                log.error("Failed to fetch %s %s: %s", symbol, interval, result)
            else:
                candles_by_interval[interval] = result
        return candles_by_interval


def _parse_kline(row: Iterable[object]) -> Candle:
    values = list(row)
    return Candle(
        open_time=_from_millis(int(values[0])),
        open=float(values[1]),
        high=float(values[2]),
        low=float(values[3]),
        close=float(values[4]),
        volume=float(values[5]),
        close_time=_from_millis(int(values[6])),
    )


def _from_millis(value: int) -> datetime:
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
