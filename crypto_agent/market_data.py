from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BINANCE_BASE_URL = "https://api.binance.com"


@dataclass(frozen=True)
class Candle:
    open_time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    close_time: datetime


def fetch_binance_klines(symbol: str, interval: str = "1h", limit: int = 240) -> list[Candle]:
    """Fetch OHLCV candles from Binance public market data."""
    if limit < 50:
        raise ValueError("limit must be at least 50 so indicators have enough history")
    if limit > 1000:
        raise ValueError("Binance supports a maximum limit of 1000 candles")

    params = urlencode({"symbol": symbol.upper(), "interval": interval, "limit": limit})
    url = f"{BINANCE_BASE_URL}/api/v3/klines?{params}"
    request = Request(url, headers={"User-Agent": "crypto-news-agent/0.1"})

    with urlopen(request, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))

    if isinstance(payload, dict) and "msg" in payload:
        raise RuntimeError(f"Binance error: {payload['msg']}")

    return [_parse_kline(row) for row in payload]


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
