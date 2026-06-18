"""Shared utilities: logging, retry, time helpers."""

from __future__ import annotations

import functools
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import TypeVar

F = TypeVar("F", bound=Callable[..., object])


def setup_logging(level: str = "INFO") -> None:
    """Configure structured-ish logging to stderr."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
        force=True,
    )


def utc_now() -> datetime:
    """Current UTC datetime (without tzinfo for db compat; add tz as needed)."""
    return datetime.now(timezone.utc)


def utc_now_label() -> str:
    """ISO-8601 UTC timestamp string, second precision."""
    return utc_now().isoformat(timespec="seconds")


def retry(
    max_attempts: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> Callable[[F], F]:
    """Decorator: retry a function with exponential backoff.

    Args:
        max_attempts: Maximum number of attempts (including first).
        delay: Initial delay between retries in seconds.
        backoff: Multiplier applied to delay after each retry.
        exceptions: Tuple of exception types that trigger a retry.

    Usage:
        @retry(max_attempts=3, delay=1.0)
        def fetch_data(url: str) -> bytes:
            ...
    """
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: object, **kwargs: object) -> object:
            last_exc: Exception | None = None
            current_delay = delay
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc
                    if attempt < max_attempts - 1:
                        logging.getLogger(func.__module__).warning(
                            "%s attempt %d/%d failed: %s. Retrying in %.1fs…",
                            func.__name__,
                            attempt + 1,
                            max_attempts,
                            exc,
                            current_delay,
                        )
                        time.sleep(current_delay)
                        current_delay *= backoff
            msg = f"{func.__name__} failed after {max_attempts} attempts"
            raise RuntimeError(msg) from last_exc
        return wrapper  # type: ignore[return-value]
    return decorator
