"""Background async task lifecycle management.

Manages long-running operations (snapshot, train, backtest, loop)
that run as asyncio.Tasks and can be polled for status/results.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

log = logging.getLogger(__name__)


@dataclass
class TaskInfo:
    """State of a single background task."""

    task_id: str
    status: str  # "running" | "completed" | "error"
    result: Any = None
    error: str | None = None
    task: asyncio.Task | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: datetime | None = None
    progress: str = ""


class TaskManager:
    """Create, poll, and clean up background tasks."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskInfo] = {}
        self._cleanup_interval = 300  # 5 min

    def create(
        self,
        task_id: str,
        coro: Callable[[], Any],
        progress: str = "starting…",
    ) -> TaskInfo:
        """Create a new background task and start running it."""
        info = TaskInfo(task_id=task_id, status="running", progress=progress)
        info.task = asyncio.create_task(self._run(task_id, coro))
        self._tasks[task_id] = info
        return info

    def get(self, task_id: str) -> TaskInfo | None:
        return self._tasks.get(task_id)

    def set_progress(self, task_id: str, msg: str) -> None:
        info = self._tasks.get(task_id)
        if info:
            info.progress = msg

    async def _run(self, task_id: str, coro: Callable[[], Any]) -> None:
        info = self._tasks.get(task_id)
        try:
            result = await coro()
            if info:
                info.status = "completed"
                info.result = result
                info.completed_at = datetime.now(timezone.utc)
        except asyncio.CancelledError:
            if info:
                info.status = "completed"
                info.result = {"cancelled": True}
                info.completed_at = datetime.now(timezone.utc)
        except Exception as exc:
            log.exception("Task %s failed", task_id)
            if info:
                info.status = "error"
                info.error = str(exc)
                info.completed_at = datetime.now(timezone.utc)

    def cancel(self, task_id: str) -> bool:
        info = self._tasks.get(task_id)
        if info and info.task and not info.task.done():
            info.task.cancel()
            return True
        return False

    def cleanup_stale(self) -> int:
        """Remove tasks older than 5 minutes (completed or error)."""
        now = datetime.now(timezone.utc)
        stale = [
            tid
            for tid, info in self._tasks.items()
            if info.status != "running"
            and info.completed_at
            and (now - info.completed_at).total_seconds() > self._cleanup_interval
        ]
        for tid in stale:
            del self._tasks[tid]
        return len(stale)
