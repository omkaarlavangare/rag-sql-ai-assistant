"""Small process-local admission and session lifecycle controls."""

import asyncio
import hmac
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


class SlidingWindowLimiter:
    """Thread-safe fixed-capacity rolling-window admission control."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = limit
        self.window_seconds = window_seconds
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def admit(self) -> bool:
        """Reserve one event if the current rolling window has capacity."""
        now = time.monotonic()
        with self._lock:
            while self._events and now - self._events[0] >= self.window_seconds:
                self._events.popleft()
            if len(self._events) >= self.limit:
                return False
            self._events.append(now)
            return True


class PasswordAttemptLimiter:
    """Throttle invalid demo-password submissions across all sessions."""

    def __init__(self, max_failures: int, window_seconds: float) -> None:
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self._failures: deque[float] = deque()
        self._lock = threading.Lock()

    def check(self, candidate: str, expected: str) -> str:
        """Return ``success``, ``failed`` or ``locked`` without storing credentials."""
        now = time.monotonic()
        with self._lock:
            while self._failures and now - self._failures[0] >= self.window_seconds:
                self._failures.popleft()
            if len(self._failures) >= self.max_failures:
                return "locked"
            if hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8")):
                return "success"
            self._failures.append(now)
            return "locked" if len(self._failures) >= self.max_failures else "failed"


@dataclass
class _SessionEntry:
    value: Any
    last_activity: float
    cleanup: Callable[[Any], None]
    busy: bool = False
    closing: bool = False


class SessionRegistry:
    """Bound active session resources and expire idle, non-busy sessions."""

    def __init__(self, max_sessions: int, idle_timeout_seconds: float) -> None:
        self.max_sessions = max_sessions
        self.idle_timeout_seconds = idle_timeout_seconds
        self._sessions: dict[str, _SessionEntry] = {}
        self._lock = threading.Lock()

    def register(
        self,
        session_id: str,
        value: Any,
        cleanup: Callable[[Any], None],
    ) -> bool:
        """Register a new session after releasing expired resources."""
        self.expire(cleanup)
        now = time.monotonic()
        with self._lock:
            if session_id in self._sessions:
                self._sessions[session_id].last_activity = now
                return True
            if len(self._sessions) >= self.max_sessions:
                return False
            self._sessions[session_id] = _SessionEntry(value, now, cleanup)
            return True

    def touch(self, session_id: str) -> bool:
        """Refresh activity for a registered session."""
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is None:
                return False
            entry.last_activity = time.monotonic()
            return True

    @contextmanager
    def operation(self, session_id: str) -> Iterator[bool]:
        """Admit one non-overlapping operation for a session."""
        with self._lock:
            entry = self._sessions.get(session_id)
            admitted = entry is not None and not entry.busy
            if admitted and entry is not None:
                entry.busy = True
                entry.last_activity = time.monotonic()
        try:
            yield admitted
        finally:
            cleanup: Callable[[Any], None] | None = None
            value: Any = None
            if admitted:
                with self._lock:
                    entry = self._sessions.get(session_id)
                    if entry is not None:
                        if entry.closing:
                            self._sessions.pop(session_id)
                            cleanup = entry.cleanup
                            value = entry.value
                        else:
                            entry.busy = False
                            entry.last_activity = time.monotonic()
                if cleanup is not None:
                    cleanup(value)

    def remove(self, session_id: str, cleanup: Callable[[Any], None]) -> None:
        """Remove and release one session."""
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is not None and entry.busy:
                entry.closing = True
                entry.last_activity = time.monotonic()
                return
            entry = self._sessions.pop(session_id, None)
        if entry is not None:
            cleanup(entry.value)

    def expire(self, cleanup: Callable[[Any], None]) -> int:
        """Release idle sessions that are not currently processing an operation."""
        now = time.monotonic()
        with self._lock:
            expired_ids = [
                session_id
                for session_id, entry in self._sessions.items()
                if not entry.busy and now - entry.last_activity >= self.idle_timeout_seconds
            ]
            expired = [self._sessions.pop(session_id) for session_id in expired_ids]
        for entry in expired:
            cleanup(entry.value)
        return len(expired)

    @property
    def active_count(self) -> int:
        """Return the number of registered sessions."""
        with self._lock:
            return len(self._sessions)


@contextmanager
def reserve_slot(semaphore: threading.BoundedSemaphore) -> Iterator[bool]:
    """Attempt a slot without queueing and always release a successful reservation."""
    acquired = semaphore.acquire(blocking=False)
    try:
        yield acquired
    finally:
        if acquired:
            semaphore.release()


async def run_bounded_thread(function: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Keep the caller's admission slot until a bounded worker actually finishes."""
    worker = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:  # noqa: BLE001 - preserve cancellation while checking worker completion.
                break
        if worker.done():
            try:
                worker.result()
            except Exception as error:  # noqa: BLE001 - log type only; cancellation remains primary.
                logger.warning(
                    "Background worker failed during cancellation type=%s",
                    type(error).__name__,
                )
        raise
