"""Watchdog timer monitoring stream activity, inference deadlines, and subprocess vitality."""

from __future__ import annotations

from collections.abc import Callable
import logging
import threading
import time
from typing import Optional


class Watchdog:
    """Detects thread hangs, frozen acquisition loops, and triggers recovery handlers."""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        check_interval_seconds: float = 1.0,
        on_timeout: Optional[Callable[[str, float], None]] = None,
        logger: Optional[logging.Logger] = None,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.check_interval_seconds = check_interval_seconds
        self.on_timeout = on_timeout
        self.logger = logger or logging.getLogger(__name__)

        self._heartbeats: dict[str, float] = {}
        self._lock = threading.Lock()
        self._running = threading.Event()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def feed(self, component: str) -> None:
        """Notifies watchdog that a subsystem has made forward progress."""
        with self._lock:
            self._heartbeats[component] = time.monotonic()

    def start(self) -> None:
        if self._running.is_set():
            return
        self._stop_event.clear()
        self._running.set()
        self._thread = threading.Thread(target=self._monitor_loop, name="SystemWatchdog", daemon=True)
        self._thread.start()
        self.logger.info("Watchdog started (timeout=%.1fs)", self.timeout_seconds)

    def stop(self) -> None:
        self._running.clear()
        self._stop_event.set()
        if self._thread and self._thread.is_alive() and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)
        self.logger.info("Watchdog stopped.")

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(self.check_interval_seconds):
            now = time.monotonic()
            expired = []
            with self._lock:
                for comp, last_time in self._heartbeats.items():
                    if now - last_time > self.timeout_seconds:
                        expired.append((comp, now - last_time))
                        self._heartbeats[comp] = now
            # Callbacks may feed or stop this watchdog, so never hold its lock.
            for comp, elapsed in expired:
                if self._stop_event.is_set():
                    return
                self.logger.error("Watchdog timeout: %s (%.1fs)", comp, elapsed)
                if self.on_timeout:
                    try:
                        self.on_timeout(comp, elapsed)
                    except Exception:
                        self.logger.exception("Watchdog recovery callback failed")
