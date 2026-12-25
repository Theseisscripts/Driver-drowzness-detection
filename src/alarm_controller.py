from __future__ import annotations

import logging
import threading
from .temporal_risk_engine import RiskState


class AlarmController:
    """One managed worker; on non-Windows systems the alarm safely degrades to silent mode."""
    def __init__(self, attention_frequency: int = 900, drowsy_frequency: int = 1400,
                 critical_frequency: int = 1800, short_ms: int = 180, pause_ms: int = 160,
                 long_ms: int = 300, logger: logging.Logger | None = None, beep_fn=None):
        self.frequencies = {
            RiskState.ATTENTION_WARNING: attention_frequency,
            RiskState.DROWSINESS_WARNING: drowsy_frequency,
            RiskState.CRITICAL_WARNING: critical_frequency,
        }
        self.short_ms, self.pause_ms, self.long_ms = short_ms, pause_ms, long_ms
        self.logger = logger or logging.getLogger(__name__)
        self._beep_fn = beep_fn
        self._state = RiskState.NORMAL
        self._condition = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self._error_reported = False

    @property
    def state(self):
        with self._condition:
            return self._state

    def start(self) -> None:
        with self._condition:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(target=self._worker, name="DriverGuardAlarm", daemon=True)
            self._thread.start()

    def set_state(self, state: RiskState) -> None:
        if state not in self.frequencies:
            state = RiskState.NORMAL
        with self._condition:
            self._state = state
            self._condition.notify_all()

    def _beep(self, frequency: int, duration: int) -> None:
        if self._beep_fn is not None:
            self._beep_fn(frequency, duration)
            return
        try:
            import winsound
            winsound.Beep(frequency, duration)
        except Exception as exc:
            if not self._error_reported:
                self.logger.warning("Windows beep unavailable; alarm is silent: %s", exc)
                self._error_reported = True

    def _wait_interruptibly(self, seconds: float, expected: RiskState) -> bool:
        with self._condition:
            self._condition.wait_for(lambda: self._stop or self._state != expected, timeout=seconds)
            return self._stop or self._state != expected

    def _worker(self) -> None:
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._stop or self._state != RiskState.NORMAL)
                if self._stop:
                    return
                state = self._state
            frequency = self.frequencies[state]
            try:
                if state == RiskState.ATTENTION_WARNING:
                    self._beep(frequency, self.short_ms)
                    interrupted = self._wait_interruptibly(self.pause_ms / 1000, state)
                elif state == RiskState.DROWSINESS_WARNING:
                    self._beep(frequency, self.short_ms)
                    interrupted = self._wait_interruptibly(self.pause_ms / 1000, state)
                    if not interrupted:
                        self._beep(frequency, self.short_ms)
                        interrupted = self._wait_interruptibly(self.pause_ms / 1000, state)
                else:
                    self._beep(frequency, self.long_ms)
                    interrupted = self._wait_interruptibly(self.pause_ms / 2000, state)
            except Exception as exc:
                self.logger.warning("Alarm playback failed: %s", exc)
                interrupted = self._wait_interruptibly(0.5, state)
            if interrupted:
                continue

    def close(self, timeout: float = 2.0) -> None:
        with self._condition:
            self._stop = True
            self._state = RiskState.NORMAL
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                self.logger.warning("Alarm worker did not stop within %.1f seconds", timeout)
            self._thread = None
