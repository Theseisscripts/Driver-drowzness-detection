from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import logging


class RiskState(str, Enum):
    INITIALIZING = "INITIALIZING"
    NORMAL = "NORMAL"
    ATTENTION_WARNING = "ATTENTION_WARNING"
    DROWSINESS_WARNING = "DROWSINESS_WARNING"
    CRITICAL_WARNING = "CRITICAL_WARNING"
    FACE_NOT_DETECTED = "FACE_NOT_DETECTED"
    SENSOR_UNCERTAIN = "SENSOR_UNCERTAIN"
    SHUTTING_DOWN = "SHUTTING_DOWN"


@dataclass
class RiskInput:
    face_detected: bool
    eye_reliable: bool
    prolonged_closure: bool
    perclos_high: bool
    sustained_sideways: bool
    significant_head_deviation: bool


@dataclass
class RiskResult:
    state: RiskState
    reason: str
    alarm_state: RiskState


class TemporalRiskEngine:
    def __init__(self, face_missing_seconds: float = 1.0, logger: logging.Logger | None = None):
        self.state = RiskState.INITIALIZING
        self.face_missing_seconds = face_missing_seconds
        self.missing_since: float | None = None
        self._recovery_count = 0
        self.logger = logger or logging.getLogger(__name__)

    def update(self, sample: RiskInput, now: float) -> RiskResult:
        if not sample.face_detected:
            if self.missing_since is None:
                self.missing_since = now
            if now - self.missing_since >= self.face_missing_seconds:
                return self._transition(RiskState.FACE_NOT_DETECTED, "Face not detected; safety cannot be confirmed")
            return self._transition(RiskState.SENSOR_UNCERTAIN, "Face temporarily unavailable")
        self.missing_since = None
        if not sample.eye_reliable:
            if sample.sustained_sideways:
                return self._transition(RiskState.ATTENTION_WARNING, "Sustained sideways head rotation")
            return self._transition(RiskState.SENSOR_UNCERTAIN, "Eye landmarks unreliable; safety cannot be confirmed")
        if sample.prolonged_closure and (sample.sustained_sideways or sample.significant_head_deviation):
            return self._transition(RiskState.CRITICAL_WARNING, "Prolonged eye closure with significant head deviation")
        if sample.prolonged_closure or sample.perclos_high:
            return self._transition(RiskState.DROWSINESS_WARNING, "Prolonged eye closure or elevated PERCLOS-style measure")
        if sample.sustained_sideways:
            return self._transition(RiskState.ATTENTION_WARNING, "Sustained sideways head rotation")
        # One reliable safe sample does not immediately clear a warning.
        if self.state in {RiskState.ATTENTION_WARNING, RiskState.DROWSINESS_WARNING, RiskState.CRITICAL_WARNING}:
            self._recovery_count += 1
            if self._recovery_count < 3:
                return RiskResult(self.state, "Confirming recovery", self.state)
        self._recovery_count = 0
        return self._transition(RiskState.NORMAL, "Measurements within configured limits")

    def _transition(self, new_state: RiskState, reason: str) -> RiskResult:
        if new_state != self.state:
            self.logger.info("Risk state %s -> %s: %s", self.state.value, new_state.value, reason)
            self.state = new_state
            if new_state not in {RiskState.ATTENTION_WARNING, RiskState.DROWSINESS_WARNING, RiskState.CRITICAL_WARNING}:
                self._recovery_count = 0
        alarm = new_state if new_state in {RiskState.ATTENTION_WARNING, RiskState.DROWSINESS_WARNING, RiskState.CRITICAL_WARNING} else RiskState.NORMAL
        return RiskResult(new_state, reason, alarm)

    def shutdown(self) -> RiskResult:
        return self._transition(RiskState.SHUTTING_DOWN, "Application is shutting down")
