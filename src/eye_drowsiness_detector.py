from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence
import numpy as np

# MediaPipe Face Mesh/Face Landmarker landmark mappings for the eye contours.
LEFT_EYE = (33, 160, 158, 133, 153, 144)
RIGHT_EYE = (362, 385, 387, 263, 373, 380)


def eye_aspect_ratio(points: Sequence[Sequence[float]], indices: Sequence[int]) -> float | None:
    try:
        if len(indices) != 6 or len(points) <= max(indices):
            return None
        p = np.asarray([points[i][:2] for i in indices], dtype=float)
        if p.shape != (6, 2) or not np.isfinite(p).all():
            return None
        vertical_1 = np.linalg.norm(p[1] - p[5])
        vertical_2 = np.linalg.norm(p[2] - p[4])
        horizontal = np.linalg.norm(p[0] - p[3])
        if horizontal <= 1e-6:
            return None
        value = (vertical_1 + vertical_2) / (2.0 * horizontal)
        return float(value) if math.isfinite(value) else None
    except (IndexError, TypeError, ValueError):
        return None


@dataclass
class EyeMetrics:
    left_ear: float | None
    right_ear: float | None
    ear: float | None
    closure_seconds: float
    perclos: float | None
    closed: bool | None
    reliable: bool
    prolonged_closure: bool


class EyeDrowsinessDetector:
    def __init__(self, ear_threshold: float = 0.22, prolonged_seconds: float = 1.2,
                 perclos_window: float = 60.0, perclos_threshold: float = 0.30,
                 smoothing_alpha: float = 0.35):
        if not 0 < smoothing_alpha <= 1:
            raise ValueError("smoothing_alpha must be in (0, 1]")
        self.threshold = ear_threshold
        self.prolonged_seconds = prolonged_seconds
        self.perclos_window = perclos_window
        self.perclos_threshold = perclos_threshold
        self.alpha = smoothing_alpha
        self.smoothed_ear: float | None = None
        self.closed_since: float | None = None
        self.samples: deque[tuple[float, bool]] = deque()
        self._last_time: float | None = None

    def update(self, landmarks, now: float) -> EyeMetrics:
        left = eye_aspect_ratio(landmarks, LEFT_EYE) if landmarks is not None else None
        right = eye_aspect_ratio(landmarks, RIGHT_EYE) if landmarks is not None else None
        valid = [x for x in (left, right) if x is not None and 0.0 <= x <= 1.0]
        reliable = len(valid) == 2
        ear = float(sum(valid) / len(valid)) if reliable else None
        if ear is not None:
            self.smoothed_ear = ear if self.smoothed_ear is None else self.alpha * ear + (1 - self.alpha) * self.smoothed_ear
            closed = self.smoothed_ear < self.threshold
        else:
            closed = None
        # Unknown observations do not count as open eyes or as closed-eye evidence.
        if closed is True:
            if self.closed_since is None:
                self.closed_since = now
        elif closed is False:
            self.closed_since = None
        closure_duration = max(0.0, now - self.closed_since) if self.closed_since is not None else 0.0
        if closed is not None:
            if self._last_time is not None and now >= self._last_time:
                self.samples.append((now, bool(closed)))
            else:
                self.samples.append((now, bool(closed)))
            self._last_time = now
        cutoff = now - self.perclos_window
        while self.samples and self.samples[0][0] < cutoff:
            self.samples.popleft()
        perclos = (sum(1 for _, value in self.samples if value) / len(self.samples)) if self.samples else None
        return EyeMetrics(left, right, ear, closure_duration, perclos, closed, reliable,
                          closure_duration >= self.prolonged_seconds or (perclos is not None and len(self.samples) >= 10 and perclos >= self.perclos_threshold))

    def reset(self) -> None:
        self.smoothed_ear = None
        self.closed_since = None
        self.samples.clear()
        self._last_time = None
