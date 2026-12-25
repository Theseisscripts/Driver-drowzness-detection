import math
import pytest
from src.eye_drowsiness_detector import EyeDrowsinessDetector, eye_aspect_ratio


def synthetic_eye(width=10.0, height=4.0):
    return [(0, 0), (2, height / 2), (4, height / 2), (width, 0), (4, -height / 2), (2, -height / 2)]


def test_ear_calculation():
    points = synthetic_eye()
    assert eye_aspect_ratio(points, (0, 1, 2, 3, 4, 5)) == pytest.approx(0.4)


def test_invalid_indices_and_zero_denominator_are_safe():
    assert eye_aspect_ratio([(0, 0)], (0, 1, 2, 3, 4, 5)) is None
    points = [(0, 0)] * 6
    assert eye_aspect_ratio(points, (0, 1, 2, 3, 4, 5)) is None


def make_landmarks(ear):
    points = [(0.0, 0.0, 0.0) for _ in range(478)]
    for ids in ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380)):
        eye = synthetic_eye(width=10, height=ear * 20)
        for idx, point in zip(ids, eye):
            points[idx] = (point[0], point[1], 0.0)
    return points


def test_short_blink_does_not_trigger_prolonged_closure():
    detector = EyeDrowsinessDetector(ear_threshold=0.22, prolonged_seconds=1.2, smoothing_alpha=1)
    detector.update(make_landmarks(0.4), 0.0)
    result = detector.update(make_landmarks(0.1), 0.1)
    assert not result.prolonged_closure
    result = detector.update(make_landmarks(0.4), 0.25)
    assert result.closure_seconds == 0


def test_prolonged_closure_and_timer_reset():
    detector = EyeDrowsinessDetector(ear_threshold=0.22, prolonged_seconds=1.2, smoothing_alpha=1)
    detector.update(make_landmarks(0.1), 1.0)
    result = detector.update(make_landmarks(0.1), 2.25)
    assert result.prolonged_closure
    result = detector.update(make_landmarks(0.4), 2.3)
    assert result.closure_seconds == 0
    assert not result.prolonged_closure


def test_perclos_window_expires_old_samples():
    detector = EyeDrowsinessDetector(ear_threshold=0.22, perclos_window=2, smoothing_alpha=1)
    detector.update(make_landmarks(0.1), 0.0)
    detector.update(make_landmarks(0.4), 0.5)
    detector.update(make_landmarks(0.4), 3.0)
    assert detector.samples
    assert all(t >= 1.0 for t, _ in detector.samples)
