from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    target_fps: int = 20
    ear_threshold: float = 0.22
    eye_closure_seconds: float = 1.2
    perclos_window_seconds: float = 60.0
    perclos_threshold: float = 0.30
    yaw_threshold_degrees: float = 25.0
    pitch_threshold_degrees: float = 35.0
    sideways_seconds: float = 1.5
    smoothing_alpha: float = 0.35
    neutral_yaw_tolerance: float = 10.0
    face_detection_confidence: float = 0.5
    face_presence_confidence: float = 0.5
    tracking_confidence: float = 0.5
    model_path: str = "models/face_landmarker.task"
    logging_level: str = "INFO"
    alarm_attention_frequency: int = 900
    alarm_drowsy_frequency: int = 1400
    alarm_critical_frequency: int = 1800
    alarm_short_ms: int = 180
    alarm_pause_ms: int = 160
    alarm_long_ms: int = 300
    face_missing_seconds: float = 1.0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AppConfig":
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Unknown configuration key(s): {', '.join(sorted(unknown))}")
        config = cls(**data)
        config.validate()
        return config

    def validate(self) -> None:
        positive = {
            "camera_width": self.camera_width,
            "camera_height": self.camera_height,
            "target_fps": self.target_fps,
            "eye_closure_seconds": self.eye_closure_seconds,
            "perclos_window_seconds": self.perclos_window_seconds,
            "sideways_seconds": self.sideways_seconds,
            "face_missing_seconds": self.face_missing_seconds,
        }
        for key, value in positive.items():
            if value <= 0:
                raise ValueError(f"{key} must be greater than zero")
        if self.camera_index < 0:
            raise ValueError("camera_index cannot be negative")
        if not 0.05 <= self.ear_threshold <= 0.6:
            raise ValueError("ear_threshold must be between 0.05 and 0.6")
        if not 0.0 < self.perclos_threshold <= 1.0:
            raise ValueError("perclos_threshold must be in (0, 1]")
        if not 5 <= self.yaw_threshold_degrees <= 80:
            raise ValueError("yaw_threshold_degrees must be between 5 and 80")
        if not 5 <= self.pitch_threshold_degrees <= 80:
            raise ValueError("pitch_threshold_degrees must be between 5 and 80")
        if not 0.01 <= self.smoothing_alpha <= 1.0:
            raise ValueError("smoothing_alpha must be between 0.01 and 1")
        for key in ("face_detection_confidence", "face_presence_confidence", "tracking_confidence"):
            if not 0.0 <= getattr(self, key) <= 1.0:
                raise ValueError(f"{key} must be between 0 and 1")
        for key in ("alarm_attention_frequency", "alarm_drowsy_frequency", "alarm_critical_frequency"):
            if not 37 <= getattr(self, key) <= 32767:
                raise ValueError(f"{key} must be between 37 and 32767 Hz")
        for key in ("alarm_short_ms", "alarm_pause_ms", "alarm_long_ms"):
            if not 1 <= getattr(self, key) <= 5000:
                raise ValueError(f"{key} must be between 1 and 5000 ms")
        if self.logging_level.upper() not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("logging_level must be DEBUG, INFO, WARNING, ERROR, or CRITICAL")


def load_config(path: str | Path = "config.json") -> AppConfig:
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {config_path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a JSON object")
    return AppConfig.from_dict(raw)
