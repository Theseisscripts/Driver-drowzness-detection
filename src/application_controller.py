from __future__ import annotations

import logging
import time
import cv2

from .alarm_controller import AlarmController
from .camera_manager import CameraManager
from .configuration_manager import AppConfig
from .dashboard_renderer import DashboardRenderer
from .eye_drowsiness_detector import EyeDrowsinessDetector
from .face_landmark_detector import FaceLandmarkDetector
from .head_pose_detector import HeadPoseDetector, HeadPose
from .temporal_risk_engine import RiskInput, RiskState, TemporalRiskEngine


class ApplicationController:
    def __init__(self, config: AppConfig, video_path: str | None = None):
        self.config = config
        self.logger = logging.getLogger("DriverGuard")
        self.camera = CameraManager(config.camera_index, config.camera_width, config.camera_height, video_path)
        self.face = FaceLandmarkDetector(config.model_path, config.face_detection_confidence,
                                         config.face_presence_confidence, config.tracking_confidence)
        self.eyes = EyeDrowsinessDetector(config.ear_threshold, config.eye_closure_seconds,
                                          config.perclos_window_seconds, config.perclos_threshold,
                                          config.smoothing_alpha)
        self.pose_detector = HeadPoseDetector(config.yaw_threshold_degrees, config.pitch_threshold_degrees,
                                              config.sideways_seconds, config.smoothing_alpha)
        self.risk = TemporalRiskEngine(config.face_missing_seconds, self.logger)
        self.alarm = AlarmController(config.alarm_attention_frequency, config.alarm_drowsy_frequency,
                                     config.alarm_critical_frequency, config.alarm_short_ms,
                                     config.alarm_pause_ms, config.alarm_long_ms, self.logger)
        self.dashboard = DashboardRenderer()
        self.paused = False
        self._running = False

    def run(self) -> None:
        self._running = True
        previous = time.monotonic()
        fps = 0.0
        try:
            self.face.open()
            self.camera.open()
            self.alarm.start()
            while self._running:
                ok, frame = self.camera.read()
                if not ok:
                    self.logger.error("Camera/video frame read failed; stopping to avoid stale display")
                    break
                now = time.monotonic()
                instant_fps = 1.0 / max(now - previous, 1e-6)
                fps = instant_fps if fps == 0 else 0.15 * instant_fps + 0.85 * fps
                previous = now
                landmarks = None
                eye_metrics = None
                pose = HeadPose(None, None, None, False)
                face_detected = False
                reason = "Detection paused" if self.paused else "Initializing"
                if not self.paused:
                    timestamp_ms = int(now * 1000)
                    landmarks = self.face.detect(frame, timestamp_ms)
                    face_detected = landmarks is not None
                    if face_detected:
                        eye_metrics = self.eyes.update(landmarks, now)
                        pose = self.pose_detector.estimate(landmarks, frame.shape)
                        sideways, _ = self.pose_detector.update_distraction(pose, now)
                        perclos_high = eye_metrics.perclos is not None and eye_metrics.perclos >= self.config.perclos_threshold
                        result = self.risk.update(RiskInput(
                            face_detected=True,
                            eye_reliable=eye_metrics.reliable,
                            prolonged_closure=eye_metrics.closure_seconds >= self.config.eye_closure_seconds,
                            perclos_high=perclos_high,
                            sustained_sideways=sideways,
                            significant_head_deviation=pose.valid and pose.yaw is not None and self.pose_detector.baseline_yaw is not None and abs(pose.yaw - self.pose_detector.baseline_yaw) >= self.config.yaw_threshold_degrees,
                        ), now)
                    else:
                        result = self.risk.update(RiskInput(False, False, False, False, False, False), now)
                    reason = result.reason
                    self.alarm.set_state(result.alarm_state)
                else:
                    result = type("PausedResult", (), {"state": self.risk.state, "reason": reason, "alarm_state": self.alarm.state})()
                    self.alarm.set_state(RiskState.NORMAL)
                rendered = self.dashboard.draw(frame, fps, face_detected, eye_metrics, pose, result.state,
                                               reason, self.alarm.state, landmarks)
                cv2.imshow("DriverGuard", rendered)
                key = cv2.waitKey(max(1, int(1000 / self.config.target_fps))) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    self.paused = not self.paused
                if key == ord("c") and pose.valid and self.pose_detector.calibrate(pose):
                    self.logger.info("Neutral head pose recalibrated")
        finally:
            self._running = False
            self.alarm.set_state(RiskState.NORMAL)
            self.alarm.close()
            self.camera.release()
            self.face.close()
            cv2.destroyAllWindows()
            self.risk.shutdown()

    def stop(self) -> None:
        self._running = False
