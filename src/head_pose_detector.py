from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

# Landmark indices correspond to nose tip, chin, eye corners, and mouth corners.
POSE_INDICES = (1, 152, 33, 263, 61, 291)
# Approximate generic 3D reference face points; yaw is relative and must be calibrated.
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0), (0.0, -63.6, -12.5), (-43.3, 32.7, -26.0),
    (43.3, 32.7, -26.0), (-28.9, -28.9, -24.1), (28.9, -28.9, -24.1)
], dtype=np.float64)


@dataclass
class HeadPose:
    yaw: float | None
    pitch: float | None
    roll: float | None
    valid: bool


class HeadPoseDetector:
    def __init__(self, yaw_threshold: float = 25.0, pitch_threshold: float = 35.0,
                 sustained_seconds: float = 1.5, smoothing_alpha: float = 0.35):
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold
        self.sustained_seconds = sustained_seconds
        self.alpha = smoothing_alpha
        self.baseline_yaw: float | None = None
        self.baseline_pitch: float | None = None
        self._yaw: float | None = None
        self._pitch: float | None = None
        self._roll: float | None = None
        self.sideways_since: float | None = None

    def estimate(self, landmarks, frame_shape) -> HeadPose:
        if landmarks is None or len(landmarks) <= max(POSE_INDICES):
            return HeadPose(None, None, None, False)
        height, width = frame_shape[:2]
        image_points = np.asarray([[landmarks[i][0], landmarks[i][1]] for i in POSE_INDICES], dtype=np.float64)
        if not np.isfinite(image_points).all():
            return HeadPose(None, None, None, False)
        focal = float(width)
        camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)
        distortion = np.zeros((4, 1), dtype=np.float64)
        try:
            success, rotation_vector, _ = cv2.solvePnP(MODEL_POINTS, image_points, camera, distortion, flags=cv2.SOLVEPNP_ITERATIVE)
            if not success:
                return HeadPose(None, None, None, False)
            rotation, _ = cv2.Rodrigues(rotation_vector)
            angles = cv2.RQDecomp3x3(rotation)[0]
            pitch, yaw, roll = (float(v) for v in angles)
            if not np.isfinite([pitch, yaw, roll]).all():
                return HeadPose(None, None, None, False)
            self._yaw = yaw if self._yaw is None else self.alpha * yaw + (1 - self.alpha) * self._yaw
            self._pitch = pitch if self._pitch is None else self.alpha * pitch + (1 - self.alpha) * self._pitch
            self._roll = roll if self._roll is None else self.alpha * roll + (1 - self.alpha) * self._roll
            return HeadPose(self._yaw, self._pitch, self._roll, True)
        except (cv2.error, ValueError, TypeError):
            return HeadPose(None, None, None, False)

    def calibrate(self, pose: HeadPose) -> bool:
        if not pose.valid or pose.yaw is None or pose.pitch is None:
            return False
        self.baseline_yaw = pose.yaw
        self.baseline_pitch = pose.pitch
        self.sideways_since = None
        return True

    def update_distraction(self, pose: HeadPose, now: float) -> tuple[bool, float]:
        if not pose.valid or pose.yaw is None:
            return False, 0.0
        if self.baseline_yaw is None:
            self.calibrate(pose)
            return False, 0.0
        delta = abs(pose.yaw - self.baseline_yaw)
        if delta >= self.yaw_threshold:
            if self.sideways_since is None:
                self.sideways_since = now
        elif delta <= max(0.0, self.yaw_threshold - 5.0):
            self.sideways_since = None
        duration = max(0.0, now - self.sideways_since) if self.sideways_since is not None else 0.0
        return duration >= self.sustained_seconds, duration
