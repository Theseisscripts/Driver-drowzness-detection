from __future__ import annotations
import cv2
from .temporal_risk_engine import RiskState

COLORS = {
    RiskState.NORMAL: (60, 190, 60),
    RiskState.ATTENTION_WARNING: (0, 180, 255),
    RiskState.DROWSINESS_WARNING: (0, 80, 255),
    RiskState.CRITICAL_WARNING: (0, 0, 255),
    RiskState.FACE_NOT_DETECTED: (180, 80, 180),
    RiskState.SENSOR_UNCERTAIN: (0, 200, 220),
    RiskState.INITIALIZING: (220, 220, 220),
    RiskState.SHUTTING_DOWN: (120, 120, 120),
}


class DashboardRenderer:
    def draw(self, frame, fps: float, face_detected: bool, eye_metrics, pose, state: RiskState,
             reason: str, alarm_state: RiskState, landmarks=None):
        output = cv2.flip(frame, 1)
        color = COLORS.get(state, (255, 255, 255))
        lines = [
            f"DriverGuard | FPS: {fps:.1f}",
            f"Face: {'DETECTED' if face_detected else 'NOT DETECTED'}",
            f"EAR L/R: {self._fmt(eye_metrics.left_ear)} / {self._fmt(eye_metrics.right_ear)}" if eye_metrics else "EAR L/R: N/A / N/A",
            f"Eye closure: {eye_metrics.closure_seconds:.2f}s" if eye_metrics else "Eye closure: N/A",
            f"PERCLOS-style: {self._fmt(eye_metrics.perclos)}" if eye_metrics else "PERCLOS-style: N/A",
            f"Yaw/Pitch/Roll: {self._fmt(pose.yaw)} / {self._fmt(pose.pitch)} / {self._fmt(pose.roll)}",
            f"STATE: {state.value}", f"Reason: {reason[:65]}", f"Alarm: {alarm_state.value}",
            "Q/Esc: quit | P: pause | C: calibrate forward pose",
        ]
        cv2.rectangle(output, (0, 0), (output.shape[1], min(245, 27 * len(lines) + 8)), (20, 20, 20), -1)
        for index, line in enumerate(lines):
            cv2.putText(output, line, (10, 22 + index * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                        color if index == 6 else (235, 235, 235), 1, cv2.LINE_AA)
        if landmarks:
            height, width = frame.shape[:2]
            for idx in (33, 133, 362, 263, 1, 152, 61, 291):
                if idx < len(landmarks):
                    x, y = int(landmarks[idx][0]), int(landmarks[idx][1])
                    cv2.circle(output, (width - x, y), 3, (255, 180, 0), -1)
        return output

    @staticmethod
    def _fmt(value):
        return "N/A" if value is None else f"{value:.3f}"
