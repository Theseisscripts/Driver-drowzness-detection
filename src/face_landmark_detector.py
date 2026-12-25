from __future__ import annotations

from pathlib import Path
import cv2


class ModelAssetError(RuntimeError):
    pass


class FaceLandmarkDetector:
    """Synchronous MediaPipe Tasks Face Landmarker wrapper (VIDEO mode)."""

    def __init__(self, model_path: str, detection_confidence: float = 0.5,
                 presence_confidence: float = 0.5, tracking_confidence: float = 0.5):
        self.model_path = Path(model_path)
        self.confidence = (detection_confidence, presence_confidence, tracking_confidence)
        self.landmarker = None
        self._last_timestamp = -1

    def open(self) -> None:
        if not self.model_path.is_file():
            raise ModelAssetError(
                f"MediaPipe model not found: {self.model_path}. Download the official face_landmarker.task asset; see models/README.md."
            )
        try:
            import mediapipe as mp
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(self.model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=self.confidence[0],
                min_face_presence_confidence=self.confidence[1],
                min_tracking_confidence=self.confidence[2],
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            self.landmarker = vision.FaceLandmarker.create_from_options(options)
        except Exception as exc:
            raise RuntimeError(f"Could not initialize MediaPipe Face Landmarker: {exc}") from exc

    def detect(self, bgr_frame, timestamp_ms: int):
        if self.landmarker is None:
            raise RuntimeError("Face landmark detector has not been opened")
        timestamp_ms = max(int(timestamp_ms), self._last_timestamp + 1)
        self._last_timestamp = timestamp_ms
        import mediapipe as mp
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        if not result.face_landmarks:
            return None
        height, width = bgr_frame.shape[:2]
        points = result.face_landmarks[0]
        return [(p.x * width, p.y * height, p.z * width) for p in points]

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
