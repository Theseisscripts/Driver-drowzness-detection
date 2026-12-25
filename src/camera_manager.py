from __future__ import annotations

import cv2


class CameraError(RuntimeError):
    pass


class CameraManager:
    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480, video_path: str | None = None):
        self.source = video_path if video_path is not None else camera_index
        self.width = width
        self.height = height
        self.capture = None

    def open(self) -> None:
        self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            self.release()
            raise CameraError(f"Could not open video source {self.source}. Check camera permissions, connection, or whether another app is using it.")
        if isinstance(self.source, int):
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self):
        if self.capture is None:
            raise CameraError("Camera has not been opened")
        ok, frame = self.capture.read()
        if not ok or frame is None or getattr(frame, "size", 0) == 0:
            return False, None
        return True, frame

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
