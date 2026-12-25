from unittest.mock import patch
import pytest
from src.camera_manager import CameraManager, CameraError


class FakeCapture:
    def __init__(self, source): self.source, self.released = source, False
    def isOpened(self): return False
    def release(self): self.released = True


def test_camera_open_failure_is_actionable():
    fake = FakeCapture(0)
    with patch('src.camera_manager.cv2.VideoCapture', return_value=fake):
        camera = CameraManager()
        with pytest.raises(CameraError, match='Could not open video source'):
            camera.open()
        assert fake.released
