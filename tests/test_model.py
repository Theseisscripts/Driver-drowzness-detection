import pytest
from src.face_landmark_detector import FaceLandmarkDetector, ModelAssetError


def test_missing_model_asset_fails_before_camera_processing(tmp_path):
    detector = FaceLandmarkDetector(str(tmp_path / 'missing.task'))
    with pytest.raises(ModelAssetError, match='MediaPipe model not found'):
        detector.open()
