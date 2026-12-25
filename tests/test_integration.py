from src.eye_drowsiness_detector import EyeDrowsinessDetector
from src.temporal_risk_engine import RiskInput, RiskState, TemporalRiskEngine


def test_detection_metric_can_drive_risk_engine_without_camera():
    eyes = EyeDrowsinessDetector(ear_threshold=0.22, prolonged_seconds=1.0, smoothing_alpha=1)
    # Invalid/no landmarks stay explicitly unreliable rather than being interpreted as open eyes.
    metrics = eyes.update(None, 1.0)
    engine = TemporalRiskEngine()
    result = engine.update(RiskInput(True, metrics.reliable, metrics.prolonged_closure,
                                    False, False, False), 1.0)
    assert not metrics.reliable
    assert result.state == RiskState.SENSOR_UNCERTAIN
