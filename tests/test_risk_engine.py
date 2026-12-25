from src.temporal_risk_engine import RiskInput, RiskState, TemporalRiskEngine


def sample(**overrides):
    values = dict(face_detected=True, eye_reliable=True, prolonged_closure=False,
                  perclos_high=False, sustained_sideways=False, significant_head_deviation=False)
    values.update(overrides)
    return RiskInput(**values)


def test_initial_normal_and_hysteresis_recovery():
    engine = TemporalRiskEngine()
    assert engine.update(sample(sustained_sideways=True), 0).state == RiskState.ATTENTION_WARNING
    assert engine.update(sample(), 1).state == RiskState.ATTENTION_WARNING
    assert engine.update(sample(), 2).state == RiskState.ATTENTION_WARNING
    assert engine.update(sample(), 3).state == RiskState.NORMAL


def test_simultaneous_drowsiness_and_head_deviation_is_critical():
    engine = TemporalRiskEngine()
    result = engine.update(sample(prolonged_closure=True, significant_head_deviation=True), 0)
    assert result.state == RiskState.CRITICAL_WARNING


def test_missing_face_and_unreliable_sensor_are_not_safe():
    engine = TemporalRiskEngine(face_missing_seconds=1)
    assert engine.update(sample(face_detected=False, eye_reliable=False), 0).state == RiskState.SENSOR_UNCERTAIN
    assert engine.update(sample(face_detected=False, eye_reliable=False), 1.1).state == RiskState.FACE_NOT_DETECTED
    assert engine.update(sample(eye_reliable=False), 2).state == RiskState.SENSOR_UNCERTAIN


def test_drowsiness_has_priority_over_attention():
    engine = TemporalRiskEngine()
    assert engine.update(sample(prolonged_closure=True, sustained_sideways=True), 0).state == RiskState.CRITICAL_WARNING
    assert engine.update(sample(prolonged_closure=True), 1).state == RiskState.DROWSINESS_WARNING
