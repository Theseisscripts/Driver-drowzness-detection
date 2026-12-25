import threading
from src.alarm_controller import AlarmController
from src.temporal_risk_engine import RiskState


def test_alarm_state_priority_and_shutdown():
    calls = []
    attention = threading.Event()
    critical = threading.Event()
    def beep(freq, duration):
        calls.append((freq, duration))
        if freq == 900:
            attention.set()
        if freq == 1800:
            critical.set()
    alarm = AlarmController(beep_fn=beep, short_ms=5, pause_ms=5, long_ms=5)
    alarm.start()
    alarm.set_state(RiskState.ATTENTION_WARNING)
    assert attention.wait(1)
    alarm.set_state(RiskState.CRITICAL_WARNING)
    assert critical.wait(1)
    alarm.close()
    assert alarm._thread is None
    assert not any(t.name == 'DriverGuardAlarm' and t.is_alive() for t in threading.enumerate())


def test_normal_state_does_not_play_sound():
    calls = []
    alarm = AlarmController(beep_fn=lambda f, d: calls.append((f, d)))
    alarm.start()
    alarm.close()
    assert calls == []
