from src.head_pose_detector import HeadPoseDetector, HeadPose


def test_neutral_pose_calibration():
    detector = HeadPoseDetector()
    pose = HeadPose(2.0, 1.0, 0.0, True)
    assert detector.calibrate(pose)
    assert detector.baseline_yaw == 2.0


def test_sustained_yaw_requires_elapsed_time():
    detector = HeadPoseDetector(yaw_threshold=25, sustained_seconds=1.5)
    detector.calibrate(HeadPose(0, 0, 0, True))
    assert detector.update_distraction(HeadPose(30, 0, 0, True), 1.0) == (False, 0.0)
    alert, duration = detector.update_distraction(HeadPose(30, 0, 0, True), 2.0)
    assert not alert and duration == 1.0
    alert, duration = detector.update_distraction(HeadPose(30, 0, 0, True), 2.6)
    assert alert and duration == 1.6


def test_brief_turn_resets_after_returning_neutral():
    detector = HeadPoseDetector(yaw_threshold=25, sustained_seconds=1.5)
    detector.calibrate(HeadPose(0, 0, 0, True))
    detector.update_distraction(HeadPose(30, 0, 0, True), 1.0)
    detector.update_distraction(HeadPose(3, 0, 0, True), 1.2)
    assert detector.sideways_since is None
