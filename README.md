# DriverGuard

**DriverGuard** is an educational, local-only prototype for detecting prolonged eye closure and sustained sideways head rotation from a webcam/video stream. It is not a certified automotive safety device and must not be relied on while driving.

## Features

- OpenCV camera/video input and mirrored dashboard.
- MediaPipe Tasks Face Landmarker in synchronous VIDEO mode.
- Left/right Eye Aspect Ratio (EAR), closure timer, and rolling sample-based PERCLOS-style indicator.
- OpenCV `solvePnP` head pose estimate (yaw/pitch/roll) and neutral yaw calibration.
- Deterministic temporal risk state machine with uncertain/missing-face states.
- A single managed alarm worker using `winsound` on Windows; audio playback is separate from inference.
- JSON configuration and hardware-independent pytest tests.
- Webcam frames are processed locally and are not recorded or uploaded.

## Target environment

Windows 10/11 x86-64 and CPython 3.11.x 64-bit. The pins in `requirements.txt` are the intended initial pins from the project specification; they have **not** been verified in this Linux/Python 3.13 workspace. Validate them in a clean Windows 3.11 environment before deployment.

## Setup (Windows PowerShell)

From the `DriverGuard` project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import cv2, mediapipe, numpy, pytest; print('imports OK', cv2.__version__, mediapipe.__version__, numpy.__version__, pytest.__version__)"
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for that terminal session, then activate again. If pip reports a wheel/version conflict, do not ignore it or use `--no-deps`; verify the exact Python version and supported wheels, update the related pins together, then repeat in a fresh virtual environment.

### Model asset

The package does not include the model file. Read [`models/README.md`](models/README.md), download the official Face Landmarker `.task` model bundle from the MediaPipe documentation, and save it as `models/face_landmarker.task`. The app intentionally fails clearly if the model is absent or invalid. For offline use, copy the trusted model asset into `models/` before disconnecting from the internet.

## Run

```powershell
python main.py
```

Use a video file for repeatable testing:

```powershell
python main.py --video "C:\path\to\test-video.mp4"
```

The video-file option does not loop the file; the application exits when frame reads end. The camera index, resolution, processing target, thresholds, model path, and alarm timings are configured in `config.json`.

## Test

```powershell
python -m pytest -q
```

Tests use synthetic geometry and mocks; they do not need a webcam, speaker, or downloaded model. A separate model initialization check can be performed after installing dependencies and the model:

```powershell
python -c "from src.face_landmark_detector import FaceLandmarkDetector; d=FaceLandmarkDetector('models/face_landmarker.task'); d.open(); print('model initialization OK'); d.close()"
```

## Controls

- **Q** or **Esc**: quit and release resources.
- **P**: pause/resume detection processing. The alarm is cleared while paused; the dashboard remains visible.
- **C**: calibrate neutral head pose from the currently detected pose. Look straight at the camera before pressing it.

## Algorithms and calibration

### Eye closure

EAR is calculated from two vertical eye-landmark distances divided by twice the horizontal eye-corner distance. Left and right EAR are calculated independently and averaged only when both are valid. The default EAR threshold is `0.22`; prolonged closure is `1.2` seconds. Brief blinks should not cross the prolonged-duration threshold. The PERCLOS-style value in this prototype is the fraction of valid sampled observations classified as closed in the configured rolling time window; it is a useful approximation, not a clinically validated PERCLOS implementation.

### Head pose

Six documented Face Landmarker indices are paired with an approximate generic 3D face model and passed to `cv2.solvePnP`. Yaw is compared with a neutral baseline; the default absolute relative-yaw threshold is `25°` for `1.5` seconds. Generic face geometry, camera placement, lens distortion, face orientation, and coordinate conventions affect the estimate. Verify the sign and thresholds for the target camera; head pose is **not** exact eye-gaze estimation.

### Practical calibration

1. Mount the camera near eye level, facing the driver, with stable lighting and the full face visible.
2. Keep the face centered and look forward, then press **C** to set the neutral pose.
3. Review EAR values while eyes are open and closed; adjust `ear_threshold` in small increments for the camera and person.
4. Check sustained-turn alerts using short and long head turns; tune `yaw_threshold_degrees` and `sideways_seconds` to reduce false alerts.
5. Tune `eye_closure_seconds` and `perclos_threshold` only through safe, controlled testing. Do not deliberately simulate drowsiness while driving.
6. Test alarm audibility while parked. Actual volume depends on the Windows audio device and system settings; the application cannot guarantee sound pressure or audibility.

Thresholds are prototype starting points, not universal physiological or safety limits. Validate with representative people, camera angles, lighting, eyewear, and long sessions before any real-world evaluation.

## Troubleshooting

- **Model not found**: ensure `models/face_landmarker.task` exists and is the real official model, not an empty file.
- **MediaPipe initialization error**: check CPython 3.11 x86-64, reinstall dependencies in a fresh virtual environment, and verify the model asset.
- **Camera won't open**: close other apps using the camera, check Windows privacy permissions, and try another `camera_index`.
- **No face/uncertain state**: improve lighting, camera angle, and framing. Missing or unreliable landmarks are not evidence that the driver is safe.
- **No alarm sound**: confirm Windows audio/device settings. `winsound.Beep` may not be supported by every runtime/audio configuration; check the log for a warning.
- **Unexpected pose angles**: recalibrate with **C**, reposition the camera, and tune the yaw threshold. `solvePnP` uses an approximate reference face.
- **Low FPS**: reduce camera resolution or target FPS. The dashboard reports measured FPS rather than promising a fixed rate.

## Privacy and safe use

No recording, cloud API, telemetry, or identity recognition is implemented. This prototype can miss drowsiness, falsely alert, or fail due to lighting, occlusion, camera placement, glasses, facial variation, or runtime issues. Do not use it as a substitute for rest, safe driving practices, or a certified driver-monitoring system. Pull over safely if sleepy; never test alerts by driving while drowsy.

## Acceptance status

Automated unit/integration tests cover synthetic EAR geometry, eye timing, rolling samples, head-pose timing logic, risk transitions, alarm state changes/shutdown, configuration validation, and mocked camera-open failure. Actual Windows dependency resolution, official model loading on Windows, physical webcam operation, real audio output, and live performance must be verified on the target machine; they are not claimed as passed here.
