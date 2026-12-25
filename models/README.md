# MediaPipe model asset

DriverGuard expects the official MediaPipe Tasks Face Landmarker model at:

`models/face_landmarker.task`

Download the Face Landmarker model bundle from the official MediaPipe documentation/model links:
https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker

Use the Face Landmarker **float16** model bundle linked by the official page, save the downloaded `.task` file as `models/face_landmarker.task`, and keep it local. The Python package does not bundle this asset. Do not create an empty placeholder file. DriverGuard fails clearly if the asset is absent or invalid.

For offline deployment, obtain the model on a trusted connected computer and copy the file into this directory.
