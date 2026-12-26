# FOOTIQ deployment notes

## Render backend
- Deploy this repository as a Docker web service using the included Dockerfile.
- The container starts `uvicorn app.main:app`; the FastAPI app exposes `/api/track`.
- No OpenAI API key is required by this branch. The biomechanics review is generated from on-device MediaPipe Pose measurements in the browser.
- Set `CORS_ORIGINS` to the exact frontend origin if the frontend is hosted separately.
- The football model path defaults to `models/football-yolo11s.pt`; set `FOOTBALL_MODEL_PATH` only when using another football-specific checkpoint.

## Frontend
- Publish the frontend files with `index.html` at the publish root.
- In FOOTIQ Training → Ball Engine Lab, enter the Render base URL and check engine status.
- The Record & Analyse Technique workflow runs MediaPipe Pose locally in the browser. The local review reports only pose-derived readings and their limitations; it does not upload the recording to a language-model API.

## Measurement limits
- Ball tracking returns observed image coordinates and image-plane path summaries. Kalman-only predictions are not treated as observed detections.
- The displayed m/s estimate in the attempt review assumes a 22 cm ball and is affected by camera perspective, ball size, motion blur and detection error. Treat it as approximate, not exact.
- Exact real-world speed requires camera/scale calibration. Spin rate is not measured in this version. 3D trajectory is not reconstructed in this version.
- A path-deviation index describes the 2D image path only. It is not proof of physical spin or a true 3D curl.
- A sub-60-second response is a target for short clips, not a guarantee. Upload time, video duration, model warm-up and Render hardware affect latency.
- A successful request proves the pipeline ran, not that model accuracy or technique grading is validated.
- MediaPipe's CDN assets require an internet connection.

## Licensing
Ultralytics YOLO11 is AGPL-3.0 by default. If FOOTIQ is distributed as a closed-source product, review licensing implications before shipping.
