# FOOTIQ

FOOTIQ is a football training analysis app focused on **shooting and passing**. The current codebase contains a static web frontend, a FastAPI backend, a football-specific YOLO11 ball detector, and a Kalman tracker.

## Current analysis components

- **On-device biomechanics:** MediaPipe Pose runs in the browser. It reports visible 2D pose-derived readings such as support-leg knee angle, trunk lean variation, peak foot speed relative to body length, and post-peak foot rise.
- **Local coaching notes:** The frontend turns those measurements into an evidence-limited review. It does not call an external language-model API, invent a score, or claim that unmeasured body mechanics were observed.
- **Ball tracking:** The FastAPI backend uses the football-specific YOLO11 checkpoint and Kalman association. Observed detections and Kalman-only predictions are kept separate.
- **Ball measurements:** Current tracking coordinates and velocity are in pixels and pixels/second. Real-world km/h requires a calibrated camera/known scale. Spin requires trackable ball markings and suitable frame rate. A trustworthy 3D trajectory requires calibrated camera geometry or multiple synchronized views/depth data.

## Important limitations

A single ordinary video cannot guarantee exact ball speed, spin rate, or 3D trajectory. If calibration or visual evidence is missing, FOOTIQ must say “not measurable” rather than generate a number. Pose estimates are 2D approximations and are not validated coaching grades.

A sub-60-second target is a performance goal, not a guarantee for every upload. It depends on clip duration, resolution, model warm-up, network upload time, and backend hardware. The practical first target is a short, single-action clip (about 10–12 seconds) with a fixed camera and one player/ball clearly visible.

## Backend

Deploy the repository as a Docker web service. The backend uses `app.main:app`. Set `FOOTBALL_MODEL_PATH` to the football-specific YOLO11 weights path if it differs from `models/football-yolo11s.pt`.

## Frontend

Publish the root static files: `index.html`, `ball.js`, `coach.js`, `sw.js`, `manifest.json`, and icon assets. MediaPipe Pose is loaded from a version-pinned CDN and requires an internet connection.

## Local checks

Install `requirements.txt`, then run `uvicorn app.main:app --reload`. The health endpoint is `/health`; API docs are at `/docs`.
