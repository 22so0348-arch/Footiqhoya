# FOOTIQ deployment notes

## Render backend
- Deploy this repository as a Docker web service using the included Dockerfile.
- The container starts `uvicorn app.main:app`; this FastAPI app mounts `/api/track` and `/api/coach/analyse`.
- Set `OPENAI_API_KEY` in Render environment settings. Never add it to GitHub or frontend JavaScript.
- Set `CORS_ORIGINS` to the exact Netlify site origin.
- The football model path defaults to `models/football-yolo11s.pt`; set `FOOTBALL_MODEL_PATH` only when using another checkpoint.
- `FOOTIQ_VISION_MODEL` defaults to `gpt-6.1-terra`; confirm API access and billing before enabling requests.

## Netlify frontend
- Publish the frontend files with `index.html` at the publish root.
- In FOOTIQ Training → Ball Engine Lab, enter the Render base URL and check engine status. The URL is saved in the browser and reused by AI Coach.
- The Record & Analyse Technique workflow loads MediaPipe Pose from a version-pinned CDN, runs it locally, then submits the recording to the AI Coach endpoint. Feedback is advisory and does not affect scores.

## Resource guidance
- Keep uploads short while testing. Ball tracking is synchronous and has a 200 MB upload limit; AI Coach accepts up to 60 MB.
- The detector defaults to 1280px input. Benchmark full decode + inference + tracking + encode performance on your Render instance.
- Raw ball velocity is in pixels/second. Real-world distance or speed needs camera calibration; do not present pixel speed as km/h.
- A successful request proves the pipeline ran, not that model accuracy or technique grading is validated.
- MediaPipe's CDN assets require an internet connection; the rest of the app's local assets are cached by the service worker.

## Licensing
Ultralytics YOLO11 is AGPL-3.0 by default. If FOOTIQ is distributed as a closed-source product, review licensing implications before shipping.
