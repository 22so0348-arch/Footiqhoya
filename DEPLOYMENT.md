# Deployment notes

## Split deployment
- Upload the `footiq4/` frontend contents to Netlify (the `index.html` file must be at the publish root).
- Deploy `ball-engine/` separately as a Docker/Python web service.
- Configure `CORS_ORIGINS` to the exact Netlify origin and the supplied model is `models/football-yolo11s.pt`; set `FOOTBALL_MODEL_PATH` only if you use a different checkpoint.
- In FOOTIQ Training → AI Ball-Tracking Test Lab, enter the backend base URL.

## Resource guidance
- The detector defaults to 1280px input to improve small-ball visibility. This increases compute cost; tune `FOOTBALL_IMGSZ` (for example 960 or 1280) against your own videos and server hardware. Benchmark the full decode + inference + tracking + encode pipeline rather than assuming model-only published timings.
- For a CPU server, plan around 2 GB RAM as a practical starting point for the Python stack, then measure peak memory and frames/second with your own clips. A GPU is optional for a first test and may improve throughput; select one only after measuring.
- Keep uploads short during early tests. The API default limit is 200 MB and processes synchronously; a production service should move long clips to background jobs/object storage.
- The Netlify frontend is static hosting. Netlify Functions have payload/time limits that make them a poor place for large video inference; keep the model service separate.

## Tracking output

The API returns observed detections separately from short-lived Kalman predictions. Velocity values are in pixels/second only. Real-world distance or speed needs camera calibration; do not use raw pixel speed as km/h.

Run the tracker smoke tests from `ball-engine`: `python -m unittest discover -s tests -v`.

## Licensing
Ultralytics YOLO11 is AGPL-3.0 by default. If FOOTIQ is distributed as a closed-source product, review the licensing implications and obtain appropriate licensing advice before shipping. Exporting to a mobile format does not remove this licensing requirement.
