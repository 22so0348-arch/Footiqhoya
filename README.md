# FOOTIQ

FOOTIQ contains a static web frontend and a FastAPI football-analysis backend. The backend serves YOLO11/Kalman ball tracking and an advisory AI Coach video-review endpoint.

## Render backend

Deploy this repository as a Docker web service using the included `Dockerfile`. The container starts `app.main:app`, which mounts both `POST /api/track` and `POST /api/coach/analyse`.

Set these Render environment variables:

- `OPENAI_API_KEY`: add the secret only in Render environment settings. Never put it in frontend code or GitHub.
- `CORS_ORIGINS`: the exact Netlify site origin.
- `FOOTBALL_MODEL_PATH`: optional; defaults to `models/football-yolo11s.pt`.
- `FOOTIQ_VISION_MODEL`: optional; defaults to `gpt-6.1-terra`. Confirm that the model is enabled for the API project.

OpenAI API usage is billed separately from a ChatGPT subscription. Get a parent or guardian's approval before enabling paid API usage.

## Netlify frontend

Publish `index.html`, `ball.js`, `coach.js`, `sw.js`, the manifest and icon assets at the Netlify publish root. In FOOTIQ Training → Ball Engine Lab, enter the Render service base URL and check engine status. The URL is saved in that browser and reused by ball tracking and AI Coach.

The Record & Analyse Technique flow loads MediaPipe Pose from a version-pinned CDN and runs pose analysis on-device. It then sends the recorded clip and drill context to `POST /api/coach/analyse`. The AI review appears in the session log and result. It is advisory and never changes the numerical session score.

## Limits and validation

- AI Coach samples up to eight frames. Fast contact details may be missed.
- One camera angle can hide important movement details. The model should state when evidence is unclear.
- MediaPipe measurements are approximate movement readings, not validated technique grades.
- No automatic numerical technique grade is issued. Validate any future rubric against qualified coach-labelled footage before using it for scoring.
- Keep clips short during testing. AI video analysis uses API credits.
- A `ready` health status means the configured checkpoint file exists; it does not prove detector accuracy.
- MediaPipe's CDN assets require an internet connection.

## Local checks

Install `requirements.txt`, then run `uvicorn app.main:app --reload`. The health endpoint is `/health`; API docs are at `/docs`.
