# FOOTIQ AI Coach backend add-on

This frontend now calls `POST /api/coach/analyse` automatically from the same **Record & Analyse** workflow, after the pose and ball-tracking stages.

## Important

The supplied project ZIP contained the frontend only. It did not contain the Render FastAPI application, so this add-on is provided as a router module and must be mounted into the existing backend. The AI Coach will not respond until this backend route is deployed.

## Add the route to Render

1. Copy `coach_api.py` into the Python backend project next to the main application module.
2. In the file that creates the FastAPI `app`, add:

   ```python
   from coach_api import router as coach_router
   app.include_router(coach_router)
   ```

3. Ensure the backend dependencies include:

   ```text
   openai
   opencv-python-headless
   python-multipart
   ```

   Your existing project may already include OpenCV and `python-multipart`.

4. In Render environment variables, add `OPENAI_API_KEY` with the secret API key. Never put this key in Netlify or frontend JavaScript.
5. Optionally set `FOOTIQ_VISION_MODEL` to a vision-capable model enabled for your API account. The default in this module is `gpt-6.1-terra`.
6. Redeploy the Render service. Test `POST /api/coach/analyse` only through the app's Record & Analyse action.

## What it does

- Samples up to 8 frames evenly across the uploaded clip.
- Sends those frames plus the skill/drill context, MediaPipe measurements and YOLO11/Kalman tracking summary to a vision-capable model using the OpenAI Responses API.
- Returns plain-language feedback, next-attempt feedforward, strengths, observations, confidence and limitations.
- Does not issue an automatic numeric technique grade. That needs a validated grading method and comparison against qualified coaches.

## Current limitations

This is a first working reasoning layer, not a validated football assessment product. Sparse sampled frames can miss fast contact events, and a single camera angle may hide important details. The AI must state uncertainty rather than guess. For stronger analysis, the next backend iteration should pass time-aligned pose landmarks and per-frame ball tracks, add action/repetition segmentation, and evaluate outputs against coach-labelled footage.

## Frontend configuration

The app uses the existing Render URL stored under **Analysis connection settings**. The same URL must serve both:
- `POST /api/track`
- `POST /api/coach/analyse`

The frontend shows a clear unavailable message if the AI endpoint has not yet been deployed.
