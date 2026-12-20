"""FOOTIQ AI Coach endpoint.

Mount in the existing FastAPI app with:
    from coach_api import router as coach_router
    app.include_router(coach_router)

Required Render environment variable: OPENAI_API_KEY
Optional: FOOTIQ_VISION_MODEL (defaults to gpt-6.1-terra)
"""
from __future__ import annotations

import base64
import json
import logging
import os
import tempfile
import time
import uuid
from typing import Any

import cv2
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from openai import OpenAI
from starlette.concurrency import run_in_threadpool

router = APIRouter(prefix="/api/coach", tags=["FOOTIQ AI Coach"])
MAX_VIDEO_BYTES = 60 * 1024 * 1024
MAX_FRAMES = 6
logger = logging.getLogger("footiq.coach")


def _sample_video(path: str) -> tuple[list[tuple[float, str]], dict[str, Any]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("The uploaded video could not be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (total / fps) if fps > 0 and total > 0 else 0
    if total < 2:
        cap.release()
        raise ValueError("The video is too short or has no readable frames.")

    # Sample evenly across the clip so the model sees the movement sequence,
    # rather than only the opening seconds.
    count = min(MAX_FRAMES, total)
    indices = sorted(set(round(i * (total - 1) / max(count - 1, 1)) for i in range(count)))
    frames: list[tuple[float, str]] = []
    sample_started = time.perf_counter()
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        h, w = frame.shape[:2]
        scale = min(1.0, 768 / max(w, h))
        if scale < 1:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
        if not success:
            continue
        timestamp = idx / fps if fps > 0 else 0.0
        data_url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
        frames.append((timestamp, data_url))
    cap.release()
    if len(frames) < 2:
        raise ValueError("Not enough clear frames could be extracted from this video.")
    return frames, {"fps": round(fps, 2) if fps else None, "frame_count": total, "duration_seconds": round(duration, 2) if duration else None, "sampling_seconds": round(time.perf_counter() - sample_started, 3)}


def _normalise_payload(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    data = json.loads(text)
    def arr(key: str) -> list:
        value = data.get(key, [])
        return value if isinstance(value, list) else []
    return {
        "ok": True,
        "feedback": [str(x) for x in arr("feedback")][:5],
        "feedforward": [str(x) for x in arr("feedforward")][:4],
        "strengths": [str(x) for x in arr("strengths")][:4],
        "observations": [str(x) for x in arr("observations")][:8],
        "confidence": str(data.get("confidence", "limited"))[:30],
        "limitations": [str(x) for x in arr("limitations")][:5],
        "review_required": True,
        # No automatic numerical technique grade until a validated grading
        # method and coach-labelled evaluation set exist.
        "technique_score": None,
    }


def _analyse(frames: list[tuple[float, str]], context: dict[str, Any]) -> dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured on the Render service.")
    client = OpenAI(api_key=api_key, timeout=55.0, max_retries=1)
    model = os.getenv("FOOTIQ_VISION_MODEL", "gpt-6.1-terra")
    content: list[dict[str, Any]] = [{
        "type": "input_text",
        "text": (
            "You are FOOTIQ, a careful football technique coach. Analyse the supplied video frames "
            "in their timestamp order. Use the skill/drill context and the computer-vision measurements "
            "as supporting evidence, not as proof of anything they do not measure.\n\n"
            "Return ONLY valid JSON with keys: feedback (array of short simple sentences explaining "
            "what happened), feedforward (array of short direct instructions for the next attempt), "
            "strengths (array), observations (array), confidence (high/medium/limited), limitations (array).\n\n"
            "Rules: use plain words a young player can understand; be specific to this clip; do not reuse "
            "generic cues unless the evidence supports them; do not assume a goal means good technique or "
            "a miss means bad technique; distinguish shot outcome from technique; do not invent body or "
            "ball positions; if a detail is hidden or unclear, say so in limitations; link observations to "
            "approximate timestamps such as [2.4s]; give at most 3 most useful feedforward cues; if no clear "
            "correction is supported, say what to repeat; never provide a numerical technique grade.\n\n"
            "Context and measurements (JSON): " + json.dumps(context, ensure_ascii=False) + "\n\n"
            + "Frames follow in time order. Each frame label gives its timestamp."
        ),
    }]
    for timestamp, image_url in frames:
        content.append({"type": "input_text", "text": f"Video frame at approximately {timestamp:.2f} seconds:"})
        content.append({"type": "input_image", "image_url": image_url, "detail": "low"})
    started = time.perf_counter()
    response = client.responses.create(model=model, input=[{"role": "user", "content": content}], max_output_tokens=850)
    logger.info("AI provider completed model=%s frames=%d inference_seconds=%.2f", model, len(frames), time.perf_counter() - started)
    return _normalise_payload(response.output_text)


@router.post("/analyse")
async def analyse_technique(video: UploadFile = File(...), context: str = Form("{}")):
    request_id = uuid.uuid4().hex[:10]
    request_started = time.perf_counter()
    # Preserve the real container extension. Guessing .webm for every non-MP4
    # upload can make OpenCV fail to open valid MOV/QuickTime recordings.
    supplied_suffix = os.path.splitext(video.filename or "")[1].lower()
    suffix = supplied_suffix if supplied_suffix in {".mp4", ".mov", ".m4v", ".webm", ".avi", ".mkv"} else (
        ".mp4" if "mp4" in (video.content_type or "").lower() else
        ".mov" if "quicktime" in (video.content_type or "").lower() else ".webm"
    )
    raw = bytearray()
    while True:
        chunk = await video.read(1024 * 1024)
        if not chunk:
            break
        raw.extend(chunk)
        if len(raw) > MAX_VIDEO_BYTES:
            raise HTTPException(413, "Video is too large. Please record a shorter clip.")
    if not raw:
        raise HTTPException(400, "No video was uploaded.")
    try:
        ctx = json.loads(context or "{}")
        if not isinstance(ctx, dict):
            raise ValueError("Context must be a JSON object.")
    except Exception as exc:
        raise HTTPException(400, f"Invalid analysis context: {exc}")

    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(raw)
            temp_path = tmp.name
        frames, video_info = await run_in_threadpool(_sample_video, temp_path)
        ctx["video_info"] = video_info
        result = await run_in_threadpool(_analyse, frames, ctx)
        logger.info("AI coach request complete id=%s upload_mb=%.2f frames=%d sampling_seconds=%.2f total_seconds=%.2f", request_id, len(raw) / (1024 * 1024), len(frames), video_info.get("sampling_seconds", 0), time.perf_counter() - request_started)
        result["diagnostics"] = {"frames_reviewed": len(frames), "sampling_seconds": video_info.get("sampling_seconds"), "total_seconds": round(time.perf_counter() - request_started, 2)}
        return result
    except ValueError as exc:
        logger.warning('AI coach rejected request id=%s reason=%s elapsed_seconds=%.2f', request_id, str(exc), time.perf_counter() - request_started)
        raise HTTPException(422, str(exc))
    except RuntimeError as exc:
        logger.error('AI coach unavailable id=%s reason=%s elapsed_seconds=%.2f', request_id, str(exc), time.perf_counter() - request_started)
        raise HTTPException(503, str(exc))
    except Exception as exc:
        # Keep provider details in server logs, never in the browser response.
        logger.exception("AI coach request failed id=%s elapsed_seconds=%.2f error_type=%s", request_id, time.perf_counter() - request_started, type(exc).__name__)
        raise HTTPException(502, f"FOOTIQ AI Coach could not complete this analysis. Reference: {request_id}.")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
