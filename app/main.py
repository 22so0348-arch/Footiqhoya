""""FOOTIQ Ball Engine API: football-specific YOLO detection + Kalman tracking."""
import os
import uuid
import logging
import time
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import cv2
from .detector import FootballDetector
from .tracker import BallTracker

app = FastAPI(title='FOOTIQ Ball Engine', version='0.4.0')
origins = [x.strip() for x in os.getenv('CORS_ORIGINS', '*').split(',') if x.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=['*'], allow_headers=['*'])
MAX_BYTES = int(os.getenv('MAX_UPLOAD_MB', '200')) * 1024 * 1024
MAX_ANALYSIS_SECONDS = int(os.getenv('MAX_ANALYSIS_SECONDS', '15'))
UPLOAD_CHUNK_BYTES = 1024 * 1024
OUTPUTS = Path(os.getenv('OUTPUT_DIR', '/tmp/footiq-ball-results'))
OUTPUTS.mkdir(parents=True, exist_ok=True)
_DETECTOR = None
logger = logging.getLogger('footiq.api')


@app.middleware('http')
async def request_diagnostics(request, call_next):
    started = time.perf_counter()
    path = request.url.path
    logger.info('request_started method=%s path=%s content_length=%s', request.method, path, request.headers.get('content-length', 'unknown'))
    try:
        response = await call_next(request)
        logger.info('request_finished method=%s path=%s status=%s elapsed_seconds=%.2f', request.method, path, response.status_code, time.perf_counter() - started)
        return response
    except Exception:
        logger.exception('request_crashed method=%s path=%s elapsed_seconds=%.2f', request.method, path, time.perf_counter() - started)
        raise


def get_detector():
    global _DETECTOR
    if _DETECTOR is None:
        _DETECTOR = FootballDetector()
    return _DETECTOR


@app.get('/health')
def health():
    model_path = Path(os.getenv('FOOTBALL_MODEL_PATH', 'models/football-yolo11s.pt'))
    return {'status': 'ready' if model_path.is_file() else 'model_missing',
            'model_configured': model_path.is_file(),
            'detector_loaded': _DETECTOR is not None,
            'detector': 'football-specific YOLO11',
            'tracker': 'Kalman constant-velocity + gated detection association',
            'state': ['centre_x_px', 'centre_y_px', 'velocity_x_px_s', 'velocity_y_px_s'],
            'prediction_max_age_frames': 12,
            'observed_history_excludes_predictions': True,
            'note': 'A fine-tuned football checkpoint is required; generic COCO weights are not substituted.'}


@app.post('/api/track')
def track_video(video: UploadFile = File(...), confidence: float = Query(0.18, ge=0.0, le=1.0), include_video: bool = Query(False)):
    request_started = time.perf_counter()
    logger.info('track_upload_parsed filename=%s content_type=%s', video.filename, video.content_type)
    if not video.filename or Path(video.filename).suffix.lower() not in {'.mp4', '.mov', '.avi', '.mkv', '.webm'}:
        raise HTTPException(400, 'Upload an MP4, MOV, AVI, MKV or WebM video.')

    job = uuid.uuid4().hex
    src = OUTPUTS / f'{job}{Path(video.filename).suffix.lower()}'
    dst = OUTPUTS / f'{job}-annotated.mp4'

    # Copy the upload in bounded chunks. Reading the entire video into RAM first
    # created a second full-size copy and could exhaust small Render instances.
    total_bytes = 0
    try:
        with src.open('wb') as target:
            while True:
                chunk = video.file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_BYTES:
                    raise HTTPException(413, f'Video exceeds {MAX_BYTES // (1024 * 1024)} MB limit.')
                target.write(chunk)
    except HTTPException:
        src.unlink(missing_ok=True)
        raise
    except Exception:
        src.unlink(missing_ok=True)
        raise HTTPException(400, 'The uploaded video could not be saved.')
    finally:
        video.file.close()

    logger.info('track_upload_saved bytes=%d upload_seconds=%.2f', total_bytes, time.perf_counter() - request_started)
    if total_bytes == 0:
        src.unlink(missing_ok=True)
        raise HTTPException(400, 'The uploaded video is empty.')

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        src.unlink(missing_ok=True)
        raise HTTPException(400, 'OpenCV could not read this video.')
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_seconds = frame_count / fps if fps > 0 and frame_count > 0 else 0
    if duration_seconds > MAX_ANALYSIS_SECONDS:
        cap.release(); src.unlink(missing_ok=True)
        raise HTTPException(413, f'For reliable fast analysis, use a single-action clip no longer than {MAX_ANALYSIS_SECONDS} seconds.')
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release(); src.unlink(missing_ok=True)
        raise HTTPException(400, 'Video dimensions could not be read.')
    try:
        model_started = time.perf_counter()
        detector = get_detector()
        logger.info('track_detector_ready init_seconds=%.2f', time.perf_counter() - model_started)
    except Exception as exc:
        cap.release(); src.unlink(missing_ok=True)
        raise HTTPException(503, str(exc))

    tracker = BallTracker(fps=fps, max_age=12, gate=16.0,
                          min_confidence=max(0.05, confidence * 0.65))
    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height)) if include_video else None
    if writer is not None and not writer.isOpened():
        cap.release(); src.unlink(missing_ok=True); dst.unlink(missing_ok=True)
        raise HTTPException(500, 'OpenCV could not initialise the annotated-video writer.')

    idx = 0
    inference_started = time.perf_counter()
    detection_stride = max(1, int(os.getenv('FOOTBALL_DETECT_EVERY_N_FRAMES', '5')))
    detection_frames = 0
    actual_detection_count = 0
    predicted_points = 0
    frame_points = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % detection_stride == 0:
                detections = detector.detect(frame, confidence)
                detection_frames += 1
            else:
                detections = []
            rows = tracker.update(detections, idx)
            for row in rows:
                if row['status'] == 'detected':
                    actual_detection_count += 1
                    x1, y1, x2, y2 = map(int, row['bbox'])
                    frame_points.append({'frame': idx, 'track_id': row['track_id'],
                                         'x': row['x'], 'y': row['y'],
                                         'bbox': row['bbox'], 'confidence': row['confidence']})
                    if include_video:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (40, 255, 20), 2)
                        label = f"BALL ID {row['track_id']} | {row['confidence']:.2f}"
                        cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, .52, (40, 255, 20), 2)
                else:
                    predicted_points += 1
                    if include_video:
                        px, py = round(row['smooth_x']), round(row['smooth_y'])
                        if 0 <= px < width and 0 <= py < height:
                            cv2.drawMarker(frame, (px, py), (0, 190, 255),
                                           cv2.MARKER_CROSS, 18, 2)
                            cv2.putText(frame, f"PREDICTED ID {row['track_id']} | gap {row['missed_frames']}",
                                        (min(width - 5, px + 8), max(15, py - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, .42, (0, 190, 255), 1)
            if include_video:
                for tid, hist in tracker.history.items():
                    recent = hist[-40:]
                    for a, b in zip(recent, recent[1:]):
                        cv2.line(frame, (round(a['x']), round(a['y'])),
                                 (round(b['x']), round(b['y'])), (40, 255, 20), 2)
                writer.write(frame)
            idx += 1
    except Exception:
        dst.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        src.unlink(missing_ok=True)

    logger.info('track_inference_complete frames=%d detection_frames=%d detections=%d elapsed_seconds=%.2f', idx, detection_frames, actual_detection_count, time.perf_counter() - inference_started)
    if idx == 0:
        dst.unlink(missing_ok=True)
        raise HTTPException(400, 'No readable video frames were found.')

    tracks = []
    for tid, hist in tracker.history.items():
        if not hist:
            continue
        speeds = [float(point.get('kalman_speed_px_s', 0.0)) for point in hist]
        pts = sorted(hist, key=lambda point: point['frame'])
        segments = []
        turns = []
        for a, b in zip(pts, pts[1:]):
            dt = (b['frame'] - a['frame']) / fps
            if dt <= 0:
                continue
            dx, dy = b['x'] - a['x'], b['y'] - a['y']
            segments.append({'distance_px': (dx * dx + dy * dy) ** 0.5, 'dt': dt,
                             'vx': dx / dt, 'vy': dy / dt})
        path_px = sum(s['distance_px'] for s in segments)
        chord_px = (((pts[-1]['x'] - pts[0]['x']) ** 2) +
                    ((pts[-1]['y'] - pts[0]['y']) ** 2)) ** 0.5 if len(pts) > 1 else 0.0
        for a, b in zip(segments, segments[1:]):
            ma, mb = (a['vx'] ** 2 + a['vy'] ** 2) ** 0.5, (b['vx'] ** 2 + b['vy'] ** 2) ** 0.5
            if ma > 1 and mb > 1:
                dot = (a['vx'] * b['vx'] + a['vy'] * b['vy']) / (ma * mb)
                turns.append(__import__('math').degrees(__import__('math').acos(max(-1.0, min(1.0, dot)))))
        duration = (pts[-1]['frame'] - pts[0]['frame']) / fps if len(pts) > 1 else 0.0
        tracks.append({
            'track_id': tid, 'detections': hist,
            'mean_kalman_speed_px_s': round(sum(speeds) / len(speeds), 2),
            'peak_kalman_speed_px_s': round(max(speeds), 2),
            'image_plane_path_length_px': round(path_px, 2),
            'image_plane_chord_px': round(chord_px, 2),
            'image_plane_curvature_ratio': round(max(0.0, min(1.0, 1.0 - chord_px / path_px)), 4) if path_px > 0 else None,
            'mean_direction_change_deg': round(sum(turns) / len(turns), 2) if turns else None,
            'observed_detection_count': len(hist),
            'first_frame': hist[0]['frame'], 'last_frame': hist[-1]['frame'],
            'real_world_speed': {'status': 'not_calibrated', 'unit': 'm/s'},
            'spin_rate': {'status': 'not_measured', 'unit': 'rpm'},
            'trajectory_3d': {'status': 'not_measured', 'unit': 'metres'}
        })
    logger.info('track_request_complete job=%s total_seconds=%.2f include_video=%s', job, time.perf_counter() - request_started, include_video)
    return {'job_id': job, 'frames_processed': idx, 'fps': float(fps),
            'width': width, 'height': height,
            'detection_frames': detection_frames,
            'detection_stride': detection_stride,
            'detection_count': actual_detection_count,
            'predicted_points': predicted_points,
            'prediction_is_not_detection': True,
            'velocity_units': 'pixels_per_second',
            'distance_and_real_world_speed_available': False,
            'tracks': tracks,
            'frame_points': frame_points if not include_video else [],
            'video_duration_seconds': round(idx / fps, 3),
            'analysis_time_limit_seconds': MAX_ANALYSIS_SECONDS,
            'annotated_video_url': f'/api/result/{job}' if include_video else None}


@app.get('/api/result/{job_id}')
def result(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(400, 'Invalid job ID.')
    path = OUTPUTS / f'{job_id}-annotated.mp4'
    if not path.is_file():
        raise HTTPException(404, 'Annotated video expired or not found.')
    return FileResponse(path, media_type='video/mp4', filename='footiq-kalman-ball-tracking.mp4')

WEB_ROOT = Path(__file__).resolve().parent.parent / 'web'
app.mount('/', StaticFiles(directory=str(WEB_ROOT), html=True), name='web')
