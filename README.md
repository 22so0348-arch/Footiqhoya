# FOOTIQ Ball Engine 0.2

Football-specific YOLO11 detection followed by a constant-velocity OpenCV Kalman tracker.

## Components
- `app/detector.py`: loads a fine-tuned football YOLO11 checkpoint and detects only the configured football class. It intentionally refuses generic COCO weights.
- `app/tracker.py`: predicts `[x, y, vx, vy]` once per frame, associates detections using Mahalanobis gating and an IoU tie-breaker, corrects the filter with confidence-weighted measurements, and reports uncertainty and pixel velocity.
- `app/main.py`: video API, annotated MP4, observed-only trajectory history, and separately marked short-term predictions.
- `training/`: YOLO11 fine-tuning starter and dataset configuration.

## Important distinction
Green boxes and green trails represent actual YOLO detections. Amber crosses represent Kalman predictions during missed detections. Predicted positions are never counted as detections or inserted into observed trajectory history. Velocity is in pixels/second. Real-world speed and distance require camera calibration and must not be inferred from pixels alone.

## Model requirement
This integrated package includes the user-supplied YOLO11 Small checkpoint at `models/football-yolo11s.pt`. The checkpoint reports one class named `Ball`, which is accepted by the detector. The model still requires a runtime compatibility/load test and independent tests on unseen football videos. A labelled dataset is not bundled. Prepare `training/football_dataset/{images,labels}/{train,val,test}` in YOLO format. Include different pitches, lighting, ball sizes, motion blur, partial occlusion, crowded frames, and negative frames without a visible ball. Split by recording/player/session to reduce data leakage.

Train with `python training/train.py` from the `ball-engine` directory after preparing the dataset. Review precision, recall, mAP50, mAP50-95, false positives per minute, missed-ball duration, and annotated test clips. Do not claim validation until held-out real-footage results are recorded.

## Run locally
1. Use Python 3.11.
2. `pip install -r requirements.txt`
3. The supplied checkpoint is at `models/football-yolo11s.pt`. You can override this using `FOOTBALL_MODEL_PATH`.
4. `uvicorn app.main:app --host 0.0.0.0 --port 8000`
5. Check `GET /health`.
6. Upload a video to `POST /api/track` as multipart field `video`.

## Deploy
Deploy this folder as a separate Python/Docker service. The Netlify frontend remains static and calls the backend URL from the Ball Engine Lab. Set `CORS_ORIGINS` to the exact frontend origin. Large/long uploads should move to background jobs and object storage before production use.

## Status and limitations
This package includes a trained football-specific checkpoint supplied by the user. Its reported Roboflow validation metrics are not independent proof of performance on new videos. Test on held-out real-footage clips and record false positives, missed detections, and tracking stability before making performance claims. Kalman tracking smooths and predicts between detections; it cannot identify a hidden ball with certainty or replace the detector.

Ultralytics YOLO11 is AGPL-3.0 by default. Review licensing before distributing a closed-source product.
