"""Football-only YOLO11 detector. Requires a fine-tuned checkpoint; no generic fallback."""
import os
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# Render's free instance has a very small CPU and 512 MiB RAM budget.
# Avoid large BLAS/OpenMP thread pools competing for memory and CPU.
torch.set_num_threads(max(1, int(os.getenv('FOOTBALL_TORCH_THREADS', '1'))))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


class FootballDetector:
    def __init__(self):
        cv2.setNumThreads(1)
        weights = os.getenv('FOOTBALL_MODEL_PATH', 'models/football-yolo11s.pt')
        if not Path(weights).is_file():
            raise FileNotFoundError(
                f"Football model weights not found at '{weights}'. Train/export a football-specific YOLO11 model and set FOOTBALL_MODEL_PATH. "
                "The service deliberately will not silently use generic COCO weights."
            )
        self.model = YOLO(weights)
        # A smaller inference canvas lowers peak RAM on Render's 512 MiB instance.
        self.imgsz = max(256, int(os.getenv('FOOTBALL_IMGSZ', '256')))
        self.max_frame_side = max(480, int(os.getenv('FOOTBALL_MAX_FRAME_SIDE', '960')))
        self.device = os.getenv('FOOTBALL_DEVICE') or None
        names = self.model.names
        names = names.values() if isinstance(names, dict) else names
        self.ball_class_ids = [i for i, name in enumerate(names)
                               if str(name).strip().lower() in
                               {'football', 'soccer ball', 'soccer_ball', 'ball'}]
        if not self.ball_class_ids:
            raise ValueError("The configured model has no class named football, soccer ball, soccer_ball, or ball.")

    def detect(self, frame, confidence=0.18):
        # Avoid passing very large 1080p/4K frames into the predictor. Keep the
        # original coordinate system by scaling detected boxes back afterwards.
        original_h, original_w = frame.shape[:2]
        largest_side = max(original_h, original_w)
        scale = min(1.0, self.max_frame_side / float(largest_side))
        if scale < 1.0:
            infer_frame = cv2.resize(
                frame, (max(1, int(original_w * scale)), max(1, int(original_h * scale))),
                interpolation=cv2.INTER_AREA
            )
        else:
            infer_frame = frame

        with torch.inference_mode():
            result = self.model.predict(
                infer_frame, conf=float(confidence), classes=self.ball_class_ids,
                imgsz=self.imgsz, max_det=10, iou=0.50, device=self.device,
                verbose=False
            )[0]
            if result.boxes is None or len(result.boxes) == 0:
                del result
                return []
            xyxy = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            cls = result.boxes.cls.cpu().numpy().astype(int)
            detections = [
                {'xyxy': (box / scale).tolist(), 'confidence': float(score), 'class_id': int(cid)}
                for box, score, cid in zip(xyxy, scores, cls)
            ]
            del result, xyxy, scores, cls
        return detections
