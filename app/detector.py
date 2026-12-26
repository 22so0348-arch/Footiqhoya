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
        self.imgsz = int(os.getenv('FOOTBALL_IMGSZ', '512'))
        self.device = os.getenv('FOOTBALL_DEVICE') or None
        names = self.model.names
        names = names.values() if isinstance(names, dict) else names
        self.ball_class_ids = [i for i, name in enumerate(names)
                               if str(name).strip().lower() in
                               {'football', 'soccer ball', 'soccer_ball', 'ball'}]
        if not self.ball_class_ids:
            raise ValueError("The configured model has no class named football, soccer ball, soccer_ball, or ball.")

    def detect(self, frame, confidence=0.18):
        result = self.model.predict(
            frame, conf=float(confidence), classes=self.ball_class_ids,
            imgsz=self.imgsz, max_det=20, iou=0.50, device=self.device,
            verbose=False
        )[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        xyxy = result.boxes.xyxy.cpu().numpy()
        conf = result.boxes.conf.cpu().numpy()
        cls = result.boxes.cls.cpu().numpy().astype(int)
        return [{'xyxy': box.tolist(), 'confidence': float(score), 'class_id': int(cid)}
                for box, score, cid in zip(xyxy, conf, cls)]
