"""Fine-tune YOLO11n for one football class after preparing a labelled dataset."""
from pathlib import Path
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
DATA = HERE / 'football.yaml'

if __name__ == '__main__':
    model = YOLO('yolo11n.pt')  # architecture/pretraining only; resulting model is football-fine-tuned
    model.train(data=str(DATA), epochs=100, imgsz=1280, batch=4, patience=20,
                project=str(HERE / 'runs' / 'football'),
                name='yolo11n-football', close_mosaic=10)
    best_path = HERE / 'runs' / 'football' / 'yolo11n-football' / 'weights' / 'best.pt'
    best = YOLO(str(best_path))
    metrics = best.val(data=str(DATA), split='test', imgsz=1280)
    print('Held-out test metrics:', metrics.results_dict)
    print('Copy best.pt to ball-engine/models/football-yolo11n.pt before deployment.')
