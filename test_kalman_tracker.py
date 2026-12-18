"""Small deterministic smoke test for Kalman association and missed-frame prediction.
Run from ball-engine: python -m unittest discover -s tests -v
"""
import unittest
from app.tracker import BallTracker


def det(cx, cy=100.0, confidence=0.95, size=12.0):
    half = size / 2
    return {'xyxy': [cx-half, cy-half, cx+half, cy+half],
            'confidence': confidence, 'class_id': 0}


class KalmanTrackerTests(unittest.TestCase):
    def test_track_survives_short_occlusion_and_predictions_are_not_detections(self):
        tracker = BallTracker(fps=25, max_age=8)
        first = tracker.update([det(100)], 0)
        tid = first[0]['track_id']
        tracker.update([det(108)], 1)
        tracker.update([det(116)], 2)
        missing = tracker.update([], 3)
        pred = next(r for r in missing if r['track_id'] == tid)
        self.assertEqual(pred['status'], 'predicted')
        self.assertIsNone(pred['x'])
        self.assertGreater(pred['smooth_x'], 110)
        observed_before = len(tracker.history[tid])
        recovered = tracker.update([det(120)], 4)
        row = next(r for r in recovered if r['track_id'] == tid)
        self.assertEqual(row['status'], 'detected')
        self.assertEqual(len(tracker.history[tid]), observed_before + 1)

    def test_does_not_create_detection_when_ball_missing(self):
        tracker = BallTracker(fps=30)
        tracker.update([det(50)], 0)
        rows = tracker.update([], 1)
        self.assertTrue(all(r['status'] == 'predicted' for r in rows))
        self.assertEqual(len(tracker.history[1]), 1)

    def test_velocity_is_reported_in_pixels_per_second(self):
        tracker = BallTracker(fps=25)
        tracker.update([det(100)], 0)
        tracker.update([det(104)], 1)
        rows = tracker.update([det(108)], 2)
        row = next(r for r in rows if r['status'] == 'detected')
        self.assertGreater(row['speed_px_s'], 0)
        self.assertIn('uncertainty_px', row)


if __name__ == '__main__':
    unittest.main()
