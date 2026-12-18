"""Single/multi-candidate football tracking with a constant-velocity Kalman filter.

YOLO detections are the only source of observed positions. Kalman predictions are
reported separately as ``predicted`` and are never inserted into observed history.
Coordinates and velocity are in image pixels and pixels/second unless calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import math
import cv2
import numpy as np


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + ab - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Track:
    track_id: int
    kf: Any
    bbox: list[float]
    confidence: float
    last_seen: int
    hits: int = 1
    missed: int = 0
    history: list[dict] = field(default_factory=list)


class BallTracker:
    """Kalman prediction + gated detection association for a football video.

    State: [centre_x, centre_y, velocity_x, velocity_y].
    Measurement: [centre_x, centre_y].
    A detection is associated using Mahalanobis distance, with IoU as a small
    tie-breaker. Unmatched detections can start new tracks; unmatched tracks
    remain predictions for at most ``max_age`` frames.
    """

    def __init__(self, fps: float, max_age: int = 12, gate: float = 16.0,
                 min_confidence: float = 0.12, max_tracks: int = 4):
        self.fps = max(1.0, float(fps or 25.0))
        self.dt = 1.0 / self.fps
        self.max_age = int(max_age)
        self.gate = float(gate)
        self.min_confidence = float(min_confidence)
        self.max_tracks = int(max_tracks)
        self.tracks: dict[int, _Track] = {}
        self.next_id = 1
        self.history: dict[int, list[dict]] = {}
        self.frame_index = -1

    def _new_filter(self, cx: float, cy: float, bbox: list[float]):
        kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_32F)
        dt = self.dt
        kf.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32)
        kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        kf.processNoiseCov = self._process_noise(dt)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 9.0
        kf.errorCovPost = np.diag([16.0, 16.0, 40000.0, 40000.0]).astype(np.float32)
        kf.statePost = np.array([[cx], [cy], [0.0], [0.0]], dtype=np.float32)
        return kf

    @staticmethod
    def _process_noise(dt: float, accel_sigma: float = 500.0):
        # White-acceleration model for x/y, with state ordering x,y,vx,vy.
        q = accel_sigma ** 2
        d2, d3, d4 = dt * dt, dt ** 3, dt ** 4
        block = np.array([[d4 / 4, d3 / 2], [d3 / 2, d2]], dtype=np.float32) * q
        out = np.zeros((4, 4), dtype=np.float32)
        out[np.ix_([0, 2], [0, 2])] = block
        out[np.ix_([1, 3], [1, 3])] = block
        return out

    @staticmethod
    def _centre(det: dict):
        x1, y1, x2, y2 = map(float, det['xyxy'])
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    def _predict(self, track: _Track):
        track.kf.transitionMatrix = np.array(
            [[1, 0, self.dt, 0], [0, 1, 0, self.dt], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32)
        track.kf.processNoiseCov = self._process_noise(self.dt)
        state = track.kf.predict().flatten()
        return float(state[0]), float(state[1])

    def _association_cost(self, track: _Track, det: dict) -> float:
        mx, my = self._centre(det)
        z = np.array([[mx], [my]], dtype=np.float32)
        h = track.kf.measurementMatrix
        p = track.kf.errorCovPre
        # Confidence-aware measurement uncertainty: low-confidence detections
        # contribute less strongly to the correction and are harder to associate.
        conf = max(0.05, min(1.0, float(det.get('confidence', 0.5))))
        r = np.eye(2, dtype=np.float32) * (4.0 + 20.0 * (1.0 - conf))
        s = h @ p @ h.T + r
        innovation = z - h @ track.kf.statePre
        try:
            d2 = float((innovation.T @ np.linalg.solve(s, innovation))[0, 0])
        except np.linalg.LinAlgError:
            return float('inf')
        # A little overlap preference resolves near-equal candidates; the
        # Mahalanobis gate remains the primary physically meaningful test.
        predicted = track.kf.statePre.flatten()
        bw = max(4.0, track.bbox[2] - track.bbox[0])
        bh = max(4.0, track.bbox[3] - track.bbox[1])
        pb = [predicted[0] - bw/2, predicted[1] - bh/2,
              predicted[0] + bw/2, predicted[1] + bh/2]
        overlap = _iou(pb, list(map(float, det['xyxy'])))
        return d2 + (1.0 - overlap) * 0.35

    def _correct(self, track: _Track, det: dict, frame_index: int):
        cx, cy = self._centre(det)
        conf = max(0.05, min(1.0, float(det.get('confidence', 0.5))))
        track.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * (4.0 + 20.0 * (1.0 - conf))
        state = track.kf.correct(np.array([[cx], [cy]], dtype=np.float32)).flatten()
        track.bbox = list(map(float, det['xyxy']))
        track.confidence = conf
        track.last_seen = frame_index
        track.hits += 1
        track.missed = 0
        row = {'frame': int(frame_index), 'x': float(cx), 'y': float(cy),
               'confidence': conf, 'bbox': track.bbox,
               'kalman_vx_px_s': float(state[2]), 'kalman_vy_px_s': float(state[3]),
               'kalman_speed_px_s': math.hypot(float(state[2]), float(state[3]))}
        track.history.append(row)
        # Bound memory on long videos while retaining recent trajectory.
        if len(track.history) > 2000:
            del track.history[:len(track.history) - 2000]
        self.history[track.track_id] = track.history
        return state

    def _start_track(self, det: dict, frame_index: int):
        cx, cy = self._centre(det)
        tid = self.next_id
        self.next_id += 1
        conf = float(det.get('confidence', 0.5))
        kf = self._new_filter(cx, cy, det['xyxy'])
        track = _Track(tid, kf, list(map(float, det['xyxy'])), conf, frame_index)
        state = kf.statePost.flatten()
        row = {'frame': int(frame_index), 'x': float(cx), 'y': float(cy),
               'confidence': conf, 'bbox': track.bbox,
               'kalman_vx_px_s': float(state[2]), 'kalman_vy_px_s': float(state[3]),
               'kalman_speed_px_s': math.hypot(float(state[2]), float(state[3]))}
        track.history.append(row)
        self.tracks[tid] = track
        self.history[tid] = track.history

    def update(self, detections: list[dict], frame_index: int):
        self.frame_index = int(frame_index)
        # Predict each existing track exactly once per incoming video frame.
        for track in self.tracks.values():
            self._predict(track)
        detections = [d for d in (detections or [])
                      if float(d.get('confidence', 0.0)) >= self.min_confidence
                      and len(d.get('xyxy', [])) == 4]

        # Build all gated track/detection pairs, then greedily take globally
        # lowest costs. Football scenes usually have very few ball candidates.
        pairs = []
        for tid, track in self.tracks.items():
            for di, det in enumerate(detections):
                cost = self._association_cost(track, det)
                if cost <= self.gate:
                    pairs.append((cost, tid, di))
        pairs.sort(key=lambda x: x[0])
        matched_tracks, matched_dets = set(), set()
        rows = []
        for cost, tid, di in pairs:
            if tid in matched_tracks or di in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets.add(di)
            track = self.tracks[tid]
            state = self._correct(track, detections[di], frame_index)
            vx, vy = float(state[2]), float(state[3])
            x, y = self._centre(detections[di])
            cov = track.kf.errorCovPost[:2, :2]
            uncertainty = math.sqrt(max(0.0, float(np.trace(cov))))
            rows.append({'track_id': tid, 'x': x, 'y': y,
                         'smooth_x': float(state[0]), 'smooth_y': float(state[1]),
                         'vx_px_s': vx, 'vy_px_s': vy,
                         'speed_px_s': math.hypot(vx, vy),
                         'bbox': track.bbox, 'confidence': track.confidence,
                         'uncertainty_px': uncertainty, 'association_cost': float(cost),
                         'status': 'detected', 'frame': frame_index,
                         'hits': track.hits, 'missed_frames': 0})

        # Unmatched detections start new candidate tracks. Limit simultaneous
        # tracks to reduce false-positive fragmentation in a single-ball drill.
        for di, det in enumerate(detections):
            if di in matched_dets or len(self.tracks) >= self.max_tracks:
                continue
            self._start_track(det, frame_index)
            tid = self.next_id - 1
            track = self.tracks[tid]
            cx, cy = self._centre(det)
            rows.append({'track_id': tid, 'x': cx, 'y': cy,
                         'smooth_x': cx, 'smooth_y': cy,
                         'vx_px_s': 0.0, 'vy_px_s': 0.0, 'speed_px_s': 0.0,
                         'bbox': track.bbox, 'confidence': track.confidence,
                         'uncertainty_px': math.sqrt(32.0), 'association_cost': None,
                         'status': 'detected', 'frame': frame_index,
                         'hits': 1, 'missed_frames': 0})

        # Missed tracks emit predictions only. Predictions are explicitly not
        # counted as detections and are never appended to observed history.
        for tid, track in list(self.tracks.items()):
            if tid in matched_tracks or track.last_seen == frame_index:
                continue
            track.missed = frame_index - track.last_seen
            if track.missed <= self.max_age:
                state = track.kf.statePre.flatten()
                cov = track.kf.errorCovPre[:2, :2]
                # Commit the prediction as the prior for the next frame when no
                # measurement arrives; otherwise repeated misses would predict
                # from the last observed state instead of advancing in time.
                track.kf.statePost = track.kf.statePre.copy()
                track.kf.errorCovPost = track.kf.errorCovPre.copy()
                rows.append({'track_id': tid, 'x': None, 'y': None,
                             'smooth_x': float(state[0]), 'smooth_y': float(state[1]),
                             'vx_px_s': float(state[2]), 'vy_px_s': float(state[3]),
                             'speed_px_s': math.hypot(float(state[2]), float(state[3])),
                             'bbox': None, 'confidence': None,
                             'uncertainty_px': math.sqrt(max(0.0, float(np.trace(cov)))),
                             'association_cost': None, 'status': 'predicted',
                             'frame': frame_index, 'hits': track.hits,
                             'missed_frames': track.missed})
            else:
                self.tracks.pop(tid, None)
        return sorted(rows, key=lambda r: (r['status'] != 'detected', r['track_id']))
