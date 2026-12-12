#!/usr/bin/env python3
"""
Pitcher Pose Release-Gate (YOLO11n-pose 17-Keypoint Biomechanics Engine)
------------------------------------------------------------------------
Analyzes a pitching video frame-by-frame using YOLO11n-pose to lock onto the
primary pitcher (largest central person), track their 17 COCO keypoints
(shoulders, elbows, wrists, hips, knees, ankles), classify the 4 delivery phases:
  - IDLE:           standing / taking sign / hands together
  - WINDUP:         leg lift / arm cocking (wrist pulled back/low)
  - RELEASE:        peak throwing-wrist whip velocity + high extension
  - FOLLOW_THROUGH: arm decel / follow-through after release

Outputs exact `release_frame` windows so the ball speed engine NEVER starts
measuring before the pitcher actually releases the baseball.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

# COCO 17-keypoint indices
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

SKELETON_EDGES = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE),
]

DEFAULT_POSE_WEIGHTS = Path(
    r"C:\Users\user\.gemini\antigravity\scratch\pitch-private\weights\yolo11n-pose.pt"
)


@dataclass
class FramePoseState:
    frame_idx: int
    timestamp_ms: float
    phase: str  # IDLE | WINDUP | RELEASE | FOLLOW_THROUGH
    keypoints: Optional[np.ndarray]  # shape (17, 3) -> x, y, conf
    throwing_hand: str  # "R" | "L" | "?"
    wrist_speed_norm: float  # normalized by torso height per second
    wrist_above_shoulder: float  # positive when wrist is above shoulder (in torso units)
    knee_lift_norm: float  # positive when front knee lifts toward hip
    release_score: float


@dataclass
class ReleaseEvent:
    release_frame: int
    release_ms: float
    window_start_frame: int
    window_end_frame: int
    throwing_hand: str
    wrist_xy: Tuple[float, float]
    peak_score: float


class OnnxPoseDetector:
    """CPU pose inference using the same 320px model as the web camera."""

    def __init__(self, model_path: Path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def detect(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        height, width = frame.shape[:2]
        scale = min(320 / width, 320 / height)
        image = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        y = (320 - image.shape[0]) // 2
        x = (320 - image.shape[1]) // 2
        canvas = np.full((320, 320, 3), 114, dtype=np.uint8)
        canvas[y:y + image.shape[0], x:x + image.shape[1]] = image
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True)
        detections = self.session.run(None, {self.input_name: blob})[0][0].T
        detections = detections[detections[:, 4] >= 0.25]
        rectangles = detections[:, :4].copy()
        rectangles[:, :2] -= rectangles[:, 2:4] * 0.5
        kept = cv2.dnn.NMSBoxes(rectangles.tolist(), detections[:, 4].tolist(), 0.25, 0.45)
        indices = np.asarray(kept, dtype=int).reshape(-1)
        rectangles = rectangles[indices]
        rectangles[:, 2:4] += rectangles[:, :2]
        rectangles -= np.array([x, y, x, y], dtype=np.float32)
        rectangles /= scale
        points = detections[indices, 5:].reshape(-1, 17, 3).copy()
        points[:, :, 0] = (points[:, :, 0] - x) / scale
        points[:, :, 1] = (points[:, :, 1] - y) / scale
        return rectangles, points


class PitcherPoseGate:
    def __init__(self, weights_path: Path = DEFAULT_POSE_WEIGHTS, *, onnx_path: Optional[Path] = None):
        self.onnx = OnnxPoseDetector(onnx_path) if onnx_path is not None else None
        if self.onnx is not None:
            return
        # The camera uses ONNX only. Importing Torch on that path delays startup
        # and can disable the camera on systems without the optional batch backend.
        from ultralytics import YOLO

        weights_path.parent.mkdir(parents=True, exist_ok=True)
        # Ultralytics auto-downloads yolo11n-pose.pt (~6 MB) if not present
        self.model = YOLO(str(weights_path) if weights_path.exists() else "yolo11n-pose.pt")
        if not weights_path.exists() and Path("yolo11n-pose.pt").exists():
            Path("yolo11n-pose.pt").replace(weights_path)

    @staticmethod
    def _pick_pitcher(boxes_xyxy: np.ndarray, kpts: np.ndarray, w: int, h: int, distant_pitcher: bool = False) -> Optional[np.ndarray]:
        """Select the main pitcher: large foreground person closest to horizontal center."""
        if len(boxes_xyxy) == 0:
            return None
        foreground_height = float(np.max(boxes_xyxy[:, 3] - boxes_xyxy[:, 1]))
        best_idx = -1
        best_score = -1.0
        for i, box in enumerate(boxes_xyxy):
            x1, y1, x2, y2 = box
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            area_norm = (bw * bh) / max(1.0, w * h)
            cx = (x1 + x2) * 0.5 / w
            cy = (y1 + y2) * 0.5 / h
            # Pitcher is typically large in foreground (not tiny distant catcher) and near center
            if bh / h < (0.065 if distant_pitcher else 0.16) or cy < 0.15 or cy > 0.90:
                continue
            if distant_pitcher and (bh > 0.65 * foreground_height or cy > 0.67 or not 0.2 <= cx <= 0.8):
                continue
            center_bias = max(0.2, 1.0 - abs(cx - 0.48) * 1.4)
            score = area_norm * center_bias
            if score > best_score:
                best_score = score
                best_idx = i
        return kpts[best_idx] if best_idx >= 0 else None

    def infer_keypoints(self, frame: np.ndarray, distant_pitcher: bool = False) -> Optional[np.ndarray]:
        if self.onnx is not None:
            boxes, points = self.onnx.detect(frame)
        else:
            result = self.model.predict(frame, imgsz=320, conf=0.25, verbose=False)[0]
            if result.keypoints is None or result.boxes is None or len(result.boxes) == 0:
                return None
            boxes = result.boxes.xyxy.cpu().numpy()
            points = result.keypoints.data.cpu().numpy()
        h, w = frame.shape[:2]
        return self._pick_pitcher(boxes, points, w, h, distant_pitcher)

    def analyze_frames(
        self, frames: List[np.ndarray], fps: float, stride: int = 1, distant_pitcher: bool = False,
        *, frame_times_ms: Optional[Sequence[float]] = None,
    ) -> Tuple[List[FramePoseState], List[ReleaseEvent]]:
        if not frames:
            return [], []
        h, w = frames[0].shape[:2]
        raw_kpts: List[Optional[np.ndarray]] = [None] * len(frames)
        for idx in range(0, len(frames), stride):
            kp = self.infer_keypoints(frames[idx], distant_pitcher)
            stop = min(idx + stride, len(frames))
            raw_kpts[idx:stop] = [kp] * (stop - idx)
        return self.analyze_keypoints(raw_kpts, fps, w, h, frame_times_ms=frame_times_ms)

    def analyze_keypoints(
        self, raw_kpts: List[Optional[np.ndarray]], fps: float, w: int, h: int,
        *, frame_times_ms: Optional[Sequence[float]] = None,
    ) -> Tuple[List[FramePoseState], List[ReleaseEvent]]:
        times = frame_times_ms if frame_times_ms is not None else [
            i * 1000.0 / fps for i in range(len(raw_kpts))
        ]
        # Compute per-frame biomechanics for both R and L wrists to auto-detect throwing hand
        r_speeds, l_speeds = [], []
        r_above, l_above = [], []
        knee_lifts = []
        torso_heights = []

        for idx, kp in enumerate(raw_kpts):
            if kp is None:
                r_speeds.append(0.0); l_speeds.append(0.0)
                r_above.append(-1.0); l_above.append(-1.0)
                knee_lifts.append(0.0); torso_heights.append(h * 0.25)
                continue

            # Torso height reference (shoulder midpoint to hip midpoint)
            sh_y = self._mid_y(kp, L_SHOULDER, R_SHOULDER)
            hp_y = self._mid_y(kp, L_HIP, R_HIP)
            torso = max(24.0, abs(hp_y - sh_y)) if (sh_y > 0 and hp_y > 0) else h * 0.22
            torso_heights.append(torso)

            # Wrist height above shoulder (positive = wrist higher than shoulder in image, i.e. smaller y)
            ra = (kp[R_SHOULDER, 1] - kp[R_WRIST, 1]) / torso if (kp[R_WRIST, 2] > 0.25 and kp[R_SHOULDER, 2] > 0.25) else -1.0
            la = (kp[L_SHOULDER, 1] - kp[L_WRIST, 1]) / torso if (kp[L_WRIST, 2] > 0.25 and kp[L_SHOULDER, 2] > 0.25) else -1.0
            r_above.append(float(ra))
            l_above.append(float(la))

            # Knee lift (how close highest knee is to hip height)
            kl = 0.0
            if hp_y > 0:
                valid_knees = [kp[k, 1] for k in (L_KNEE, R_KNEE) if kp[k, 2] > 0.25]
                if valid_knees:
                    highest_knee_y = min(valid_knees)
                    kl = max(0.0, 1.0 - (highest_knee_y - hp_y) / max(24.0, torso * 1.1))
            knee_lifts.append(float(kl))

            # Wrist speed (torso-heights per second)
            if idx > 0 and raw_kpts[idx - 1] is not None:
                prev = raw_kpts[idx - 1]
                dt = max(0.001, (times[idx] - times[idx - 1]) / 1000.0)
                rs = (
                    math.hypot(kp[R_WRIST, 0] - prev[R_WRIST, 0], kp[R_WRIST, 1] - prev[R_WRIST, 1]) / torso / dt
                    if (kp[R_WRIST, 2] > 0.25 and prev[R_WRIST, 2] > 0.25)
                    else 0.0
                )
                ls = (
                    math.hypot(kp[L_WRIST, 0] - prev[L_WRIST, 0], kp[L_WRIST, 1] - prev[L_WRIST, 1]) / torso / dt
                    if (kp[L_WRIST, 2] > 0.25 and prev[L_WRIST, 2] > 0.25)
                    else 0.0
                )
                r_speeds.append(min(18.0, float(rs)))
                l_speeds.append(min(18.0, float(ls)))
            else:
                r_speeds.append(0.0)
                l_speeds.append(0.0)

        # Pick throwing hand = whichever wrist achieves higher high-extension whip energy
        r_energy = sum(max(0.0, s) * (1.2 if a > 0.05 else 0.3) for s, a in zip(r_speeds, r_above))
        l_energy = sum(max(0.0, s) * (1.2 if a > 0.05 else 0.3) for s, a in zip(l_speeds, l_above))
        hand = "R" if r_energy >= l_energy else "L"
        w_idx = R_WRIST if hand == "R" else L_WRIST
        speeds = r_speeds if hand == "R" else l_speeds
        aboves = r_above if hand == "R" else l_above

        # Smooth wrist speed with 3-frame moving average
        smooth_spd = [
            float(np.mean(speeds[max(0, i - 1) : min(len(speeds), i + 2)]))
            for i in range(len(speeds))
        ]

        # Compute release score per frame: high whip speed + wrist at/above shoulder
        rel_scores = []
        for i in range(len(raw_kpts)):
            height_bonus = 1.0 + max(-0.4, min(1.0, aboves[i] + 0.15))
            rel_scores.append(smooth_spd[i] * height_bonus if aboves[i] > -0.25 else smooth_spd[i] * 0.2)

        # Find distinct release peaks (separated by at least 1.5 seconds).
        # Rank candidates with a windup leg-lift bonus so a true post-leg-lift release
        # beats pre-release arm-raise or post-pitch follow-through spikes.
        def _rank_score(i: int) -> float:
            first = bisect_left(times, times[i] - 900.0)
            prev_knee = max(knee_lifts[first:i], default=0.0)
            return rel_scores[i] * (1.6 if 0.40 <= prev_knee <= 0.95 else 1.0)

        events: List[ReleaseEvent] = []
        candidates = sorted(
            [i for i in range(len(rel_scores)) if rel_scores[i] >= 1.6],
            key=_rank_score,
            reverse=True,
        )
        # Windup guard: a genuine release must be preceded by a visible windup
        # (leg lift or arm cocking motion) and cannot sit in the first ~0.2 s of the clip.
        min_windup_frames = max(3, int(round(fps * 0.1)))

        def _has_windup(peak: int) -> bool:
            if times[peak] - times[0] < 200.0:
                return False
            lo = bisect_left(times, times[peak] - 1200.0)
            hi = max(lo, peak - 2)
            count = 0
            for j in range(lo, hi):
                if raw_kpts[j] is None:
                    continue
                if knee_lifts[j] > 0.35 or smooth_spd[j] > 0.8:
                    count += 1
            return count >= min_windup_frames

        self.rejected_no_windup: List[int] = []
        chosen_peaks: List[int] = []
        for idx in candidates:
            if not all(abs(times[idx] - times[p]) >= 1500.0 for p in chosen_peaks):
                continue
            if not _has_windup(idx):
                self.rejected_no_windup.append(idx)
                continue
            chosen_peaks.append(idx)
        chosen_peaks.sort()

        for peak in chosen_peaks:
            # Fine-tune release frame: right at peak or 1 frame after peak wrist height/whip
            kp = raw_kpts[peak]
            wxy = (float(kp[w_idx, 0]), float(kp[w_idx, 1])) if kp is not None else (w * 0.5, h * 0.35)
            release_ms = times[peak]
            win_start = bisect_left(times, release_ms - 70.0)
            win_end = bisect_right(times, release_ms + 1150.0) - 1
            events.append(
                ReleaseEvent(
                    release_frame=peak,
                    release_ms=release_ms,
                    window_start_frame=win_start,
                    window_end_frame=win_end,
                    throwing_hand=hand,
                    wrist_xy=wxy,
                    peak_score=round(rel_scores[peak], 2),
                )
            )

        # Label 4 phases per frame relative to nearest release event
        states: List[FramePoseState] = []
        for i in range(len(raw_kpts)):
            phase = "IDLE"
            for ev in events:
                from_release = times[i] - ev.release_ms
                if abs(from_release) <= 70.0:
                    phase = "RELEASE"
                    break
                elif -850.0 <= from_release < 0:
                    phase = "WINDUP"
                    break
                elif 0 < from_release <= 650.0:
                    phase = "FOLLOW_THROUGH"
                    break
            if phase == "IDLE" and knee_lifts[i] > 0.45:
                phase = "WINDUP"
            states.append(
                FramePoseState(
                    frame_idx=i,
                    timestamp_ms=times[i],
                    phase=phase,
                    keypoints=raw_kpts[i],
                    throwing_hand=hand,
                    wrist_speed_norm=round(smooth_spd[i], 2),
                    wrist_above_shoulder=round(aboves[i], 2),
                    knee_lift_norm=round(knee_lifts[i], 2),
                    release_score=round(rel_scores[i], 2),
                )
            )
        return states, events

    @staticmethod
    def _mid_y(kp: np.ndarray, a: int, b: int) -> float:
        vals = [kp[k, 1] for k in (a, b) if kp[k, 2] > 0.25]
        return float(np.mean(vals)) if vals else -1.0

    @staticmethod
    def is_inside_pitcher_pants(
        state: Optional[FramePoseState], x: float, y: float, box_size: float, track_len: int
    ) -> bool:
        """Reject bright white-pants/knee reflections on foreground pitcher before a flight starts."""
        if state is None or state.keypoints is None:
            return False
        kp = state.keypoints
        sh_y = PitcherPoseGate._mid_y(kp, L_SHOULDER, R_SHOULDER)
        hp_y = PitcherPoseGate._mid_y(kp, L_HIP, R_HIP)
        if sh_y <= 0 or hp_y <= 0:
            return False
        torso = abs(hp_y - sh_y)
        if torso < 48.0:
            return False
        lower = [k for k in (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE) if kp[k, 2] > 0.25]
        if len(lower) < 2:
            return False
        xs = [float(kp[k, 0]) for k in lower]
        ys = [float(kp[k, 1]) for k in lower]
        pad_x = torso * 0.22
        if not (min(xs) - pad_x <= x <= max(xs) + pad_x and hp_y - torso * 0.05 <= y <= max(ys) + torso * 0.12):
            return False
        return track_len < 3 or box_size >= torso * 0.14


def is_distant_pitcher_pose(points: Optional[np.ndarray], image_height: int) -> bool:
    if points is None:
        return False
    shoulder = next((points[i, :2] for i in (L_SHOULDER, R_SHOULDER) if points[i, 2] >= 0.35), None)
    hip = next((points[i, :2] for i in (L_HIP, R_HIP) if points[i, 2] >= 0.35), None)
    if shoulder is None or hip is None:
        return False
    size = math.hypot(*(shoulder - hip))
    return image_height * 0.015 <= size <= image_height * 0.14


def near_pitcher_release(points: Optional[np.ndarray], x: float, y: float, image_height: int) -> bool:
    if points is None:
        return False
    for elbow_index, wrist_index in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        elbow = points[elbow_index]
        wrist = points[wrist_index]
        if min(elbow[2], wrist[2]) < 0.4:
            continue
        dx, dy = wrist[:2] - elbow[:2]
        forearm = math.hypot(dx, dy)
        if forearm < 4:
            continue
        along = max(0, min(0.7, ((x - wrist[0]) * dx + (y - wrist[1]) * dy) / (forearm * forearm)))
        tolerance = min(image_height * 0.024, max(6, forearm * 0.42))
        if math.hypot(x - wrist[0] - along * dx, y - wrist[1] - along * dy) <= tolerance:
            return True
    return False


def draw_pose_overlay(frame_bgr: np.ndarray, state: FramePoseState) -> np.ndarray:
    """Draw skeleton, throwing wrist highlight, and 4-phase badge for visual verification."""
    out = frame_bgr.copy()
    phase_colors = {
        "IDLE": (148, 163, 184),
        "WINDUP": (56, 189, 248),
        "RELEASE": (0, 68, 255),
        "FOLLOW_THROUGH": (16, 185, 129),
    }
    col = phase_colors.get(state.phase, (255, 255, 255))

    if state.keypoints is not None:
        kp = state.keypoints
        for a, b in SKELETON_EDGES:
            if kp[a, 2] > 0.25 and kp[b, 2] > 0.25:
                p1 = (int(kp[a, 0]), int(kp[a, 1]))
                p2 = (int(kp[b, 0]), int(kp[b, 1]))
                cv2.line(out, p1, p2, col, 2, cv2.LINE_AA)
        for k in range(5, 17):
            if kp[k, 2] > 0.25:
                cv2.circle(out, (int(kp[k, 0]), int(kp[k, 1])), 4, (255, 255, 255), -1, cv2.LINE_AA)
        w_idx = R_WRIST if state.throwing_hand == "R" else L_WRIST
        if kp[w_idx, 2] > 0.25:
            wx, wy = int(kp[w_idx, 0]), int(kp[w_idx, 1])
            r = 16 if state.phase == "RELEASE" else 8
            cv2.circle(out, (wx, wy), r, (0, 0, 255), 3, cv2.LINE_AA)

    cv2.rectangle(out, (12, 12), (340, 64), (15, 20, 30), -1)
    cv2.putText(
        out,
        f"f{state.frame_idx:03d} | {state.phase} ({state.throwing_hand}HP) sc={state.release_score:.1f}",
        (22, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        col,
        2,
        cv2.LINE_AA,
    )
    return out
