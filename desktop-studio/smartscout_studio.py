#!/usr/bin/env python3
"""
SmartScout AI Desktop Batch Studio (Windows High-Precision Edition)
-------------------------------------------------------------------
Processes single or multi-pitch videos (30/60/120/240fps MP4/MOV), detects the
baseball using ONNX YOLO11 (320 fast + automatic 640 high-precision fallback),
computes SmartScout physics (release speed, pitch type, vertical/horizontal break,
spin rate, efficiency, spin clock, gyro angle), and exports broadcast-grade MP4
clips with progressive 3D tapered red trajectory ribbons + 8-metric HUD cards
compatible with iPhone Photos / LINE / Instagram Reels (H.264 yuv420p faststart).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont
from checkpoint_flight import Checkpoint, measure_checkpoint_flight

try:
    from pitcher_pose_gate import PitcherPoseGate, ReleaseEvent, near_pitcher_release, is_distant_pitcher_pose
except ImportError:
    PitcherPoseGate = None  # type: ignore
    ReleaseEvent = None  # type: ignore

try:
    from temporal_ball_tracker import extract_temporal_ball_tracks, filter_dominant_releases
except ImportError:
    extract_temporal_ball_tracks = None  # type: ignore
    filter_dominant_releases = None  # type: ignore

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_320 = REPO_ROOT / "public" / "models" / "ball_yolo11n.onnx"
DEFAULT_MODEL_640 = Path(
    r"C:\Users\user\.gemini\antigravity\scratch\pitch-private\train_640_work\runs\y11s_640_r17\weights\best.onnx"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"

MAX_PITCH_SAMPLE_GAP_MS = 145.0

PITCH_COLORS = {
    "四縫線快速球": (239, 68, 68),
    "伸卡球": (249, 115, 22),
    "卡特球": (168, 85, 247),
    "滑球": (234, 179, 8),
    "曲球": (56, 189, 248),
    "指叉球": (236, 72, 153),
    "變速球": (16, 185, 129),
}


@dataclass(frozen=True)
class FpsTelemetry:
    target_fps: int
    measured_fps: float
    is_below_target: bool


def equiv_diameter(w: float, h: float) -> float:
    """計算等效直徑 sqrt(w * h)，避免高速模糊長條誤導透視尺寸比較。"""
    try:
        from blood_core_bridge import get_blood_core

        blood = get_blood_core()
        if blood is not None:
            return blood.equivalent_ball_diameter(float(w), float(h))  # type: ignore[attr-defined]
    except Exception:
        pass
    return math.sqrt(max(1.0, float(w) * float(h)))


def sanitize_video_fps(raw_fps: float) -> float:
    """防護異常 / VFR / NaN 影片幀率，夾限在 [15.0, 240.0] 區間。"""
    if not isinstance(raw_fps, (int, float)) or not math.isfinite(raw_fps) or raw_fps <= 0:
        return 30.0
    return max(15.0, min(240.0, float(raw_fps)))


def compute_fps_telemetry(timestamps_ms: Sequence[float], target_fps: int = 60) -> FpsTelemetry:
    """依據最近真實影格時間戳滑動視窗中位數間隔，計算實測 FPS 與是否低於目標。"""
    dts = [
        timestamps_ms[i] - timestamps_ms[i - 1]
        for i in range(1, len(timestamps_ms))
        if 1.0 <= (timestamps_ms[i] - timestamps_ms[i - 1]) <= 500.0
    ]
    if len(dts) < 10:
        return FpsTelemetry(target_fps=target_fps, measured_fps=float(target_fps), is_below_target=False)
    dts.sort()
    median_dt = dts[len(dts) // 2]
    measured_fps = max(1.0, min(240.0, 1000.0 / max(1.0, median_dt)))
    is_below = measured_fps > 0 and measured_fps < target_fps * 0.85
    return FpsTelemetry(target_fps=target_fps, measured_fps=round(measured_fps, 1), is_below_target=is_below)


def compute_live_buffer_maxlen(measured_fps: float) -> int:
    """即時環形緩衝上限（至少 240 幀，約容納 8 秒原生串流）。"""
    safe_fps = max(15.0, min(240.0, float(measured_fps) if math.isfinite(measured_fps) else 60.0))
    return max(240, round(safe_fps * 8))


def compute_temporal_half_frame_pad_ms(timestamps_ms: Sequence[float]) -> float:
    """三幀差分動態半幀補償：0.5 * min(33.4, median_dt)。"""
    dts = [
        timestamps_ms[i] - timestamps_ms[i - 1]
        for i in range(1, len(timestamps_ms))
        if 1.0 <= (timestamps_ms[i] - timestamps_ms[i - 1]) <= 200.0
    ]
    if not dts:
        return 16.7
    dts.sort()
    median_dt = dts[len(dts) // 2]
    return 0.5 * min(33.4, median_dt)


def is_plausible_yolo_ball(
    x: float,
    y: float,
    bw: float,
    bh: float,
    w: int,
    h: int,
    static_bins: set,
    in_pants: bool = False,
) -> bool:
    """YOLO 飛行走廊球體候選過濾（放寬高速模糊球長寬比至 4.5，同時限制短邊防燈管誤報）。"""
    if in_pants:
        return False
    if (int(x // 14), int(y // 14)) in static_bins:
        return False
    try:
        from blood_core_bridge import get_blood_core

        blood = get_blood_core()
        if blood is not None:
            return blood.is_flight_corridor_ball(  # type: ignore[attr-defined]
                float(x), float(y), float(bw), float(bh), float(w), float(h), False, 4.5
            )
    except Exception:
        pass
    if not (0 <= x < w and h * 0.08 <= y <= h * 0.78):
        return False
    if not (0 < bw <= w * 0.16 and 0 < bh <= h * 0.12):
        return False
    short_side = min(bw, bh)
    long_side = max(bw, bh)
    if short_side <= 0:
        return False
    aspect = long_side / short_side
    if aspect > 4.5:
        return False
    if aspect > 2.4 and short_side > min(min(w, h) * 0.045, 32.0):
        return False
    if (int(x // 14), int(y // 14)) in static_bins:
        return False
    if in_pants:
        return False
    return True


@dataclass
class Detection:
    frame_idx: int
    timestamp_ms: float
    x: float
    y: float
    width: float
    height: float
    confidence: float
    flight_timestamp_offset_ms: Optional[float] = None


@dataclass
class PitchResult:
    source_video: str
    pitch_index: int
    output_video: str
    speed_kmh: float
    plate_speed_kmh: float
    pitch_type: str
    vertical_break_cm: float
    horizontal_break_cm: float
    total_spin_rpm: Optional[int]
    active_spin_rpm: Optional[int]
    efficiency_pct: Optional[int]
    spin_direction: Optional[str]
    gyro_degree: Optional[int]
    is_strike: bool
    flight_time_ms: float
    detection_count: int
    start_frame: int
    end_frame: int
    model_used: str
    ribbon_start: Tuple[float, float]
    ribbon_ctrl: Tuple[float, float]
    ribbon_end: Tuple[float, float]


class OnnxBallDetector:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, min(8, (cv2.getNumberOfCPUs() or 4)))
        self.session = ort.InferenceSession(
            str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_size = int(shape[2]) if isinstance(shape[2], int) else 320

    def detect_topk(
        self, frame_bgr: np.ndarray, conf_thresh: float = 0.20, max_k: int = 8
    ) -> List[Tuple[float, float, float, float, float]]:
        h, w = frame_bgr.shape[:2]
        size = self.input_size
        scale = min(size / w, size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        dx, dy = (size - nw) // 2, (size - nh) // 2
        canvas[dy : dy + nh, dx : dx + nw] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
        out = self.session.run(None, {self.input_name: tensor})[0][0]
        scores = out[4]
        idxs = np.where(scores >= conf_thresh)[0]
        if len(idxs) == 0:
            return []
        order = idxs[np.argsort(scores[idxs])[::-1]]
        sx, sy = w / nw, h / nh
        picked: List[Tuple[float, float, float, float, float]] = []
        for i in order:
            sc = float(scores[i])
            cx = float((out[0, i] - dx) * sx)
            cy = float((out[1, i] - dy) * sy)
            bw = float(out[2, i] * sx)
            bh = float(out[3, i] * sy)
            if not (0.08 * h <= cy <= 0.78 * h and bw <= w * 0.16 and bh <= h * 0.12):
                continue
            if any(math.hypot(cx - px, cy - py) < max(18.0, w * 0.03) for px, py, *_ in picked):
                continue
            picked.append((cx, cy, bw, bh, sc))
            if len(picked) >= max_k:
                break
        return picked


def clean_and_smooth_track(track: List[Detection], video_width: int) -> List[Detection]:
    if len(track) < 4:
        return track
    max_step = max(24.0, video_width * 0.16)
    cleaned = [track[0]]
    for i in range(1, len(track) - 1):
        prev = cleaned[-1]
        curr = track[i]
        nxt = track[i + 1]
        dt_total = max(1.0, nxt.timestamp_ms - prev.timestamp_ms)
        alpha = (curr.timestamp_ms - prev.timestamp_ms) / dt_total
        ix = prev.x + (nxt.x - prev.x) * alpha
        iy = prev.y + (nxt.y - prev.y) * alpha
        dev = math.hypot(curr.x - ix, curr.y - iy)
        step = math.hypot(curr.x - prev.x, curr.y - prev.y)
        if dev <= max_step * 0.65 and step <= max_step:
            cleaned.append(curr)
    last = track[-1]
    if math.hypot(last.x - cleaned[-1].x, last.y - cleaned[-1].y) <= max_step:
        cleaned.append(last)
    return cleaned if len(cleaned) >= 4 else track


def is_persistent_background(observations: List[Tuple[float, float, float, float]]) -> bool:
    """A stable light persists in both position and size; a shrinking ball can stay in one cell."""
    if len(observations) < 6 or observations[-1][0] - observations[0][0] < 450:
        return False
    trim = len(observations) // 10

    def bounds(column: int):
        vals = sorted(sample[column] for sample in observations)
        return vals[-1 - trim] - vals[trim], vals[len(vals) // 2]

    x_spread, _ = bounds(1)
    y_spread, _ = bounds(2)
    size_spread, median_size = bounds(3)
    return math.hypot(x_spread, y_spread) <= 4 and size_spread <= max(2, median_size * 0.24)


def has_isolated_endpoint_jump(track: List[Detection], short_side: int) -> bool:
    if len(track) < 8:
        return False
    steps = [math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(track, track[1:])]
    largest = max(steps)
    if largest < short_side * 0.018 or largest not in (steps[0], steps[-1]):
        return False
    still = sum(step <= max(2.0, short_side * 0.004) for step in steps)
    return still >= len(steps) - 2


def estimate_pitch_segments(
    dets: List[Detection],
    w: int,
    h: int,
    distance_m: float = 18.44,
    extension_m: float = 1.75,
    camera_angle: str = "behind_pitcher",
    adjust_for_sparse_detections: bool = True,
) -> List[Tuple[List[Detection], float, float]]:
    """Mirror of TypeScript estimateAutomaticPitchFlight (finalized segment-aware)."""
    if len(dets) < 6:
        return []
    # Keep size-changing observations near the optical axis, even across consecutive detections.
    dets = [
        d for d in dets if not is_persistent_background([
            (o.timestamp_ms, o.x, o.y, max(o.width, o.height))
            for o in dets if abs(o.x - d.x) <= 2.5 and abs(o.y - d.y) <= 2.5
        ])
    ]
    if len(dets) < 6:
        return []

    flight_dist = distance_m - extension_m
    pts = [(d.x / w, d.y / h) for d in dets]
    steps = []
    for i in range(len(dets) - 1):
        dt = dets[i + 1].timestamp_ms - dets[i].timestamp_ms
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        step_px = math.hypot(dets[i + 1].x - dets[i].x, dets[i + 1].y - dets[i].y)
        valid = (
            0 < dt <= MAX_PITCH_SAMPLE_GAP_MS
            and step_px <= w * 0.22
            and dets[i].confidence >= 0.12
            and dets[i + 1].confidence >= 0.12
        )
        rate = math.hypot(dx, dy) / dt if dt > 0 else 0.0
        steps.append((dx, dy, dt, valid, rate))

    def depth_stat(idx: int) -> bool:
        return 0 <= idx < len(steps) and steps[idx][3] and steps[idx][4] < 0.000038

    found: List[Tuple[List[Detection], float, float]] = []
    seg_start = 0
    for i in range(len(steps) + 1):
        is_break = i == len(steps) or not steps[i][3]
        if not is_break:
            continue
        seg_end = i
        if seg_end - seg_start >= 5:
            s, e = seg_start, seg_end
            while s < e and depth_stat(s):
                s += 1
            while e > s and depth_stat(e - 1):
                e -= 1
            # 濾除出手前拉臂／蓄力回擺幀，對齊真正出手瞬間（保留高拋彩虹球上升段）
            if e - s >= 5:
                dir_x = pts[e][0] - pts[s][0]
                dir_y = pts[e][1] - pts[s][1]
                dir_len = math.hypot(dir_x, dir_y)
                if dir_len >= 0.012:
                    while e - s >= 5 and (steps[s][0] * dir_x + steps[s][1] * dir_y) / dir_len < -0.004:
                        is_rainbow_rise = steps[s][1] < 0 and abs(steps[s][0]) <= abs(steps[s][1]) * 1.4
                        if is_rainbow_rise:
                            break
                        s += 1
            if e - s >= 5:
                d_first, d_last = dets[s], dets[e]
                early_szs = [equiv_diameter(dets[k].width, dets[k].height) for k in range(s, min(e + 1, s + 3))]
                late_szs = [equiv_diameter(dets[k].width, dets[k].height) for k in range(max(s, e - 2), e + 1)]
                size_ratio = max(max(early_szs) / max(1.0, min(late_szs)), max(late_szs) / max(1.0, min(early_szs)))
                span = math.hypot(pts[e][0] - pts[s][0], pts[e][1] - pts[s][1])
                arc_span = max(math.hypot(pts[k][0] - pts[s][0], pts[k][1] - pts[s][1]) for k in range(s, e + 1))
                eff_span = max(span, arc_span)
                has_end_stop = e < seg_end or size_ratio >= 1.30 or (span >= 0.14 and (e - s) >= 7)
                is_depth = size_ratio >= 1.30 and eff_span >= 0.014
                is_approaching = camera_angle != "behind_catcher" or np.mean(late_szs) >= np.mean(early_szs) * 1.12
                is_oblique = span >= 0.14 and (size_ratio >= 1.12 or (e - s) >= 7)
                # 稀疏掉幀 1 幀補偵測：30fps 區間嚴守 33.37ms，僅當高幀率 (median_dt <= 22ms) 依實際幀距縮放
                seg_dts = sorted(steps[k][2] for k in range(s, e) if steps[k][2] > 0)
                seg_median_dt = seg_dts[len(seg_dts) // 2] if seg_dts else 33.37
                if seg_median_dt <= 22.0:
                    sparse_pad_ms = min(33.37, seg_median_dt)
                    sparse_gap_thresh = seg_median_dt * 1.65
                else:
                    sparse_pad_ms = 33.37
                    sparse_gap_thresh = 45.0
                rel_pad = sparse_pad_ms if adjust_for_sparse_detections and s == seg_start and steps[s][2] > sparse_gap_thresh else 0.0
                cat_pad = (
                    sparse_pad_ms
                    if adjust_for_sparse_detections and e == seg_end and steps[e - 1][2] > sparse_gap_thresh and size_ratio >= 1.50
                    else 0.0
                )
                # 亞幀進手套端點修正：若最後一步位移明顯小於前一步，扣除球已停在捕手手套內的死時間
                sub_catch_trim = 0.0
                if e - s >= 3:
                    d_last_step = math.hypot(dets[e].x - dets[e - 1].x, dets[e].y - dets[e - 1].y)
                    d_prev_step = math.hypot(dets[e - 1].x - dets[e - 2].x, dets[e - 1].y - dets[e - 2].y)
                    dt_last = dets[e].timestamp_ms - dets[e - 1].timestamp_ms
                    dt_prev = dets[e - 1].timestamp_ms - dets[e - 2].timestamp_ms
                    if d_prev_step > 1.0 and dt_prev > 0 and 0 < dt_last <= 50.0:
                        speed_ratio = (d_last_step / dt_last) / (d_prev_step / dt_prev)
                        if speed_ratio < 0.85:
                            sub_catch_trim = dt_last * (1.0 - speed_ratio) * 0.65
                flight_ms = d_last.timestamp_ms - d_first.timestamp_ms - rel_pad - cat_pad - sub_catch_trim
                if 320.0 <= flight_ms <= 920.0:
                    spd = (flight_dist * 3600.0) / flight_ms / 0.955
                    seg_dets = dets[s : e + 1]
                    mean_conf = sum(d.confidence for d in seg_dets) / max(1, len(seg_dets))
                    if (is_approaching and (is_depth or is_oblique) and has_end_stop and mean_conf >= 0.24
                            and 45.0 <= spd <= 165.0 and not has_isolated_endpoint_jump(seg_dets, min(w, h))):
                        seg_dets[0] = replace(d_first, flight_timestamp_offset_ms=rel_pad)
                        seg_dets[-1] = replace(d_last, flight_timestamp_offset_ms=-cat_pad - sub_catch_trim)
                        found.append((seg_dets, round(flight_ms, 1), round(spd, 1)))
        seg_start = i + 1
    return found


def classify_pitch_type(speed_kmh: float, hb_cm: float, vb_cm: float) -> str:
    abs_hb = abs(hb_cm)
    if speed_kmh < 112 and vb_cm <= -12:
        return "曲球"
    if abs_hb >= 16 and vb_cm <= 14 and speed_kmh < 132:
        return "滑球"
    if vb_cm <= -10 and abs_hb < 12 and speed_kmh >= 112:
        return "指叉球"
    if speed_kmh < 118 and hb_cm >= 8 and vb_cm < 16:
        return "變速球"
    if speed_kmh >= 118 and hb_cm >= 14 and vb_cm < 24:
        return "伸卡球"
    if speed_kmh >= 118 and hb_cm <= -10 and vb_cm >= 8:
        return "卡特球"
    return "四縫線快速球"


def spin_axis_to_clock(deg: float) -> str:
    minutes = math.floor((deg % 360.0) * 2 + 0.5)
    quarter_hours = math.floor(minutes / 15 + 0.5) % 48
    hours, minutes = divmod(quarter_hours * 15, 60)
    return f"{hours or 12:02d}:{minutes:02d}"

def compute_metrics(
    raw_track: List[Detection],
    flight_ms: float,
    speed_kmh: float,
    w: int,
    h: int,
    camera_angle: str,
) -> dict:
    track = clean_and_smooth_track(raw_track, w)
    first, last = track[0], track[-1]
    # 依 2D 弦長投影 u = 0.5 插值求「空間中點」，消除投手後方透視減速導致的假水平偏移
    chord_dx = last.x - first.x
    chord_dy = last.y - first.y
    chord_len2 = chord_dx * chord_dx + chord_dy * chord_dy
    mid_x = track[len(track) // 2].x
    mid_y = track[len(track) // 2].y
    mid_ts = track[len(track) // 2].timestamp_ms
    if chord_len2 >= 16.0:
        projs = [((p.x - first.x) * chord_dx + (p.y - first.y) * chord_dy) / chord_len2 for p in track]
        found_interp = False
        for i in range(len(projs) - 1):
            if projs[i] <= 0.5 <= projs[i + 1]:
                alpha = max(0.0, min(1.0, (0.5 - projs[i]) / max(1e-6, projs[i + 1] - projs[i])))
                mid_x = track[i].x + (track[i + 1].x - track[i].x) * alpha
                mid_y = track[i].y + (track[i + 1].y - track[i].y) * alpha
                mid_ts = track[i].timestamp_ms + (track[i + 1].timestamp_ms - track[i].timestamp_ms) * alpha
                found_interp = True
                break
        if not found_interp:
            best_i = min(range(len(projs)), key=lambda idx: abs(projs[idx] - 0.5))
            mid_x, mid_y = track[best_i].x, track[best_i].y
            mid_ts = track[best_i].timestamp_ms

    sx, sy = first.x / w, first.y / h
    ex, ey = last.x / w, last.y / h
    cx = max(0.0, min(1.0, 2 * mid_x / w - (sx + ex) / 2))
    cy = max(0.0, min(1.0, 2 * mid_y / h - (sy + ey) / 2))

    behind_pitcher = camera_angle == "behind_pitcher"
    line_mid_x = (first.x + last.x) * 0.5
    line_mid_y = (first.y + last.y) * 0.5
    px_to_cm = 86.0 / max(110.0, w * 0.2)
    sign_x = -1.0 if behind_pitcher else 1.0
    raw_hb = (mid_x - line_mid_x) * px_to_cm * sign_x * 1.8
    start_offset = raw_track[0].flight_timestamp_offset_ms
    end_offset = raw_track[-1].flight_timestamp_offset_ms
    flight_start_ms = raw_track[0].timestamp_ms + (start_offset or 0.0)
    flight_end_ms = raw_track[-1].timestamp_ms + (end_offset or 0.0)
    clock_duration_ms = flight_end_ms - flight_start_ms
    flight_sec = (clock_duration_ms if start_offset is not None and end_offset is not None else flight_ms) / 1000.0
    gravity_sag_cm = 0.125 * 981.0 * flight_sec * flight_sec
    observed_arc_cm = (line_mid_y - mid_y) * px_to_cm * 1.6
    t = max(0.0, min(1.0, (mid_ts - flight_start_ms) / max(1.0, clock_duration_ms)))
    gravity_at_midpoint = gravity_sag_cm * 4 * t * (1 - t)
    raw_vb = (gravity_at_midpoint - observed_arc_cm) * 1.35 + 18.0
    is_lob = speed_kmh < 112 and flight_sec >= 0.57 and observed_arc_cm >= max(12, gravity_at_midpoint * 0.75)

    hb_cm = round(max(-58.0, min(58.0, raw_hb)), 1)
    vb_cm = round(max(-58.0, min(68.0, raw_vb)), 1)
    plate_x = round(max(-42.0, min(42.0, (ex - 0.48) * 140.0)), 1)
    plate_y = round(max(25.0, min(130.0, 76.0 - (ey - 0.50) * 120.0)), 1)
    is_strike = abs(plate_x) <= 21.6 and abs(plate_y - 76.0) <= 30.0

    pitch_type = "高拋球" if is_lob else classify_pitch_type(speed_kmh, hb_cm, vb_cm)
    efficiency_by_pitch = {"四縫線快速球": 94, "伸卡球": 89, "變速球": 86, "曲球": 79}
    eff_pct = efficiency_by_pitch.get(pitch_type, 58)
    total_break = math.hypot(hb_cm, vb_cm)
    est_active_spin = math.floor(max(950, min(2750, total_break * 36 + speed_kmh * 5.2)) + 0.5)
    total_spin = math.floor(max(1450, min(3150, est_active_spin / (eff_pct / 100))) + 0.5)
    active_spin = math.floor(total_spin * (eff_pct / 100) + 0.5)
    gyro_deg = math.floor(math.degrees(math.acos(eff_pct / 100)) + 0.5)
    axis_deg = math.floor(math.degrees(math.atan2(vb_cm, hb_cm)) + 0.5)
    spin_clock = spin_axis_to_clock(90 - axis_deg)
    plate_speed = round(speed_kmh * 0.916, 1)

    return {
        "track": track,
        "plate_speed_kmh": plate_speed,
        "vertical_break_cm": vb_cm,
        "horizontal_break_cm": hb_cm,
        "total_spin_rpm": None if is_lob else total_spin,
        "active_spin_rpm": None if is_lob else active_spin,
        "efficiency_pct": None if is_lob else eff_pct,
        "spin_direction": None if is_lob else spin_clock,
        "gyro_degree": None if is_lob else gyro_deg,
        "is_strike": is_strike,
        "pitch_type": pitch_type,
        "ribbon_start": (sx, sy),
        "ribbon_ctrl": (cx, cy),
        "ribbon_end": (ex, ey),
    }


def load_cjk_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [r"C:\Windows\Fonts\msjhbd.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msjh.ttc"]
        if bold
        else [r"C:\Windows\Fonts\msjh.ttc", r"C:\Windows\Fonts\msyh.ttc"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_tapered_ribbon(
    frame_bgr: np.ndarray,
    start_norm: Tuple[float, float],
    ctrl_norm: Tuple[float, float],
    end_norm: Tuple[float, float],
    progress: float,
    color_rgb: Tuple[int, int, int],
    camera_angle: str,
) -> np.ndarray:
    if progress <= 0.02:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    steps = max(8, int(round(36 * progress)))
    p0 = np.array([start_norm[0] * w, start_norm[1] * h], dtype=np.float32)
    p1 = np.array([ctrl_norm[0] * w, ctrl_norm[1] * h], dtype=np.float32)
    p2 = np.array([end_norm[0] * w, end_norm[1] * h], dtype=np.float32)

    scale_dim = min(w, h) / 720.0
    behind_pitcher = camera_angle == "behind_pitcher"
    start_r = (22.0 if behind_pitcher else 5.0) * scale_dim
    end_r = (4.5 if behind_pitcher else 22.0) * scale_dim

    pts = []
    radii = []
    for i in range(steps + 1):
        t = (i / steps) * min(1.0, progress)
        inv = 1.0 - t
        pt = inv * inv * p0 + 2 * inv * t * p1 + t * t * p2
        pts.append(pt)
        radii.append(start_r + (end_r - start_r) * t)

    def build_poly(radius_mul: float) -> np.ndarray:
        left_pts = []
        right_pts = []
        for idx, pt in enumerate(pts):
            if idx == 0:
                tang = pts[1] - pts[0]
            elif idx == len(pts) - 1:
                tang = pts[-1] - pts[-2]
            else:
                tang = pts[idx + 1] - pts[idx - 1]
            norm_len = float(np.hypot(tang[0], tang[1])) + 1e-6
            nx, ny = -tang[1] / norm_len, tang[0] / norm_len
            r = radii[idx] * radius_mul
            left_pts.append([pt[0] + nx * r, pt[1] + ny * r])
            right_pts.append([pt[0] - nx * r, pt[1] - ny * r])
        poly = np.array(left_pts + right_pts[::-1], dtype=np.int32)
        return poly

    bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
    out = frame_bgr.copy()

    # Outer soft glow
    glow_layer = out.copy()
    cv2.fillPoly(glow_layer, [build_poly(1.75)], bgr, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(glow_layer, 0.28, out, 0.72, 0)

    # Rich solid tapered body
    body_layer = out.copy()
    cv2.fillPoly(body_layer, [build_poly(1.0)], bgr, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(body_layer, 0.86, out, 0.14, 0)

    # Bright specular inner core
    core_layer = out.copy()
    core_bgr = (min(255, bgr[0] + 90), min(255, bgr[1] + 90), min(255, bgr[2] + 90))
    cv2.fillPoly(core_layer, [build_poly(0.36)], core_bgr, lineType=cv2.LINE_AA)
    out = cv2.addWeighted(core_layer, 0.55, out, 0.45, 0)

    # Glowing ball head at tip
    tip = (int(round(pts[-1][0])), int(round(pts[-1][1])))
    tip_r = max(3, int(round(radii[-1] * 1.15)))
    cv2.circle(out, tip, tip_r + 3, bgr, -1, cv2.LINE_AA)
    cv2.circle(out, tip, max(2, tip_r - 1), (255, 255, 255), -1, cv2.LINE_AA)
    return out


def render_hud_card(w: int, h: int, res: PitchResult) -> Image.Image:
    """Render SmartScout dark translucent 8-metric HUD card as an RGBA PIL overlay."""
    card_w = min(int(w * 0.92), max(420, int(w * 0.78)))
    scale = card_w / 540.0
    card_h = int(176 * scale)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    x0 = (w - card_w) // 2
    y0 = h - card_h - int(22 * scale)
    radius = int(18 * scale)

    # Dark frosted glass card + subtle border
    draw.rounded_rectangle(
        [x0, y0, x0 + card_w, y0 + card_h],
        radius=radius,
        fill=(12, 16, 24, 210),
        outline=(255, 255, 255, 42),
        width=max(1, int(1.5 * scale)),
    )

    accent = PITCH_COLORS.get(res.pitch_type, (239, 68, 68))
    # Top accent bar + pitch badge
    f_speed = load_cjk_font(int(34 * scale), bold=True)
    f_unit = load_cjk_font(int(14 * scale), bold=True)
    f_badge = load_cjk_font(int(14 * scale), bold=True)
    f_lbl = load_cjk_font(int(11 * scale), bold=False)
    f_val = load_cjk_font(int(16 * scale), bold=True)

    pad_x = int(18 * scale)
    top_y = y0 + int(12 * scale)

    # Speed readout on left
    spd_txt = f"{res.speed_kmh:.1f}"
    draw.text((x0 + pad_x, top_y - int(4 * scale)), spd_txt, font=f_speed, fill=(255, 255, 255, 255))
    spd_bbox = draw.textbbox((x0 + pad_x, top_y - int(4 * scale)), spd_txt, font=f_speed)
    draw.text((spd_bbox[2] + int(6 * scale), top_y + int(14 * scale)), "km/h", font=f_unit, fill=(185, 198, 218, 230))

    # Pitch type pill + strike indicator on right
    pill_txt = f"● {res.pitch_type}"
    pb = draw.textbbox((0, 0), pill_txt, font=f_badge)
    pw = (pb[2] - pb[0]) + int(22 * scale)
    ph = int(28 * scale)
    px = x0 + card_w - pad_x - pw
    py = top_y + int(4 * scale)
    draw.rounded_rectangle([px, py, px + pw, py + ph], radius=int(14 * scale), fill=(*accent, 52), outline=(*accent, 210), width=1)
    draw.text((px + int(11 * scale), py + int(4 * scale)), pill_txt, font=f_badge, fill=(255, 255, 255, 255))

    # Divider line
    div_y = y0 + int(56 * scale)
    draw.line([(x0 + pad_x, div_y), (x0 + card_w - pad_x, div_y)], fill=(255, 255, 255, 30), width=1)

    # 8-metric 2x4 grid
    metrics = [
        ("進壘速度", f"{res.plate_speed_kmh:.1f} km/h"),
        ("垂直變化", f"{res.vertical_break_cm:+.1f} cm"),
        ("水平變化", f"{res.horizontal_break_cm:+.1f} cm"),
        ("總轉速", f"{res.total_spin_rpm} rpm" if res.total_spin_rpm is not None else "未測得"),
        ("有效轉速", f"{res.active_spin_rpm} rpm" if res.active_spin_rpm is not None else "未測得"),
        ("旋轉效率", f"{res.efficiency_pct}%" if res.efficiency_pct is not None else "未測得"),
        ("旋轉方向", f"{res.spin_direction}" if res.spin_direction is not None else "未測得"),
        ("陀螺角度", f"{res.gyro_degree}°" if res.gyro_degree is not None else "未測得"),
    ]
    col_w = (card_w - pad_x * 2) / 4.0
    row_h = int(52 * scale)
    for idx, (label, val) in enumerate(metrics):
        row = idx // 4
        col = idx % 4
        cx = int(x0 + pad_x + col * col_w)
        cy = div_y + int(10 * scale) + row * row_h
        draw.text((cx, cy), label, font=f_lbl, fill=(148, 163, 184, 225))
        draw.text((cx, cy + int(16 * scale)), val, font=f_val, fill=(248, 250, 252, 255))

    return overlay


def composite_rgba_onto_bgr(frame_bgr: np.ndarray, overlay_rgba: Image.Image) -> np.ndarray:
    arr = np.array(overlay_rgba)
    alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
    ov_bgr = arr[:, :, [2, 1, 0]].astype(np.float32)
    out = frame_bgr.astype(np.float32) * (1.0 - alpha) + ov_bgr * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def export_pitch_clip(
    video_path: Path,
    res: PitchResult,
    fps: float,
    camera_angle: str,
    slowmo: float,
    out_mp4: Path,
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    pre_frames = int(round(fps * 0.55))
    post_frames = int(round(fps * 0.85))
    clip_start = max(0, res.start_frame - pre_frames)
    clip_end = min(total_frames - 1, res.end_frame + post_frames)

    hud_overlay = render_hud_card(w, h, res)
    accent = PITCH_COLORS.get(res.pitch_type, (239, 68, 68))

    out_fps = max(15.0, fps * slowmo)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        raw_tmp = Path(tf.name)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_tmp), fourcc, out_fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, clip_start)
    span_frames = max(1, res.end_frame - res.start_frame)
    for fidx in range(clip_start, clip_end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if fidx >= res.start_frame:
            prog = min(1.0, (fidx - res.start_frame) / span_frames)
            frame = draw_tapered_ribbon(
                frame, res.ribbon_start, res.ribbon_ctrl, res.ribbon_end, prog, accent, camera_angle
            )
            if fidx >= res.end_frame - 1:
                frame = composite_rgba_onto_bgr(frame, hud_overlay)
        writer.write(frame)

    writer.release()
    cap.release()

    # Re-encode with FFmpeg to universal H.264 yuv420p + faststart (iPhone/LINE/Reels ready)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(raw_tmp),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    raw_tmp.unlink(missing_ok=True)


def scan_video(
    video_path: Path,
    det_320: Optional[OnnxBallDetector],
    det_640: Optional[OnnxBallDetector],
    distance_m: float,
    camera_angle: str,
    prefer_640: bool,
    pose_gate: Optional["PitcherPoseGate"] = None,
) -> Tuple[List[Tuple[List[Detection], float, float]], float, int, int, str]:
    cap = cv2.VideoCapture(str(video_path))
    fps = sanitize_video_fps(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Keep the established full-clip analysis for the ordinary single-pitch workflow.
    # Read long clips in bounded overlapping windows so memory is independent of video duration.
    window_size = max(1, round(fps * 12))
    overlap = max(1, round(fps * 1.5))
    frames = []
    frame_times_ms = []
    previous_time_ms = None
    found = []
    labels = set()
    origin = 0
    try:
        while True:
            ret, frame = cap.read()
            if ret:
                pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if not math.isfinite(pts_ms) or pts_ms < 0 or (previous_time_ms is not None and pts_ms <= previous_time_ms):
                    pts_ms = 0.0 if previous_time_ms is None else previous_time_ms + 1000.0 / fps
                previous_time_ms = pts_ms
                frames.append(frame)
                frame_times_ms.append(pts_ms)
            if len(frames) < window_size and ret:
                continue
            if frames:
                offset_ms = frame_times_ms[0]
                window_times_ms = [ts - offset_ms for ts in frame_times_ms]
                pitches, _, _, _, label = _scan_frames(
                    frames, fps, w, h, det_320, det_640, distance_m, camera_angle, prefer_640,
                    pose_gate, window_times_ms,
                )
                for detections, flight_ms, speed in pitches:
                    if origin or offset_ms:
                        detections = [
                            replace(d, frame_idx=d.frame_idx + origin, timestamp_ms=d.timestamp_ms + offset_ms)
                            for d in detections
                        ]
                    duplicate = next((i for i, (old, _, _) in enumerate(found)
                                      if abs(detections[-1].timestamp_ms - old[-1].timestamp_ms) < 1050
                                      or abs(detections[0].timestamp_ms - old[0].timestamp_ms) < 1050), None)
                    if duplicate is not None:
                        if len(detections) > len(found[duplicate][0]):
                            found[duplicate] = (detections, flight_ms, speed)
                        continue
                    found.append((detections, flight_ms, speed))
                    labels.add(label)
            if not ret:
                break
            origin += len(frames) - overlap
            frames = frames[-overlap:]
            frame_times_ms = frame_times_ms[-overlap:]
    finally:
        cap.release()
    found.sort(key=lambda item: item[0][-1].timestamp_ms)
    return found, fps, w, h, " / ".join(sorted(labels)) or "none"


def _distant_pitcher_pose(frame, pose_gate, mound_columns):
    h, w = frame.shape[:2]
    top, bottom = round(h * 0.12), round(h * 0.55)
    mound_width = max(1, round(w * 0.268))
    for column, left_fraction in enumerate(mound_columns):
        left = round(w * left_fraction)
        candidate = pose_gate.infer_keypoints(frame[top:bottom, left:left + mound_width])
        if is_distant_pitcher_pose(candidate, h):
            mound_columns.insert(0, mound_columns.pop(column))
            return candidate + np.array([left, top, 0], dtype=np.float32)
    points = pose_gate.infer_keypoints(frame, distant_pitcher=True)
    return points if is_distant_pitcher_pose(points, h) else None


def _scan_frames(
    frames: List[np.ndarray], fps: float, w: int, h: int,
    det_320: Optional[OnnxBallDetector], det_640: Optional[OnnxBallDetector],
    distance_m: float, camera_angle: str, prefer_640: bool, pose_gate: Optional["PitcherPoseGate"],
    window_times_ms: List[float], *, pose_scan=None, pose_stride: int = 1, require_catcher: bool = False,
    quick_scan: bool = False,
) -> Tuple[List[Tuple[List[Detection], float, float]], float, int, int, str]:
    allowed_frames: Optional[set[int]] = None
    pose_states = None
    release_events = None
    # 捕手後方視角前景為捕手／主審而非投手，不套用前景投手動作閘門
    if pose_gate is not None and frames and camera_angle == "behind_pitcher":
        pose_states, release_events = pose_scan if pose_scan is not None else pose_gate.analyze_frames(
            frames, fps, stride=pose_stride, frame_times_ms=window_times_ms,
        )
        rejected = getattr(pose_gate, "rejected_no_windup", [])
        if rejected:
            print(f"  [投手動作閘門] 排除無準備動作的假出手: {', '.join(f'f{r}' for r in sorted(rejected))}", flush=True)
        if not release_events:
            print("  [投手動作閘門] 未偵測到明確出手，改用全片段搜尋（含軌跡物理過濾）", flush=True)
        if release_events:
            strong = (
                filter_dominant_releases(release_events, fps)
                if filter_dominant_releases is not None
                else ([e for e in release_events if e.peak_score >= 3.5] or release_events)
            )
            allowed_frames = set()
            for ev in strong:
                start = ev.window_start_frame
                if (len(frames) - 1 - ev.release_frame) / fps < 0.45:
                    # A cropped replay can make the follow-through look like a late release.
                    # Include earlier detections while keeping the ball and trajectory filters.
                    start = max(0, start - round(0.9 * fps))
                    print(f"  [投手動作閘門] 第 {ev.release_frame} 幀接近片尾，搜尋提前至第 {start} 幀", flush=True)
                allowed_frames.update(range(start, ev.window_end_frame + 1))
            ev_summary = ", ".join(f"f{e.release_frame}({e.throwing_hand}HP)" for e in strong)
            print(f"  [投手動作閘門] 鎖定出手窗口: {ev_summary}（以棒球模型和軌跡條件確認）", flush=True)

    catcher_keypoints = {}
    if camera_angle == "behind_catcher" and pose_gate is not None and len(frames) <= 300:
        if pose_scan is None:
            mound_columns = [0.37, 0.57, 0.17]
            sampled = {index: _distant_pitcher_pose(frames[index], pose_gate, mound_columns)
                       for index in range(0, len(frames), max(2, pose_stride))}
            pose_scan = pose_gate.analyze_keypoints(
                [sampled[index - index % max(2, pose_stride)] for index in range(len(frames))], fps, w, h,
                frame_times_ms=window_times_ms,
            )
        pose_states, release_events = pose_scan

    def reaches_catcher(
        frame_index: int, x: float, y: float, wrist_radius: float = 0.55, *, crop_background: bool = False
    ) -> bool:
        if pose_gate is None:
            return False
        arrival_ms = window_times_ms[frame_index]
        start = bisect_left(window_times_ms, arrival_ms - 145)
        stop = bisect_right(window_times_ms, arrival_ms + 30)
        # The glove may already have folded away by the last tracked blob.
        nearby = sorted(range(start, stop), key=lambda index: abs(window_times_ms[index] - (arrival_ms - 35)))
        crop_side = max(1, round(min(w, h) * 0.24))
        crop_x = max(0, min(w - crop_side, round(x - crop_side / 2)))
        crop_y = max(0, min(h - crop_side, round(y - crop_side / 2)))
        cropped = (require_catcher or crop_background) and camera_angle == "behind_pitcher"
        for index in nearby[:6]:
            if cropped and pose_states is not None:
                foreground = pose_states[index].keypoints
                if foreground is not None:
                    visible = foreground[foreground[:, 2] >= 0.25, :2]
                    if len(visible) >= 4:
                        low = np.min(visible, axis=0)
                        high = np.max(visible, axis=0)
                        padding = float(np.max(high - low)) * 0.13
                        if low[0] - padding <= x <= high[0] + padding and low[1] - padding <= y <= high[1] + padding:
                            continue
            key = (index, crop_x, crop_y) if cropped else index
            if key not in catcher_keypoints:
                frame = frames[index]
                if cropped:
                    frame = frame[crop_y:crop_y + crop_side, crop_x:crop_x + crop_side]
                catcher_keypoints[key] = pose_gate.infer_keypoints(frame)
            points = catcher_keypoints[key]
            if points is None:
                continue
            shoulder = next((points[i, :2] for i in (5, 6) if points[i, 2] >= 0.25), None)
            hip = next((points[i, :2] for i in (11, 12) if points[i, 2] >= 0.25), None)
            if shoulder is None or hip is None:
                continue
            torso = math.hypot(*(shoulder - hip))
            point_x = x - crop_x if cropped else x
            point_y = y - crop_y if cropped else y
            if torso >= (crop_side if cropped else h) * 0.055 and any(
                points[i, 2] >= 0.25 and math.hypot(points[i, 0] - point_x, points[i, 1] - point_y) <= torso * wrist_radius
                for i in (9, 10)
            ):
                return True
        return False

    def reject_unverified_endpoint(segment: Tuple[List[Detection], float, float]) -> bool:
        end = segment[0][-1]
        if camera_angle == "behind_catcher" and pose_gate is not None:
            # 捕手視角僅在成功偵測到遠端投手出手事件時做軟核對；若遠端投手過小漏偵測，仍放行通過物理檢驗的逼近球路
            if release_events and pose_states is not None:
                start = segment[0][0]
                has_release = any(
                    -100 <= start.timestamp_ms - event.release_ms <= 150
                    and math.hypot(start.x - event.wrist_xy[0], start.y - event.wrist_xy[1]) <= min(w, h) * 0.15
                    for event in release_events
                )
                if not has_release and len(segment[0]) < 9:
                    return True
            return False
        if require_catcher and pose_states is None:
            return False
        if pose_states is None or end.frame_idx >= len(pose_states):
            return False
        kp = pose_states[end.frame_idx].keypoints
        if kp is None:
            return False

        def joint(i):
            return kp[i, :2] if kp[i, 2] >= 0.25 else None

        shoulder = joint(5) if joint(5) is not None else joint(6)
        hip = joint(11) if joint(11) is not None else joint(12)
        if shoulder is None or hip is None:
            return False
        torso = math.hypot(*(shoulder - hip))
        if torso < h * 0.055:
            return False
        point = np.array((end.x, end.y))
        for i in (0, 3, 4):
            head = joint(i)
            if head is not None and math.hypot(*(point - head)) <= torso * 0.24:
                return True
        for a, b in ((5, 11), (6, 12), (11, 13), (12, 14), (13, 15), (14, 16), (15, 15), (16, 16)):
            p0, p1 = joint(a), joint(b)
            if p0 is None or p1 is None:
                continue
            vector = p1 - p0
            fraction = max(0.0, min(1.0, float((point - p0) @ vector) / max(1.0, float(vector @ vector))))
            if math.hypot(*(point - (p0 + vector * fraction))) <= torso * 0.19:
                return True
        return False

    def trim_glove_follow_through(segment: Tuple[List[Detection], float, float]):
        track, _, _ = segment
        if not require_catcher or len(track) < 9:
            return segment

        def direction(a: Detection, b: Detection, c: Detection) -> float:
            dx, dy = b.x - a.x, b.y - a.y
            nx, ny = c.x - b.x, c.y - b.y
            length = math.hypot(dx, dy) * math.hypot(nx, ny)
            return (dx * nx + dy * ny) / length if length >= 1 else 1.0

        for i in range(7, len(track) - 1):
            point, next_point = track[i:i + 2]
            previous = track[i - 1]
            end = track[-1]
            gap = next_point.timestamp_ms - point.timestamp_ms
            prior_ms = point.timestamp_ms - previous.timestamp_ms
            if (track[-1].timestamp_ms - point.timestamp_ms > 100
                    or not 0 < gap <= 85 or prior_ms <= 0
                    or point.timestamp_ms - track[i - 2].timestamp_ms > 105
                    or math.hypot(end.x - point.x, end.y - point.y) > 2.5 * max(point.width, point.height)):
                continue
            incoming_speed = math.hypot(point.x - previous.x, point.y - previous.y) / prior_ms
            next_speed = math.hypot(next_point.x - point.x, next_point.y - point.y) / gap
            turned = gap <= 50 and direction(previous, point, next_point) < 0.80
            slowed_across_missing_sample = gap >= 1.65 * prior_ms and next_speed < incoming_speed * 0.68
            if (direction(track[i - 2], previous, point) >= 0.90 and (turned or slowed_across_missing_sample)
                    and reaches_catcher(next_point.frame_idx, next_point.x, next_point.y, 0.85)):
                refined = estimate_pitch_segments(
                    track[:i + 1], w, h, distance_m=distance_m, camera_angle=camera_angle,
                    adjust_for_sparse_detections=False,
                )
                if refined:
                    return refined[0]
        return segment

    order = []
    if prefer_640 and det_640 is not None:
        order.append(("YOLO11s@640", det_640, 0.30))
        if det_320 is not None:
            order.append(("YOLO11n@320", det_320, 0.22))
    else:
        if det_320 is not None:
            order.append(("YOLO11n@320", det_320, 0.22))
        if det_640 is not None:
            order.append(("YOLO11s@640", det_640, 0.30))

    for label, detector, thresh in order:
        per_frame_cands: List[List[Tuple[float, float, float, float, float]]] = [
            (
                detector.detect_topk(fr, conf_thresh=max(0.18, thresh - 0.08), max_k=6)
                if (allowed_frames is None or idx in allowed_frames)
                else []
            )
            for idx, fr in enumerate(frames)
        ]
        # Build spatial grid to suppress static repeating background false positives (>= 6 frames in same 14px bin)
        observations: dict[Tuple[int, int], List[Tuple[float, float, float, float]]] = {}
        for index, candidates in enumerate(per_frame_cands):
            seen_bins = set()
            for cx, cy, bw, bh, _ in candidates:
                key = (int(cx // 14), int(cy // 14))
                if key not in seen_bins:
                    seen_bins.add(key)
                    observations.setdefault(key, []).append((window_times_ms[index], cx, cy, max(bw, bh)))
        static_bins = {key for key, samples in observations.items() if is_persistent_background(samples)}

        dets: List[Detection] = []
        for idx, cands in enumerate(per_frame_cands):
            if allowed_frames is not None and idx not in allowed_frames:
                continue
            st = pose_states[idx] if pose_states is not None and idx < len(pose_states) else None

            def plausible_ball(candidate: Tuple[float, float, float, float, float]) -> bool:
                x, y, bw, bh, _ = candidate
                in_pants = bool(
                    PitcherPoseGate is not None
                    and PitcherPoseGate.is_inside_pitcher_pants(st, x, y, equiv_diameter(bw, bh), len(dets))
                )
                return is_plausible_yolo_ball(x, y, bw, bh, w, h, static_bins, in_pants=in_pants)

            dyn = [candidate for candidate in cands if plausible_ball(candidate)]
            if not dyn:
                continue
            ts = round(window_times_ms[idx], 2)
            chosen = None
            in_flight = (
                len(dets) >= 2
                and ts - dets[-1].timestamp_ms <= MAX_PITCH_SAMPLE_GAP_MS
                and dets[-1].timestamp_ms - dets[-2].timestamp_ms <= MAX_PITCH_SAMPLE_GAP_MS
            )
            if in_flight:
                dt_prev = max(1.0, dets[-1].timestamp_ms - dets[-2].timestamp_ms)
                dt_now = ts - dets[-1].timestamp_ms
                vx = (dets[-1].x - dets[-2].x) / dt_prev
                vy = (dets[-1].y - dets[-2].y) / dt_prev
                pred_x = dets[-1].x + vx * dt_now
                pred_y = dets[-1].y + vy * dt_now
                near = [
                    c for c in dyn
                    if math.hypot(c[0] - pred_x, c[1] - pred_y) <= max(46.0, w * 0.14)
                ]
                if near:
                    chosen = min(near, key=lambda c: math.hypot(c[0] - pred_x, c[1] - pred_y))
                else:
                    # 球飛向本壘變小被全畫面漏掉時，以預測落點做 2.8x 局部放大補抓
                    side = min(w, h, int(max(160, min(w, h) * 0.36)))
                    rx1 = max(0, min(w - side, int(pred_x - side * 0.5)))
                    ry1 = max(0, min(h - side, int(pred_y - side * 0.5)))
                    roi_cands = detector.detect_topk(
                        frames[idx][ry1 : ry1 + side, rx1 : rx1 + side],
                        conf_thresh=max(0.12, thresh - 0.10),
                        max_k=3,
                    )
                    roi_mapped = [(x + rx1, y + ry1, bw, bh, score) for x, y, bw, bh, score in roi_cands]
                    roi_mapped = [
                        c for c in roi_mapped
                        if plausible_ball(c)
                        and math.hypot(c[0] - pred_x, c[1] - pred_y) <= max(46.0, w * 0.14)
                    ]
                    if roi_mapped:
                        chosen = min(roi_mapped, key=lambda c: math.hypot(c[0] - pred_x, c[1] - pred_y))
            if chosen is None and not (len(dets) >= 4 and in_flight):
                high = [c for c in dyn if c[4] >= thresh]
                if high:
                    chosen = high[0]
            if chosen is not None:
                cx, cy, bw, bh, sc = chosen
                dets.append(
                    Detection(
                        frame_idx=idx,
                        timestamp_ms=ts,
                        x=cx, y=cy, width=bw, height=bh, confidence=sc,
                    )
                )
        segs = [segment for segment in estimate_pitch_segments(dets, w, h, distance_m=distance_m, camera_angle=camera_angle)
                if not reject_unverified_endpoint(segment)]
        if segs:
            return segs, fps, w, h, label

    # Fallback 3: Pose-Gated 3-Frame Temporal-Difference Ballistic Tracker
    # Recovers tiny 3-10px flying baseballs in unseen outdoor stadiums & portrait phone videos.
    if extract_temporal_ball_tracks is not None and frames:
        # tuple: (soft_pose, corridor, unmasked_release_fast)
        search_modes: List[Tuple[bool, Optional[Tuple[float, float]], bool]] = (
            [(False, None, False)]
            if quick_scan
            else [(False, None, False), (True, None, False)]
        )
        if not quick_scan and camera_angle == "behind_pitcher" and release_events:
            # 彎腰/近景出手時前幾幀可能擦過投手軀幹遮罩，先在出手窄窗補掃 31.25ms 無遮罩高速通道，再掃低臂 66.7ms 走廊
            search_modes.append((False, None, True))
            search_modes.extend((False, (x, min(x + 0.22, 0.98)), False) for x in (0.02, 0.2, 0.38, 0.56, 0.78))
        for soft_pose, corridor, unmasked_release_fast in search_modes:
            if soft_pose and not release_events:
                continue
            use_pose_states = None if (corridor is not None or unmasked_release_fast) else pose_states
            use_diff_ms = 66.7 if corridor is not None else 31.25
            t_tracks = extract_temporal_ball_tracks(
                frames, fps, pose_states=use_pose_states,
                release_events=None if soft_pose else release_events,
                allowed_frames=None if soft_pose else allowed_frames,
                camera_angle=camera_angle,
                reception_check=None,
                horizontal_bounds=corridor,
                difference_interval_ms=use_diff_ms,
                frame_timestamps_ms=window_times_ms,
            )
            t_segs: List[Tuple[List[Detection], float, float]] = []
            for tr in t_tracks:
                if soft_pose and len(tr) < 8:
                    continue
                t_dets = [
                    Detection(
                        frame_idx=d.frame_idx,
                        timestamp_ms=d.timestamp_ms,
                        x=d.x, y=d.y, width=d.width, height=d.height, confidence=d.confidence,
                    )
                    for d in tr
                ]
                # 三幀差分端點動態半幀補償：依軌跡實際中位數幀間隔計算 0.5 * min(33.4, median_dt)
                if len(t_dets) >= 6:
                    raw_span = t_dets[-1].timestamp_ms - t_dets[0].timestamp_ms
                    if 300.0 <= raw_span < 395.0:
                        half_pad = compute_temporal_half_frame_pad_ms([d.timestamp_ms for d in t_dets])
                        t_dets[0] = Detection(
                            t_dets[0].frame_idx, t_dets[0].timestamp_ms - half_pad,
                            t_dets[0].x, t_dets[0].y, t_dets[0].width, t_dets[0].height, t_dets[0].confidence,
                        )
                        t_dets[-1] = Detection(
                            t_dets[-1].frame_idx, t_dets[-1].timestamp_ms + half_pad,
                            t_dets[-1].x, t_dets[-1].y, t_dets[-1].width, t_dets[-1].height, t_dets[-1].confidence,
                        )
                temporal_segments = estimate_pitch_segments(
                    t_dets, w, h, distance_m=distance_m, camera_angle=camera_angle, adjust_for_sparse_detections=False,
                )
                for segment in temporal_segments:
                    candidate = trim_glove_follow_through(segment)
                    if reject_unverified_endpoint(candidate):
                        continue
                    t_segs.append(candidate)
            if soft_pose and t_segs:
                # 若所有偵測到的出手峰值皆緊貼片尾（近景收尾誤判）或片段極短 (<= 2.5s)，
                # 允許保留物理合法且幀數 >= 8 的真實球路，避免收尾假峰值誤殺真實投球。
                all_releases_near_end = all(
                    (len(frames) - 1 - ev.release_frame) < fps * 0.65 for ev in release_events
                )
                is_short_clip = len(frames) <= fps * 2.5
                unique = {}
                for segment in t_segs:
                    start_ms = segment[0][0].timestamp_ms
                    nearest = min(release_events, key=lambda event: abs(event.release_ms - start_ms))
                    error_ms = abs(nearest.release_ms - start_ms)
                    if error_ms <= 250 and (
                        nearest.release_frame not in unique or error_ms < unique[nearest.release_frame][0]
                    ):
                        unique[nearest.release_frame] = (error_ms, segment)
                if unique:
                    t_segs = [unique[frame][1] for frame in sorted(unique)]
                elif all_releases_near_end or is_short_clip:
                    best_seg = max(t_segs, key=lambda seg: len(seg[0]))
                    t_segs = [best_seg]
                else:
                    t_segs = []
            if t_segs:
                return t_segs, fps, w, h, "TemporalBallistic"

    return [], fps, w, h, "none"


@dataclass(frozen=True)
class LiveCameraFrame:
    index: int
    timestamp_ms: float
    image: np.ndarray


class LiveCameraAnalyzer:
    """Validate a catch promptly, then refine it once the full window is available."""

    def __init__(self, pose_gate: "PitcherPoseGate", distance_m: float, camera_angle: str):
        self.pose_gate = pose_gate
        self.distance_m = distance_m
        self.camera_angle = camera_angle
        self.cached_poses: dict[int, Optional[np.ndarray]] = {}
        self.mound_columns = [0.37, 0.57, 0.17]
        self.last_catch_ms = -math.inf
        self.last_quick_release_ms = -math.inf
        self.last_full_release_ms = -math.inf
        self.last_unguided_ms = -math.inf
        self.preview = None

    def _poses(self, window: List[LiveCameraFrame], fps: float):
        h, w = window[0].image.shape[:2]
        stride = max(1, round(fps / 10))
        previous = None
        poses = []
        for frame in window:
            if frame.index % stride == 0:
                if frame.index not in self.cached_poses:
                    if self.camera_angle == "behind_catcher":
                        points = _distant_pitcher_pose(frame.image, self.pose_gate, self.mound_columns)
                    else:
                        points = self.pose_gate.infer_keypoints(frame.image)
                    self.cached_poses[frame.index] = points
                previous = self.cached_poses[frame.index]
            poses.append(previous)
        times = [frame.timestamp_ms - window[0].timestamp_ms for frame in window]
        return self.pose_gate.analyze_keypoints(poses, fps, w, h, frame_times_ms=times)

    def _scan(self, window: List[LiveCameraFrame], fps: float, verify: bool, *, quick=False):
        frames = [frame.image for frame in window]
        origin = window[0].timestamp_ms
        times = [frame.timestamp_ms - origin for frame in window]
        h, w = frames[0].shape[:2]
        pose_scan = self._poses(window, fps)
        results, _, _, _, _ = _scan_frames(
            frames, fps, w, h, None, None, self.distance_m, self.camera_angle, False,
            self.pose_gate, times, pose_scan=pose_scan, require_catcher=verify, quick_scan=quick,
        )
        return [
            ([replace(point, frame_idx=window[point.frame_idx].index,
                       timestamp_ms=point.timestamp_ms + origin) for point in track], flight_ms, speed)
            for track, flight_ms, speed in results
        ]

    def analyze(self, window: List[LiveCameraFrame]):
        if len(window) < 7:
            return []
        times = [frame.timestamp_ms for frame in window]
        span_ms = times[-1] - times[0]
        if span_ms <= 0:
            return []
        fps = (len(window) - 1) * 1000 / span_ms
        self.cached_poses = {index: pose for index, pose in self.cached_poses.items() if index >= window[0].index}
        states, events = self._poses(window, fps)
        now = times[-1]
        releases = [times[0] + event.release_ms for event in events]
        if self.preview is not None:
            preview_start = self.preview[0][0].timestamp_ms
            releases = [preview_start] + [t for t in releases if abs(t - preview_start) > 400]

        results = []
        for release in releases:
            if release <= self.last_full_release_ms + 400 or release < self.last_catch_ms + 150:
                continue
            age = now - release
            quick = age < 1500
            if quick and (age < 640 or release <= self.last_quick_release_ms + 400):
                continue
            if quick:
                self.last_quick_release_ms = release
            else:
                self.last_full_release_ms = release
                self.preview = None
            # A pitch immediately after startup may have less than 1.5s of lead-in.
            # The pose gate still requires a visible windup and the full flight.
            left = bisect_left(times, release - 1500)
            right = bisect_right(times, release + 1500)
            for measured in self._scan(window[left:right], fps, verify=True, quick=quick):
                track = measured[0]
                arrival = track[-1].timestamp_ms
                if (abs(track[0].timestamp_ms - release) > 250 or arrival <= self.last_catch_ms + 1050
                        or now - arrival < 200):
                    continue
                if quick:
                    if len(track) >= 8:
                        self.preview = measured
                else:
                    self.last_catch_ms = arrival
                    results.append(measured)
                break

        # Preserve the far-field fallback when no usable pitcher skeleton is visible.
        if (not releases and self.camera_angle == "behind_pitcher" and span_ms >= 2000
                and now - self.last_unguided_ms >= 1050 and not any(state.keypoints is not None for state in states)):
            self.last_unguided_ms = now
            for measured in self._scan(window, fps, verify=True):
                track = measured[0]
                if now - track[0].timestamp_ms >= 1500 and track[-1].timestamp_ms > self.last_catch_ms + 1050:
                    self.last_catch_ms = track[-1].timestamp_ms
                    results.append(measured)
        return results


def run_live_camera(
    camera_index: int,
    distance_m: float,
    camera_angle: str,
    flight_distance_m: Optional[float] = None,
    target_fps: int = 60,
) -> int:
    pose_model = REPO_ROOT / "public" / "models" / "pitcher_pose_int8.onnx"
    if extract_temporal_ball_tracks is None:
        print("即時模式需要三幀差分引擎。", file=sys.stderr)
        return 1
    analyzer = None
    if flight_distance_m is None:
        if PitcherPoseGate is None or not pose_model.exists():
            print("自動即時測速需要骨架模型。", file=sys.stderr)
            return 1
        analyzer = LiveCameraAnalyzer(PitcherPoseGate(onnx_path=pose_model), distance_m, camera_angle)
    calibration_analyzer = None
    if (flight_distance_m is not None and camera_angle == "behind_pitcher" and
            PitcherPoseGate is not None and pose_model.exists()):
        calibration_analyzer = LiveCameraAnalyzer(PitcherPoseGate(onnx_path=pose_model), distance_m, camera_angle)
    capture = cv2.VideoCapture(camera_index)
    window_name = "SmartScout Live"
    if not capture.isOpened():
        capture.release()
        print("無法開啟桌面相機。", file=sys.stderr)
        return 1
    target_fps = max(30, min(240, int(target_fps)))
    capture.set(cv2.CAP_PROP_FPS, target_fps)
    cv2.setNumThreads(min(2, cv2.getNumThreads()))
    recent_ts: deque[float] = deque(maxlen=36)
    fps_telemetry = FpsTelemetry(target_fps=target_fps, measured_fps=float(target_fps), is_below_target=False)
    frames: deque[LiveCameraFrame] = deque(maxlen=compute_live_buffer_maxlen(float(target_fps)))
    pending = None
    latest = None
    next_scan = None
    index = 0
    checkpoints = []
    preview_size = None
    last_calibrated_arrival = -math.inf
    calibrated_speed = None
    started_ms = time.perf_counter() * 1000
    executor = ThreadPoolExecutor(max_workers=1)

    def select_checkpoint(event, x, y, _flags, _data):
        if event != cv2.EVENT_LBUTTONDOWN or preview_size is None or len(checkpoints) >= 2:
            return
        width, height = preview_size
        cx, cy = x / width, y / height
        if not (0 <= cx <= 1 and 0 <= cy <= 1):
            return
        if not checkpoints:
            size = (0.28, 0.34) if camera_angle == "behind_pitcher" else (0.12, 0.18)
            checkpoints.append(Checkpoint(cx, cy, *size))
        elif math.hypot(cx - checkpoints[0].x, cy - checkpoints[0].y) >= 0.08:
            size = (0.13, 0.21) if camera_angle == "behind_pitcher" else (0.24, 0.38)
            checkpoints.append(Checkpoint(cx, cy, *size))

    def analyze_checkpoints(window, release, arrival):
        height, width = window[-1].image.shape[:2]
        times = [frame.timestamp_ms for frame in window]
        fps = 1000 * (len(times) - 1) / (times[-1] - times[0])
        if calibration_analyzer is not None:
            calibration_analyzer.cached_poses = {
                index: pose for index, pose in calibration_analyzer.cached_poses.items() if index >= window[0].index
            }
            guided = calibration_analyzer._scan(window, fps, verify=False)
            confirmed = [measurement for track, _, _ in guided if len(track) >= 8
                         if (measurement := measure_checkpoint_flight(track, release, arrival, width, height, flight_distance_m))]
            if confirmed:
                return confirmed
        left = max(0.0, min(release.x - release.width / 2, arrival.x - arrival.width / 2) - 0.04)
        right = min(1.0, max(release.x + release.width / 2, arrival.x + arrival.width / 2) + 0.04)
        tracks = extract_temporal_ball_tracks(
            [frame.image for frame in window], fps, camera_angle=camera_angle,
            horizontal_bounds=(left, right), frame_timestamps_ms=times,
        )
        return [measurement for track in tracks if len(track) >= 8
                if (measurement := measure_checkpoint_flight(track, release, arrival, width, height, flight_distance_m))]

    print("桌面相機已啟動，等待投球。按 Esc 停止。", flush=True)
    try:
        if flight_distance_m is not None:
            cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(window_name, select_checkpoint)
            print("請在相機畫面先點出手位置，再點球通過本壘或球網的位置。", flush=True)
        while True:
            ok, image = capture.read()
            if not ok:
                print("相機影格擷取中斷。", file=sys.stderr)
                return 1
            now = time.perf_counter() * 1000 - started_ms
            h, w = image.shape[:2]
            preview_size = (w, h)
            recent_ts.append(now)
            if len(recent_ts) >= 12:
                fps_telemetry = compute_fps_telemetry(list(recent_ts), target_fps=target_fps)
                target_maxlen = compute_live_buffer_maxlen(fps_telemetry.measured_fps)
                if frames.maxlen != target_maxlen:
                    frames = deque(frames, maxlen=target_maxlen)
            scale = min(1, 540 / min(w, h))
            sample = image if scale == 1 else cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            if frames and frames[-1].image.shape != sample.shape:
                frames.clear()
                latest = None
                next_scan = None
            if next_scan is None:
                next_scan = now + 850
            frames.append(LiveCameraFrame(index, now, sample))
            index += 1
            while frames and now - frames[0].timestamp_ms > 8000:
                frames.popleft()

            if pending is not None and pending[0].done():
                result, (mh, mw) = pending
                measured = result.result()
                if frames and frames[-1].image.shape[:2] == (mh, mw):
                    if flight_distance_m is not None:
                        for measurement in sorted(measured, key=lambda item: item.arrival_ms):
                            if measurement.arrival_ms <= last_calibrated_arrival + 1050:
                                continue
                            last_calibrated_arrival = measurement.arrival_ms
                            calibrated_speed = measurement.average_kmh
                            print(f"平均球速 {calibrated_speed:.1f} km/h ｜ 影格範圍 "
                                  f"{measurement.min_kmh:.1f}–{measurement.max_kmh:.1f} km/h", flush=True)
                        measured = []
                    for track, flight_ms, speed in measured:
                        metrics = compute_metrics(track, flight_ms, speed, mw, mh, camera_angle)
                        latest = (speed, metrics)
                        spin = metrics["total_spin_rpm"]
                        spin_text = "—" if spin is None else f"{spin} rpm"
                        print(
                            f"球速 {speed:.1f} km/h ｜ 飛行 {flight_ms:.1f} ms ｜ {len(track)} 幀"
                            f" ｜ {metrics['pitch_type']} ｜ IVB {metrics['vertical_break_cm']:+.1f} cm"
                            f" ｜ HB {metrics['horizontal_break_cm']:+.1f} cm ｜ 估算轉速 {spin_text}",
                            flush=True,
                        )
                pending = None
            if pending is None and frames and next_scan is not None and (flight_distance_m is None or len(checkpoints) == 2):
                # Advance on the capture clock. While analysis is in flight, retain
                # its next overlapping window so a later pitch can still be verified.
                end_ms = max(next_scan, frames[0].timestamp_ms + 850)
                if frames[-1].timestamp_ms >= end_ms:
                    window = [frame for frame in frames if end_ms - 4500 <= frame.timestamp_ms <= end_ms]
                    future = (executor.submit(analyzer.analyze, window) if analyzer is not None
                              else executor.submit(analyze_checkpoints, window, *checkpoints))
                    pending = (future, window[-1].image.shape[:2])
                    next_scan = max(end_ms + 300, frames[-1].timestamp_ms)

            preview = analyzer.preview if analyzer is not None else None
            if preview:
                track, flight_ms, speed = preview
                cv2.putText(image, f"Preview {speed:.1f} km/h  {flight_ms:.0f} ms", (18, 44),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (80, 232, 255), 2)
            elif latest:
                speed, metrics = latest
                image = draw_tapered_ribbon(image, metrics["ribbon_start"], metrics["ribbon_ctrl"],
                                            metrics["ribbon_end"], 1.0, (239, 68, 68), camera_angle)
                cv2.putText(image, f"{speed:.1f} km/h", (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)
            if flight_distance_m is not None:
                image = image.copy()
                for checkpoint in checkpoints:
                    cv2.drawMarker(image, (round(checkpoint.x * w), round(checkpoint.y * h)), (80, 232, 255))
                label = (f"Average {calibrated_speed:.1f} km/h" if calibrated_speed is not None
                         else ("Select release" if not checkpoints else "Select plate or net" if len(checkpoints) == 1
                               else "Ready"))
                cv2.putText(image, label, (18, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            fps_label = (
                f"{round(fps_telemetry.measured_fps)} FPS (actual)"
                if fps_telemetry.is_below_target
                else f"{round(fps_telemetry.measured_fps)} FPS"
            )
            fps_color = (0, 215, 255) if fps_telemetry.is_below_target else (120, 240, 160)
            cv2.putText(image, fps_label, (max(18, w - 240), 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, fps_color, 2, cv2.LINE_AA)
            cv2.imshow(window_name, image)
            if cv2.waitKey(1) == 27:
                return 0
            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    return 0
            except cv2.error:
                return 0
    except KeyboardInterrupt:
        return 0
    finally:
        capture.release()
        cv2.destroyAllWindows()
        executor.shutdown(cancel_futures=True)


def generate_scout_report_png(results: List[PitchResult], out_png: Path) -> None:
    """產出 1280x720 暗黑球探報表 PNG（左：球速折線趨勢圖；右：九宮格好球帶進壘分布圖）。"""
    if not results:
        return
    W, H = 1280, 720
    canvas = np.full((H, W, 3), (18, 22, 30), dtype=np.uint8)

    speeds = [r.speed_kmh for r in results]
    avg_spd = sum(speeds) / len(speeds)
    max_spd = max(speeds)
    strike_pct = 100.0 * sum(1 for r in results if r.is_strike) / len(results)

    # 頂部統計橫幅
    cv2.rectangle(canvas, (28, 24), (W - 28, 118), (28, 34, 46), -1)
    cv2.rectangle(canvas, (28, 24), (W - 28, 118), (64, 78, 102), 1)
    cv2.putText(canvas, "SMARTSCOUT AI  |  SESSION SCOUT REPORT", (52, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (240, 245, 255), 2, cv2.LINE_AA)
    summary_line = (
        f"Pitches: {len(results)}   |   Max: {max_spd:.1f} km/h   |   "
        f"Avg: {avg_spd:.1f} km/h   |   Strike: {strike_pct:.0f}%"
    )
    cv2.putText(canvas, summary_line, (52, 98), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (56, 189, 248), 2, cv2.LINE_AA)

    # 左側面板：球速折線趨勢圖
    lx1, ly1, lx2, ly2 = 40, 148, 760, 676
    cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (24, 30, 41), -1)
    cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), (55, 68, 90), 1)
    cv2.putText(canvas, "Velocity Trend (km/h)", (lx1 + 20, ly1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (226, 232, 240), 2, cv2.LINE_AA)

    gx1, gy1, gx2, gy2 = lx1 + 64, ly1 + 64, lx2 - 36, ly2 - 52
    y_min = max(60.0, math.floor((min(speeds) - 10.0) / 10.0) * 10.0)
    y_max = math.ceil((max(speeds) + 10.0) / 10.0) * 10.0
    if y_max <= y_min:
        y_max = y_min + 20.0
    for k in range(5):
        frac = k / 4.0
        yy = int(gy2 - frac * (gy2 - gy1))
        val = y_min + frac * (y_max - y_min)
        cv2.line(canvas, (gx1, yy), (gx2, yy), (45, 55, 72), 1)
        cv2.putText(canvas, f"{val:.0f}", (lx1 + 14, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (148, 163, 184), 1, cv2.LINE_AA)

    pts = []
    n = len(results)
    for i, r in enumerate(results):
        px = int(gx1 + (gx2 - gx1) * (i / max(1, n - 1))) if n > 1 else (gx1 + gx2) // 2
        py = int(gy2 - (r.speed_kmh - y_min) / (y_max - y_min) * (gy2 - gy1))
        pts.append((px, py))
    for i in range(1, len(pts)):
        cv2.line(canvas, pts[i - 1], pts[i], (56, 189, 248), 3, cv2.LINE_AA)
    for i, ((px, py), r) in enumerate(zip(pts, results), start=1):
        col = (60, 80, 245) if r.is_strike else (80, 195, 250)
        cv2.circle(canvas, (px, py), 8, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{r.speed_kmh:.1f}", (px - 22, py - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (248, 250, 252), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"#{i}", (px - 10, gy2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (148, 163, 184), 1, cv2.LINE_AA)

    # 右側面板：九宮格好球帶進壘分布圖
    rx1, ry1, rx2, ry2 = 790, 148, W - 40, 676
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (24, 30, 41), -1)
    cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (55, 68, 90), 1)
    cv2.putText(canvas, "Strike Zone Location", (rx1 + 20, ry1 + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (226, 232, 240), 2, cv2.LINE_AA)

    zx1, zy1, zx2, zy2 = rx1 + 105, ry1 + 115, rx2 - 105, ry2 - 105
    cv2.rectangle(canvas, (zx1, zy1), (zx2, zy2), (226, 232, 240), 2)
    for k in (1, 2):
        vx = zx1 + int((zx2 - zx1) * k / 3.0)
        hy = zy1 + int((zy2 - zy1) * k / 3.0)
        cv2.line(canvas, (vx, zy1), (vx, zy2), (71, 85, 105), 1)
        cv2.line(canvas, (zx1, hy), (zx2, hy), (71, 85, 105), 1)

    for i, r in enumerate(results, start=1):
        ex, ey = r.ribbon_end
        # 以 (0.48, 0.50) 為好球帶中心映射至九宮格
        nx = max(-1.3, min(1.3, (ex - 0.48) / 0.14))
        ny = max(-1.3, min(1.3, (ey - 0.50) / 0.16))
        cx = int((zx1 + zx2) * 0.5 + nx * (zx2 - zx1) * 0.5)
        cy = int((zy1 + zy2) * 0.5 + ny * (zy2 - zy1) * 0.5)
        col = (60, 80, 245) if r.is_strike else (80, 195, 250)
        cv2.circle(canvas, (cx, cy), 14, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (cx, cy), 14, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, str(i), (cx - 5, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imwrite(str(out_png), canvas)


def export_highlight_reel(clip_paths: List[Path], out_mp4: Path) -> bool:
    """用 FFmpeg 將當日所有已燒好 3D 軌跡的單球短片無縫合併為一支精華 Reel（720x1280 H.264）。"""
    valid = [p for p in clip_paths if p.exists()]
    if len(valid) < 2:
        return False
    ff = shutil.which("ffmpeg")
    if not ff:
        return False
    inputs = []
    filters = []
    for i, p in enumerate(valid):
        inputs.extend(["-i", str(p)])
        filters.append(
            f"[{i}:v]scale=720:1280:force_original_aspect_ratio=decrease,"
            f"pad=720:1280:(ow-iw)/2:(oh-ih)/2:black,fps=30,format=yuv420p[v{i}]"
        )
    concat_in = "".join(f"[v{i}]" for i in range(len(valid)))
    filter_complex = ";".join(filters) + f";{concat_in}concat=n={len(valid)}:v=1:a=0[vout]"
    cmd = [
        ff, "-y", *inputs,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return proc.returncode == 0 and out_mp4.exists()


def main():
    parser = argparse.ArgumentParser(description="SmartScout AI Desktop High-Precision Batch Studio")
    parser.add_argument("inputs", nargs="*", help="One or more video files or folders")
    parser.add_argument("--camera", type=int, help="Open a local camera and refine pitch timing from buffered frames")
    parser.add_argument("--fps", type=int, default=60, choices=[30, 60, 120], help="Target live camera FPS (default 60; supports 60/120)")
    parser.add_argument("--flight-distance", type=float, help="Measured distance between two manually selected camera checkpoints")
    parser.add_argument("-o", "--output", default=str(DEFAULT_OUTPUT_DIR), help="Output folder")
    parser.add_argument("--distance", type=float, default=18.44, help="Pitching distance in meters (default 18.44)")
    parser.add_argument("--angle", choices=["behind_pitcher", "behind_catcher"], default="behind_pitcher")
    parser.add_argument("--slowmo", type=float, default=1.0, help="Output speed multiplier (e.g. 0.5 for half-speed)")
    parser.add_argument("--prefer-640", action="store_true", help="Always try 640px high-res model first")
    parser.add_argument("--no-pose-gate", action="store_true", help="Disable YOLO11n-pose pitcher release gate")
    parser.add_argument("--model320", default=str(DEFAULT_MODEL_320))
    parser.add_argument("--model640", default=str(DEFAULT_MODEL_640))
    args = parser.parse_args()
    if args.flight_distance is not None and (args.camera is None or not math.isfinite(args.flight_distance) or args.flight_distance <= 0):
        parser.error("--flight-distance requires --camera and a positive distance in meters")
    if args.camera is not None:
        if args.camera < 0 or args.inputs or not 3 < args.distance <= 40:
            parser.error("Use a non-negative camera index and a valid distance without video inputs")
        return run_live_camera(args.camera, args.distance, args.angle, args.flight_distance, target_fps=args.fps)

    videos: List[Path] = []
    exts = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}
    for raw in args.inputs:
        p = Path(raw)
        if p.is_dir():
            videos.extend(sorted(x for x in p.rglob("*") if x.suffix.lower() in exts))
        elif p.is_file():
            videos.append(p)
    if not videos:
        print("找不到任何影片檔 (.mp4 / .mov)。", file=sys.stderr)
        sys.exit(1)

    det_320 = OnnxBallDetector(Path(args.model320)) if Path(args.model320).exists() else None
    det_640 = OnnxBallDetector(Path(args.model640)) if Path(args.model640).exists() else None
    pose_gate = PitcherPoseGate() if (not args.no_pose_gate and PitcherPoseGate is not None) else None
    if det_320 is None and det_640 is None:
        print("錯誤：找不到任何 ONNX 棒球模型。", file=sys.stderr)
        sys.exit(1)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results: List[PitchResult] = []

    print(f"=== SmartScout Desktop Studio | 共 {len(videos)} 支影片 ===")
    print(f"可用模型: 320={'YES' if det_320 else 'NO'} | 640={'YES' if det_640 else 'NO'} | 投手動作閘門={'ON' if pose_gate else 'OFF'}\n")

    for vp in videos:
        print(f"[處理中] {vp.name} ...", flush=True)
        segs, fps, w, h, model_used = scan_video(
            vp, det_320, det_640, args.distance, args.angle, args.prefer_640, pose_gate=pose_gate
        )
        if not segs:
            print(f"  -> 跳過：球路證據不足，無法可靠測速 ({vp.name})", flush=True)
            continue
        for p_idx, (track, flight_ms, speed_kmh) in enumerate(segs, start=1):
            m = compute_metrics(track, flight_ms, speed_kmh, w, h, args.angle)
            out_name = f"{vp.stem}_pitch{p_idx:02d}_{speed_kmh:.1f}kmh.mp4"
            out_mp4 = out_dir / out_name
            res = PitchResult(
                source_video=vp.name,
                pitch_index=p_idx,
                output_video=out_name,
                speed_kmh=speed_kmh,
                plate_speed_kmh=m["plate_speed_kmh"],
                pitch_type=m["pitch_type"],
                vertical_break_cm=m["vertical_break_cm"],
                horizontal_break_cm=m["horizontal_break_cm"],
                total_spin_rpm=m["total_spin_rpm"],
                active_spin_rpm=m["active_spin_rpm"],
                efficiency_pct=m["efficiency_pct"],
                spin_direction=m["spin_direction"],
                gyro_degree=m["gyro_degree"],
                is_strike=m["is_strike"],
                flight_time_ms=flight_ms,
                detection_count=len(m["track"]),
                start_frame=m["track"][0].frame_idx,
                end_frame=m["track"][-1].frame_idx,
                model_used=model_used,
                ribbon_start=m["ribbon_start"],
                ribbon_ctrl=m["ribbon_ctrl"],
                ribbon_end=m["ribbon_end"],
            )
            export_pitch_clip(vp, res, fps, args.angle, args.slowmo, out_mp4)
            all_results.append(res)
            print(
                f"  -> Pitch #{p_idx} [{model_used}]: {res.speed_kmh:.1f} km/h | {res.pitch_type} | "
                f"VB {res.vertical_break_cm:+.1f} / HB {res.horizontal_break_cm:+.1f} cm | "
                f"已輸出 {out_mp4.name}",
                flush=True,
            )

    if all_results:
        csv_path = out_dir / "session_report.csv"
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(all_results[0]).keys()))
            writer.writeheader()
            for r in all_results:
                writer.writerow(asdict(r))
        (out_dir / "session_report.json").write_text(
            json.dumps([asdict(r) for r in all_results], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        chart_png = out_dir / "scout_report_card.png"
        generate_scout_report_png(all_results, chart_png)
        clip_paths = [out_dir / r.output_video for r in all_results]
        reel_mp4 = out_dir / "session_highlights.mp4"
        reel_ok = export_highlight_reel(clip_paths, reel_mp4)
        print(f"\n完成！共產出 {len(all_results)} 支 SmartScout 軌跡短片 -> {out_dir}")
        print(f"數據報表: {csv_path}")
        print(f"球探圖卡: {chart_png}")
        if reel_ok:
            print(f"當日精華 Reel: {reel_mp4}")
    else:
        print("\n本次沒有可靠的投球結果。若影片已燒入軌跡或數據卡，請使用保留出手與接球畫面的原始檔重測。")


if __name__ == "__main__":
    raise SystemExit(main())
