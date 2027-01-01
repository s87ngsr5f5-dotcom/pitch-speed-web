#!/usr/bin/env python3
"""M3 Desktop Studio 跨平台對齊與模糊球 / 高幀率單元測試。"""

from __future__ import annotations

import math
import sys
import typing
import unittest
from pathlib import Path

import cv2
import numpy as np

STUDIO_DIR = Path(__file__).resolve().parent.parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from smartscout_studio import (
    Detection,
    compute_fps_telemetry,
    compute_live_buffer_maxlen,
    compute_temporal_half_frame_pad_ms,
    equiv_diameter,
    estimate_pitch_segments,
    is_plausible_yolo_ball,
    sanitize_video_fps,
)
from temporal_ball_tracker import extract_temporal_ball_tracks


def _make_synthetic_pitch_frames(
    num_frames: int,
    fps: float,
    width: int = 540,
    height: int = 540,
    blur_size_fn=None,
    low_contrast_frames: dict[int, int] | None = None,
    split_frames: set[int] | None = None,
) -> tuple[list[np.ndarray], list[float]]:
    """建立含透視縮放與運動模糊的合成 BGR 投球影格序列。"""
    frames: list[np.ndarray] = []
    times: list[float] = []
    low_contrast_frames = low_contrast_frames or {}
    split_frames = split_frames or set()

    # 球從釋放點 (170, 200) 沿斜線飛向本壘 (310, 310)，飛行區間覆蓋中間幀
    start_idx = 4
    end_idx = num_frames - 4
    for i in range(num_frames):
        ts = i * (1000.0 / fps)
        times.append(ts)
        img = np.full((height, width, 3), 50, dtype=np.uint8)
        if start_idx <= i <= end_idx:
            t = (i - start_idx) / max(1, end_idx - start_idx)
            cx = int(round(170 + 140 * t))
            cy = int(round(200 + 110 * t))
            if blur_size_fn is not None:
                bw, bh = blur_size_fn(i, t)
            else:
                # 預設從 10px 縮小到 4px
                sz = max(4, int(round(10 - 6 * t)))
                bw, bh = sz, sz
            val = low_contrast_frames.get(i, 160)
            if i in split_frames:
                # 沿運動方向分裂成兩小塊同極性碎塊（間距約 4px）
                cv2.rectangle(img, (cx - 7, cy - 5), (cx - 3, cy - 2), (val, val, val), -1)
                cv2.rectangle(img, (cx + 2, cy + 1), (cx + 6, cy + 4), (val, val, val), -1)
            else:
                x0 = max(0, cx - bw // 2)
                y0 = max(0, cy - bh // 2)
                x1 = min(width, x0 + bw)
                y1 = min(height, y0 + bh)
                cv2.rectangle(img, (x0, y0), (x1, y1), (val, val, val), -1)
        frames.append(img)
    return frames, times


class StudioParityTests(unittest.TestCase):
    def test_fps_telemetry_and_buffer_maxlen(self) -> None:
        # 原生 60fps 應達標且緩衝為 480
        ts_60 = [i * (1000.0 / 60.0) for i in range(20)]
        tel_60 = compute_fps_telemetry(ts_60, target_fps=60)
        self.assertFalse(tel_60.is_below_target)
        self.assertAlmostEqual(tel_60.measured_fps, 60.0, delta=0.5)
        self.assertEqual(compute_live_buffer_maxlen(tel_60.measured_fps), 480)

        # 硬體僅能跑 30fps 時如實標示低於目標，緩衝維持最低 240 幀
        ts_30 = [i * (1000.0 / 30.0) for i in range(20)]
        tel_30 = compute_fps_telemetry(ts_30, target_fps=60)
        self.assertTrue(tel_30.is_below_target)
        self.assertAlmostEqual(tel_30.measured_fps, 30.0, delta=0.5)
        self.assertEqual(compute_live_buffer_maxlen(tel_30.measured_fps), 240)

        # 120fps 緩衝應擴展至 960 幀
        self.assertEqual(compute_live_buffer_maxlen(120.0), 960)

    def test_sanitize_video_fps_clamping(self) -> None:
        self.assertEqual(sanitize_video_fps(0.0), 30.0)
        self.assertEqual(sanitize_video_fps(-10.0), 30.0)
        self.assertEqual(sanitize_video_fps(float("nan")), 30.0)
        self.assertEqual(sanitize_video_fps(float("inf")), 30.0)
        self.assertEqual(sanitize_video_fps(5.0), 15.0)
        self.assertEqual(sanitize_video_fps(999.0), 240.0)
        self.assertAlmostEqual(sanitize_video_fps(59.94), 59.94)

    def test_yolo_plausible_blur_ball_filter(self) -> None:
        w, h = 720, 1280
        static_bins: set[tuple[int, int]] = {(10, 20)}

        # aspect = 4.0（短邊 8px <= 720*0.045=32.4）應放行
        self.assertTrue(is_plausible_yolo_ball(360, 500, 32, 8, w, h, static_bins))
        # aspect = 4.8 (> 4.5) 應攔截
        self.assertFalse(is_plausible_yolo_ball(360, 500, 38.4, 8, w, h, static_bins))
        # 高長寬比但短邊過寬（如燈管 110x34，短邊 > 32.4）應攔截
        self.assertFalse(is_plausible_yolo_ball(360, 500, 110, 34, w, h, static_bins))
        # 靜態背景格即使外觀合理仍應攔截
        self.assertFalse(is_plausible_yolo_ball(145, 285, 12, 12, w, h, static_bins))

        # 橫屏巨型粗條防護：1280x720 下 180x43、1920x1080 下 300x72（aspect≈4.17）短邊超過 32.0 必須拒絕
        self.assertFalse(is_plausible_yolo_ball(640, 360, 180, 43, 1280, 720, set()))
        self.assertFalse(is_plausible_yolo_ball(960, 540, 300, 72, 1920, 1080, set()))
        # 橫屏合理高速模糊球（1280x720 下 64x18，aspect≈3.56 且短邊 <= 32.0）應放行
        self.assertTrue(is_plausible_yolo_ball(640, 360, 64, 18, 1280, 720, set()))

    def test_studio_type_hints_resolvable(self) -> None:
        # 確認 smartscout_studio 新增函式之型別標註可無報錯解析（如 Sequence 等已正確匯入）
        for fn in (
            compute_fps_telemetry,
            compute_live_buffer_maxlen,
            compute_temporal_half_frame_pad_ms,
            equiv_diameter,
            is_plausible_yolo_ball,
            sanitize_video_fps,
        ):
            hints = typing.get_type_hints(fn)
            self.assertIn("return", hints)

    def test_temporal_60fps_120fps_blur_and_recovery(self) -> None:
        # 60fps 長條模糊球（aspect = 5.0：25x5 px 漸縮至 4x4 px），同時包含低對比中間幀 (c=82, d1=10, d2=10) 與分裂碎塊
        frames_60_clean: list[np.ndarray] = []
        times_60_clean: list[float] = []
        for i in range(36):
            times_60_clean.append(i * (1000.0 / 60.0))
            img = np.full((540, 540, 3), 72, dtype=np.uint8)
            if 4 <= i <= 32:
                t = (i - 4) / 28.0
                cx = int(round(170 + 140 * t))
                cy = int(round(200 + 110 * t))
                if i == 15:
                    # 中間低對比模糊幀：c=82 (>=78, <92), d1=10 (>=9, <14), d2=10
                    cv2.rectangle(img, (cx - 5, cy - 2), (cx + 5, cy + 2), (82, 82, 82), -1)
                elif i == 18:
                    # 同極性沿運動方向分裂為兩碎塊（間距 4px）
                    cv2.rectangle(img, (cx - 7, cy - 5), (cx - 3, cy - 2), (165, 165, 165), -1)
                    cv2.rectangle(img, (cx + 2, cy + 1), (cx + 6, cy + 4), (165, 165, 165), -1)
                else:
                    bw = 25 if t < 0.25 else max(4, int(round(12 - 8 * t)))
                    bh = 5 if t < 0.25 else max(4, int(round(6 - 2 * t)))
                    cv2.rectangle(img, (cx - bw // 2, cy - bh // 2), (cx + (bw + 1) // 2, cy + (bh + 1) // 2), (165, 165, 165), -1)
            frames_60_clean.append(img)

        tracks_60 = extract_temporal_ball_tracks(
            frames_60_clean, fps=60.0, frame_timestamps_ms=times_60_clean
        )
        self.assertEqual(len(tracks_60), 1)
        self.assertGreaterEqual(len(tracks_60[0]), 20)
        recovered_frames = {d.frame_idx for d in tracks_60[0]}
        self.assertIn(15, recovered_frames)
        self.assertIn(18, recovered_frames)

        # 120fps 序列測試：stride 自動放大至 ~4，不因高幀率自消
        frames_120, times_120 = _make_synthetic_pitch_frames(num_frames=64, fps=120.0)
        tracks_120 = extract_temporal_ball_tracks(frames_120, fps=120.0, frame_timestamps_ms=times_120)
        self.assertEqual(len(tracks_120), 1)
        self.assertGreaterEqual(len(tracks_120[0]), 20)

    def test_equiv_diameter_size_ratio_avoids_min_false_reject(self) -> None:
        # 驗證等效直徑對單軸模糊拖影 (14x5 -> 4x4) 的保護：
        # max 會是 14/4=3.5，min 會是 5/4=1.25 (<1.30 誤殺)，等效直徑 sqrt(70)/4=2.09 (>=1.30 正確通過)
        self.assertAlmostEqual(equiv_diameter(14.0, 5.0), math.sqrt(70.0))
        dets: list[Detection] = []
        for i in range(13):
            t = i / 12.0
            ts = i * (1000.0 / 30.0)
            w_box = 14.0 if i < 3 else max(4.0, 10.0 - 6.0 * t)
            h_box = 5.0 if i < 3 else max(4.0, 5.0 - 1.0 * t)
            dets.append(
                Detection(
                    frame_idx=i,
                    timestamp_ms=ts,
                    x=300.0 + 90.0 * t,
                    y=250.0 + 60.0 * t,
                    width=w_box,
                    height=h_box,
                    confidence=0.75,
                )
            )
        segs = estimate_pitch_segments(dets, w=720, h=1280, distance_m=18.44)
        self.assertEqual(len(segs), 1)
        self.assertGreater(segs[0][2], 90.0)

    def test_dynamic_half_frame_pad_vs_sparse_30fps_protection(self) -> None:
        # 1) 三幀差分端點動態半幀補償：0.5 * min(33.4, median_dt)
        self.assertAlmostEqual(
            compute_temporal_half_frame_pad_ms([i * (1000.0 / 60.0) for i in range(10)]),
            0.5 * (1000.0 / 60.0),
            places=2,
        )
        self.assertAlmostEqual(
            compute_temporal_half_frame_pad_ms([i * (1000.0 / 120.0) for i in range(10)]),
            0.5 * (1000.0 / 120.0),
            places=2,
        )
        self.assertAlmostEqual(
            compute_temporal_half_frame_pad_ms([i * 33.333 for i in range(10)]),
            0.5 * 33.333,
            places=2,
        )

        # 2) 30fps 稀疏掉幀補偵測嚴格保留 33.37ms
        ts_sparse_30 = [0.0, 66.67, 100.0, 133.33, 166.67, 200.0, 233.33, 266.67, 300.0, 333.33, 366.67, 400.0, 440.0]
        dets_30 = [
            Detection(
                frame_idx=i,
                timestamp_ms=ts,
                x=300.0 + 7.0 * i,
                y=240.0 + 4.0 * i,
                width=max(4.0, 12.0 - 0.6 * i),
                height=max(4.0, 12.0 - 0.6 * i),
                confidence=0.80,
            )
            for i, ts in enumerate(ts_sparse_30)
        ]
        segs_30 = estimate_pitch_segments(dets_30, w=720, h=1280, adjust_for_sparse_detections=True)
        self.assertEqual(len(segs_30), 1)
        # 首幀步長 66.67 > 45ms，應套用精確 33.37ms
        self.assertAlmostEqual(segs_30[0][0][0].flight_timestamp_offset_ms or 0.0, 33.37, places=2)

        # 3) 60fps 高速串流出現單幀掉幀 (median_dt=16.67 <= 22.0, 首步=33.33 > 16.67*1.65) 應依 16.67ms 縮放
        ts_sparse_60 = [0.0] + [i * (1000.0 / 60.0) for i in range(2, 26)]
        dets_60 = [
            Detection(
                frame_idx=i,
                timestamp_ms=ts,
                x=300.0 + 3.5 * i,
                y=240.0 + 2.0 * i,
                width=max(4.0, 12.0 - 0.3 * i),
                height=max(4.0, 12.0 - 0.3 * i),
                confidence=0.80,
            )
            for i, ts in enumerate(ts_sparse_60)
        ]
        segs_60 = estimate_pitch_segments(dets_60, w=720, h=1280, adjust_for_sparse_detections=True)
        self.assertEqual(len(segs_60), 1)
        self.assertAlmostEqual(segs_60[0][0][0].flight_timestamp_offset_ms or 0.0, 1000.0 / 60.0, places=2)

    def test_temporal_rejects_excessive_short_axis(self) -> None:
        # 短軸厚度超過 max_short_axis (18px @ 540p) 的寬大移動物體（如揮臂或球棒）不應被當作棒球連成軌跡
        frames: list[np.ndarray] = []
        times: list[float] = []
        for i in range(20):
            times.append(i * (1000.0 / 30.0))
            img = np.full((540, 540, 3), 50, dtype=np.uint8)
            if 3 <= i <= 14:
                # 每幀移動 32px（大於方塊寬度，避免相鄰幀自重疊變細），確保差分後完整呈現 26x22 寬大區塊
                cx = 80 + (i - 3) * 32
                cy = 240
                cv2.rectangle(img, (cx - 13, cy - 11), (cx + 13, cy + 11), (200, 200, 200), -1)  # 26x22 短軸 > 18
            frames.append(img)
        self.assertEqual(extract_temporal_ball_tracks(frames, fps=30.0, frame_timestamps_ms=times), [])

    def test_temporal_handheld_fallback_recovers_close_up_pitch(self) -> None:
        # 底部 20% 模擬近景投手跨步揮動導致全畫面變動率約 20% (>14% 嚴格門檻)，輕度手持兜底應仍可穩定追蹤高反差飛球
        frames: list[np.ndarray] = []
        times: list[float] = []
        for i in range(22):
            times.append(i * (1000.0 / 30.0))
            img = np.full((540, 540, 3), 60, dtype=np.uint8)
            sway_val = 115 if i % 2 == 0 else 65
            img[int(540 * 0.79) :, :, :] = sway_val
            k = i - 3
            if 0 <= k < 14:
                cx = 140 + k * 14
                cy = 200 + k * 5
                sz = max(4, int(round(10 - k * 0.45)))
                cv2.rectangle(img, (cx - sz // 2, cy - sz // 2), (cx + sz // 2, cy + sz // 2), (235, 235, 235), -1)
            frames.append(img)
        tracks = extract_temporal_ball_tracks(frames, fps=30.0, frame_timestamps_ms=times)
        self.assertTrue(len(tracks) >= 1 and len(tracks[0]) >= 10)

    def test_blood_core_bridge_active_and_parity(self) -> None:
        from blood_core_bridge import get_blood_core

        blood = get_blood_core()
        self.assertIsNotNone(blood, "Blood core backend (native-cdylib or wasmtime) must be active")
        self.assertIn(getattr(blood, "backend_name", ""), ("native-cdylib", "wasmtime"))

        self.assertAlmostEqual(blood.equivalent_ball_diameter(16.0, 4.0), 8.0, places=6)
        self.assertTrue(blood.is_flight_corridor_ball(320.0, 360.0, 32.0, 8.0, 1280.0, 720.0, False, 4.5))
        self.assertFalse(blood.is_flight_corridor_ball(640.0, 360.0, 180.0, 43.0, 1280.0, 720.0, False, 4.5))

        mean_err, max_err, ay_curv = blood.fit_quadratic_residual(
            [100.0, 125.0, 150.0, 175.0, 200.0],
            [100.0, 99.375, 102.5, 109.375, 120.0],
            [0.0, 100.0, 200.0, 300.0, 400.0],
        )
        self.assertLess(mean_err, 1e-6)
        self.assertLess(max_err, 1e-6)
        self.assertAlmostEqual(ay_curv, 30.0, places=5)

        self.assertTrue(
            blood.has_approaching_perspective(
                [100.0, 102.0, 105.0, 109.0, 116.0, 126.0],
                [200.0, 202.0, 205.0, 210.0, 218.0, 230.0],
                [0.0, 33.0, 66.0, 99.0, 132.0, 165.0],
                [4.0, 4.2, 4.6, 5.1, 7.2, 8.4],
            )
        )


if __name__ == "__main__":
    unittest.main()
