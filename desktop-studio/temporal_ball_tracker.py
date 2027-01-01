#!/usr/bin/env python3
"""
Hybrid Pose-Gated 3-Frame Temporal-Difference Ballistic Ball Tracker
--------------------------------------------------------------------
Recovers tiny (2-14px) flying baseballs in unseen outdoor stadiums, portrait IG
screen recordings (e.g. wba_shirakawa.mp4), and high-motion-blur fastballs where
single-frame 320px/640px YOLO misses the ball.

Core guarantees:
1. Camera-Pan & Shake Rejection: computes fast global frame MAD + changed-pixel
   ratio; skips frames where the camera is panning/zooming (e.g. panning to a
   tripod after the pitch).
2. Pose Release-Window & Pitcher-Body/Pants Exclusion: masks out the pitcher's
   torso/legs/pants using 17-keypoint skeleton boxes and anchors track start to
   the verified throwing-wrist release window.
3. Perspective-Aware Ballistic Linking: handles 3D behind-pitcher perspective
   deceleration (step size shrinking smoothly as 1/Z^2) AND behind-catcher /
   side-view flights, across 30/60/120fps via fps-scaled temporal stride.
4. Strict Quadratic Smoothness + Glove-Stop Finalization: fits a 2D parabola
   x(t), y(t) and trims any pre-release arm artifacts or post-catch dead frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

try:
    from blood_core_bridge import get_blood_core as _get_blood_core
except Exception:  # pragma: no cover
    _get_blood_core = lambda: None  # type: ignore[assignment]


@dataclass
class TemporalBlob:
    x: float
    y: float
    w: float
    h: float
    area: float
    brightness: float
    polarity: int  # +1 bright ball, -1 dark ball against bright sky


@dataclass
class TemporalDetection:
    frame_idx: int
    timestamp_ms: float
    x: float
    y: float
    width: float
    height: float
    confidence: float


def _pitcher_exclusion_boxes(
    pose_state: Any, proc_w: int, proc_h: int, orig_w: int, orig_h: int
) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[Tuple[float, float]], Optional[Tuple[float, float]], float]:
    """Return (body_pants_box, throwing_wrist_xy, glove_wrist_xy, torso_proc) in proc coordinates."""
    if pose_state is None or getattr(pose_state, "keypoints", None) is None:
        return None, None, None, 0.0
    kp = pose_state.keypoints
    sx = proc_w / max(1.0, float(orig_w))
    sy = proc_h / max(1.0, float(orig_h))

    # COCO indices: 5,6 shoulders; 9,10 wrists; 11,12 hips; 13,14 knees; 15,16 ankles
    sh_ys = [float(kp[k, 1]) * sy for k in (5, 6) if kp[k, 2] > 0.25]
    hp_ys = [float(kp[k, 1]) * sy for k in (11, 12) if kp[k, 2] > 0.25]
    torso = abs(float(np.mean(hp_ys)) - float(np.mean(sh_ys))) if (sh_ys and hp_ys) else proc_h * 0.14
    torso = max(14.0, torso)

    hand = getattr(pose_state, "throwing_hand", "R")
    w_idx = 10 if hand == "R" else 9
    g_idx = 9 if hand == "R" else 10
    wrist_xy = (float(kp[w_idx, 0]) * sx, float(kp[w_idx, 1]) * sy) if kp[w_idx, 2] > 0.25 else None
    glove_xy = (float(kp[g_idx, 0]) * sx, float(kp[g_idx, 1]) * sy) if kp[g_idx, 2] > 0.25 else None

    # Lower-body + torso + non-throwing elbow box to reject pants, cleats, jersey, and glove-side arm
    # (head keypoints 0,3,4 are checked separately at track-end so ear-level ball release is never masked!)
    g_elbow = 7 if hand == "R" else 8
    body_pts = [(float(kp[k, 0]) * sx, float(kp[k, 1]) * sy) for k in (5, 6, g_elbow, 11, 12, 13, 14, 15, 16) if kp[k, 2] > 0.25]
    if len(body_pts) < 3:
        return None, wrist_xy, glove_xy, torso

    xs = [p[0] for p in body_pts]
    ys = [p[1] for p in body_pts]
    pad_x = torso * 0.24
    pad_y_top = torso * 0.10
    pad_y_bot = torso * 0.16
    box = (min(xs) - pad_x, min(ys) - pad_y_top, max(xs) + pad_x, max(ys) + pad_y_bot)
    return box, wrist_xy, glove_xy, torso


def _fit_quadratic_residual(pts: Sequence[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    """Fit x(u), y(u) = a*u^2 + b*u + c for u in [0, 1]; return (mean_err_px, max_err_px, ay_curvature)."""
    n = len(pts)
    if n < 4:
        return 999.0, 999.0, 0.0
    blood = _get_blood_core()
    if blood is not None:
        return blood.fit_quadratic_residual(  # type: ignore[attr-defined]
            [float(p[0]) for p in pts],
            [float(p[1]) for p in pts],
            [float(p[2]) for p in pts],
        )
    t0 = pts[0][2]
    dt_span = max(1.0, pts[-1][2] - t0)
    u = np.array([(p[2] - t0) / dt_span for p in pts], dtype=np.float64)
    xs = np.array([p[0] for p in pts], dtype=np.float64)
    ys = np.array([p[1] for p in pts], dtype=np.float64)
    A = np.vstack([u * u, u, np.ones_like(u)]).T
    cx, *_ = np.linalg.lstsq(A, xs, rcond=None)
    cy, *_ = np.linalg.lstsq(A, ys, rcond=None)
    ex = A @ cx - xs
    ey = A @ cy - ys
    errs = np.hypot(ex, ey)
    # In image coords (y downward), gravity produces positive quadratic curvature cy[0] > 0 (rises then falls)
    return float(np.mean(errs)), float(np.max(errs)), float(cy[0])


def filter_dominant_releases(release_events: Optional[Sequence[Any]], fps: float) -> List[Any]:
    """Suppress weak pre-windup hand-raise peaks sitting within 3.5s of a dominant release peak."""
    if not release_events:
        return []
    strong = [e for e in release_events if getattr(e, "peak_score", 0.0) >= 3.5] or list(release_events)
    if len(strong) <= 1:
        return strong
    win_frames = int(round(fps * 3.5))
    kept: List[Any] = []
    for ev in strong:
        sc = float(getattr(ev, "peak_score", 0.0))
        rf = int(getattr(ev, "release_frame", 0))
        dominated = any(
            o is not ev
            and abs(int(getattr(o, "release_frame", 0)) - rf) <= win_frames
            and float(getattr(o, "peak_score", 0.0)) >= max(10.0, sc * 3.2)
            for o in strong
        )
        if not dominated:
            kept.append(ev)
    return kept or strong


def _equiv_diameter(w: float, h: float) -> float:
    """計算等效直徑 sqrt(w * h)，避免高速運動模糊單軸拉長干擾透視尺寸比例。"""
    blood = _get_blood_core()
    if blood is not None:
        return blood.equivalent_ball_diameter(float(w), float(h))  # type: ignore[attr-defined]
    return math.sqrt(max(1.0, float(w) * float(h)))


def _has_approaching_perspective(track) -> bool:
    third = len(track) // 3
    if third < 2:
        return False
    blood = _get_blood_core()
    if blood is not None:
        return blood.has_approaching_perspective(  # type: ignore[attr-defined]
            [float(node.x) for _, _, node in track],
            [float(node.y) for _, _, node in track],
            [float(ts) for _, ts, _ in track],
            [_equiv_diameter(node.w, node.h) for _, _, node in track],
        )
    early, middle, late = track[:third], track[third:-third], track[-third:]

    def median_size(part):
        sizes = sorted(_equiv_diameter(node.w, node.h) for _, _, node in part)
        return sizes[len(sizes) // 2]

    def rate(part):
        _, start_ms, a = part[0]
        _, end_ms, b = part[-1]
        return math.hypot(b.x - a.x, b.y - a.y) / max(1, end_ms - start_ms)

    established = max(median_size(early), median_size(middle))
    end_size = median_size(late)
    return end_size >= established * 1.55 or (
        end_size >= established * 1.1 and rate(late) >= 1.38 * rate(early)
    )


def extract_temporal_ball_tracks(
    frames: List[np.ndarray],
    fps: float,
    pose_states: Optional[Sequence[Any]] = None,
    release_events: Optional[Sequence[Any]] = None,
    allowed_frames: Optional[set[int]] = None,
    target_short_side: int = 540,
    camera_angle: str = 'behind_pitcher',
    reception_check: Optional[Callable[[int, float, float], bool]] = None,
    horizontal_bounds: Optional[Tuple[float, float]] = None,
    difference_interval_ms: float = 31.25,
    frame_timestamps_ms: Optional[Sequence[float]] = None,
    relaxed_camera_motion: bool = False,
) -> List[List[TemporalDetection]]:
    # 若預設主步長 (~31ms) 因高速長拖影首尾自消或環境干擾未能檢出，自動以大步長 (~58ms) 與輕度手持微晃高對比度模式依序重試
    tracks = _extract_temporal_tracks_pass(
        frames=frames,
        fps=fps,
        pose_states=pose_states,
        release_events=release_events,
        allowed_frames=allowed_frames,
        target_short_side=target_short_side,
        camera_angle=camera_angle,
        reception_check=reception_check,
        horizontal_bounds=horizontal_bounds,
        difference_interval_ms=difference_interval_ms,
        frame_timestamps_ms=frame_timestamps_ms,
        relaxed_camera_motion=relaxed_camera_motion,
    )
    if not tracks and horizontal_bounds is None and difference_interval_ms < 50.0:
        tracks = _extract_temporal_tracks_pass(
            frames=frames,
            fps=fps,
            pose_states=pose_states,
            release_events=release_events,
            allowed_frames=allowed_frames,
            target_short_side=target_short_side,
            camera_angle=camera_angle,
            reception_check=reception_check,
            horizontal_bounds=horizontal_bounds,
            difference_interval_ms=58.0,
            frame_timestamps_ms=frame_timestamps_ms,
            relaxed_camera_motion=relaxed_camera_motion,
        )
    if not tracks and not relaxed_camera_motion and horizontal_bounds is None:
        tracks = _extract_temporal_tracks_pass(
            frames=frames,
            fps=fps,
            pose_states=pose_states,
            release_events=release_events,
            allowed_frames=allowed_frames,
            target_short_side=target_short_side,
            camera_angle=camera_angle,
            reception_check=reception_check,
            horizontal_bounds=horizontal_bounds,
            difference_interval_ms=difference_interval_ms,
            frame_timestamps_ms=frame_timestamps_ms,
            relaxed_camera_motion=True,
        )
    return tracks


def _merge_collinear_fragments(
    blobs: List[TemporalBlob],
    ux: float,
    uy: float,
    pred_spd: float,
    max_dim: int,
    max_short_axis: int,
) -> List[TemporalBlob]:
    """沿運動方向合併同極性斷裂拖影碎片（間距 <= max(8, spd*0.5) 且垂直切線偏差 <= 4px）。"""
    if len(blobs) <= 1:
        return blobs
    along_limit = max(8.0, pred_spd * 0.5)
    perp_limit = 4.0
    used = [False] * len(blobs)
    merged: List[TemporalBlob] = []
    for i, base in enumerate(blobs):
        if used[i]:
            continue
        used[i] = True
        group = [base]
        changed = True
        while changed:
            changed = False
            gx0 = min(b.x - b.w * 0.5 for b in group)
            gx1 = max(b.x + b.w * 0.5 for b in group)
            gy0 = min(b.y - b.h * 0.5 for b in group)
            gy1 = max(b.y + b.h * 0.5 for b in group)
            gcx = (gx0 + gx1) * 0.5
            gcy = (gy0 + gy1) * 0.5
            for j, cand in enumerate(blobs):
                if used[j] or cand.polarity != base.polarity:
                    continue
                dx = cand.x - gcx
                dy = cand.y - gcy
                # 計算邊界到邊界的大致沿軸距離與垂直偏差
                along_proj = dx * ux + dy * uy
                perp_dist = abs(-dx * uy + dy * ux)
                gap_along = max(0.0, abs(along_proj) - (max(gx1 - gx0, gy1 - gy0) + max(cand.w, cand.h)) * 0.5)
                if gap_along <= along_limit and perp_dist <= perp_limit:
                    nx0 = min(gx0, cand.x - cand.w * 0.5)
                    nx1 = max(gx1, cand.x + cand.w * 0.5)
                    ny0 = min(gy0, cand.y - cand.h * 0.5)
                    ny1 = max(gy1, cand.y + cand.h * 0.5)
                    nw, nh = nx1 - nx0, ny1 - ny0
                    aspect = max(nw, nh) / max(1.0, min(nw, nh))
                    if max(nw, nh) <= max_dim and min(nw, nh) <= max_short_axis and aspect <= 5.5:
                        group.append(cand)
                        used[j] = True
                        changed = True
        if len(group) == 1:
            merged.append(base)
        else:
            x0 = min(b.x - b.w * 0.5 for b in group)
            x1 = max(b.x + b.w * 0.5 for b in group)
            y0 = min(b.y - b.h * 0.5 for b in group)
            y1 = max(b.y + b.h * 0.5 for b in group)
            total_area = sum(b.area for b in group)
            avg_br = sum(b.brightness * b.area for b in group) / max(1.0, total_area)
            merged.append(
                TemporalBlob(
                    x=(x0 + x1) * 0.5,
                    y=(y0 + y1) * 0.5,
                    w=max(1.0, x1 - x0),
                    h=max(1.0, y1 - y0),
                    area=total_area,
                    brightness=avg_br,
                    polarity=base.polarity,
                )
            )
    return merged


def _extract_temporal_tracks_pass(
    frames: List[np.ndarray],
    fps: float,
    pose_states: Optional[Sequence[Any]] = None,
    release_events: Optional[Sequence[Any]] = None,
    allowed_frames: Optional[set[int]] = None,
    target_short_side: int = 540,
    camera_angle: str = 'behind_pitcher',
    reception_check: Optional[Callable[[int, float, float], bool]] = None,
    horizontal_bounds: Optional[Tuple[float, float]] = None,
    difference_interval_ms: float = 31.25,
    frame_timestamps_ms: Optional[Sequence[float]] = None,
    relaxed_camera_motion: bool = False,
) -> List[List[TemporalDetection]]:
    if len(frames) < 7:
        return []

    times_ms = frame_timestamps_ms if frame_timestamps_ms is not None else [
        i * 1000.0 / fps for i in range(len(frames))
    ]
    orig_h, orig_w = frames[0].shape[:2]
    # Scale by short side so portrait 590x1280 stays crisp (540x1172) and tiny 4px balls don't vanish!
    scale = min(1.0, target_short_side / max(1.0, float(min(orig_w, orig_h))))
    proc_w = max(64, int(round(orig_w * scale)))
    proc_h = max(64, int(round(orig_h * scale)))
    inv_sx = orig_w / float(proc_w)
    inv_sy = orig_h / float(proc_h)

    # Frame stride so temporal difference spans ~33ms regardless of 30/60/120fps
    stride = max(1, round(fps * difference_interval_ms / 1000))

    # Build strong release anchors if pose events exist (suppressing weak windup spikes)
    strong_releases: List[Any] = filter_dominant_releases(release_events, fps)

    # Determine frame indices to inspect
    if strong_releases:
        dom_frames: set[int] = set()
        for ev in strong_releases:
            dom_frames.update(range(ev.window_start_frame, ev.window_end_frame + 1))
        if allowed_frames:
            dom_frames &= allowed_frames
        active_indices = sorted(i for i in dom_frames if stride <= i < len(frames) - stride)
    elif allowed_frames:
        min_idx = max(stride, min(allowed_frames))
        max_idx = min(len(frames) - 1 - stride, max(allowed_frames))
        active_indices = [i for i in range(min_idx, max_idx + 1) if i in allowed_frames]
    else:
        active_indices = list(range(stride, len(frames) - stride))

    if len(active_indices) < 6:
        return []

    # Pre-convert needed grayscale frames (lazily only around active_indices)
    needed = set()
    for i in active_indices:
        needed.add(i - stride)
        needed.add(i)
        needed.add(i + stride)

    grays: dict[int, np.ndarray] = {}

    def _ensure_gray(idx: int) -> Optional[np.ndarray]:
        if idx in grays:
            return grays[idx]
        if 0 <= idx < len(frames):
            fr = frames[idx]
            if scale < 0.999:
                fr = cv2.resize(fr, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
            grays[idx] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.int16)
            return grays[idx]
        return None

    for i in sorted(needed):
        _ensure_gray(i)

    # Vertical search bounds (exclude extreme top status bar & bottom UI/shoes)
    y_min = int(proc_h * 0.06)
    y_max = int(proc_h * 0.80)
    left, right = horizontal_bounds if horizontal_bounds is not None else (0.02, 0.98)
    x_min = int(proc_w * left)
    x_max = int(proc_w * right)

    # 自適應連通域尺度上限（放寬長寬比至 5.5 與短軸厚度上限，保留高速模糊拉長拖影）
    dim_scale = min(proc_w, proc_h) / 540.0
    max_dim = max(20, int(round(48 * dim_scale)))
    max_short_axis = max(10, int(round(18 * dim_scale)))
    max_area = max(160, int(round(560 * dim_scale * dim_scale)))

    cands_by_frame: List[Tuple[int, float, List[TemporalBlob]]] = []

    for i in active_indices:
        if (i - stride) not in grays or i not in grays or (i + stride) not in grays:
            continue
        prev_g = grays[i - stride]
        curr_g = grays[i]
        next_g = grays[i + stride]

        # 1) Camera-pan / shake rejection (fast strided subsample)
        #    嚴格模式維持 mad<=4.0 & changed<=0.14；僅在無軌跡回退至輕度手持微晃模式時放寬至 mad<=5.5 & changed<=0.28 並提高差分對比度門檻
        abs_prev = np.abs(curr_g[::4, ::4] - prev_g[::4, ::4])
        abs_next = np.abs(curr_g[::4, ::4] - next_g[::4, ::4])
        mad = float(np.median(abs_prev))
        changed_frac = float(np.mean(abs_prev >= 14))
        changed_frac2 = float(np.mean(abs_next >= 14))
        max_mad = 5.5 if relaxed_camera_motion else 4.0
        max_changed = 0.28 if relaxed_camera_motion else 0.14
        if mad > max_mad or changed_frac > max_changed or changed_frac2 > max_changed:
            continue

        # 2) 3-frame temporal difference (bright ball OR dark ball against bright sky)
        sub_p = prev_g[y_min:y_max, x_min:x_max]
        sub_c = curr_g[y_min:y_max, x_min:x_max]
        sub_n = next_g[y_min:y_max, x_min:x_max]
        d1 = sub_c - sub_p
        d2 = sub_c - sub_n

        bright_min = 100 if relaxed_camera_motion else 92
        bright_diff = 18 if relaxed_camera_motion else 14
        dark_bg = 175 if relaxed_camera_motion else 170
        dark_diff = -20 if relaxed_camera_motion else -18
        bright_mask = (sub_c >= bright_min) & (d1 >= bright_diff) & (d2 >= bright_diff)
        dark_mask = (sub_p >= dark_bg) & (sub_n >= dark_bg) & (d1 <= dark_diff) & (d2 <= dark_diff)

        # Pitcher body/pants/glove exclusion (for this frame)
        st = pose_states[i] if (pose_states is not None and i < len(pose_states)) else None
        body_box, wrist_xy, glove_xy, torso = _pitcher_exclusion_boxes(st, proc_w, proc_h, orig_w, orig_h)

        blobs: List[TemporalBlob] = []
        blobs_a2: List[TemporalBlob] = []
        for mask_bool, pol in ((bright_mask, 1), (dark_mask, -1)):
            if not np.any(mask_bool):
                continue
            num, _, stats, centroids = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
            for k in range(1, num):
                area = int(stats[k, cv2.CC_STAT_AREA])
                bw = int(stats[k, cv2.CC_STAT_WIDTH])
                bh = int(stats[k, cv2.CC_STAT_HEIGHT])
                if area < 2 or area > max_area:
                    continue
                if max(bw, bh) > max_dim or min(bw, bh) > max_short_axis:
                    continue
                aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
                if aspect > 5.5:
                    continue
                cx = float(centroids[k][0]) + x_min
                cy = float(centroids[k][1]) + y_min
                if area == 2:
                    # Require strong combined temporal contrast for 2px distant balls to avoid sensor noise
                    ry = min(proc_h - 1, max(0, int(round(cy))))
                    rx = min(proc_w - 1, max(0, int(round(cx))))
                    cd1 = int(curr_g[ry, rx] - prev_g[ry, rx])
                    cd2 = int(curr_g[ry, rx] - next_g[ry, rx])
                    if pol == 1:
                        if (cd1 + cd2) < 34:
                            continue
                    else:
                        if (cd1 + cd2) > -40:
                            continue
                # Reject blobs inside pitcher's torso/pants/legs unless right next to throwing wrist
                if camera_angle != "behind_catcher" and body_box is not None:
                    bx0, by0, bx1, by1 = body_box
                    if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                        near_wrist = wrist_xy is not None and math.hypot(cx - wrist_xy[0], cy - wrist_xy[1]) <= torso * 0.45
                        if not near_wrist:
                            continue
                # Reject blobs sitting directly on pitcher's non-throwing glove hand
                if camera_angle != "behind_catcher" and glove_xy is not None and torso > 0:
                    if math.hypot(cx - glove_xy[0], cy - glove_xy[1]) <= torso * 0.28:
                        continue
                br = float(curr_g[min(proc_h - 1, max(0, int(round(cy)))), min(proc_w - 1, max(0, int(round(cx))))])
                tb = TemporalBlob(x=cx, y=cy, w=float(bw), h=float(bh), area=float(area), brightness=br, polarity=pol)
                if area == 2:
                    blobs_a2.append(tb)
                else:
                    blobs.append(tb)

        # Only include up to 12 brightest 2px distant-ball blobs in clean/low-clutter frames (<=25 larger blobs)
        if len(blobs) <= 85:
            if len(blobs) <= 25 and blobs_a2:
                rem = min(12, 45 - len(blobs))
                if rem > 0:
                    if len(blobs_a2) > rem:
                        blobs_a2.sort(key=lambda b: b.brightness, reverse=True)
                    blobs.extend(blobs_a2[:rem])
            if blobs:
                cands_by_frame.append((i, round(times_ms[i], 2), blobs))

    if len(cands_by_frame) < 6:
        return []

    # 3) Perspective-aware ballistic linking
    max_step_base = max(48.0, proc_w * 0.16)
    min_step_base = max(1.0, proc_w * 0.0020)
    max_gap_frames = max(3, int(round(fps * 0.105)))  # allow 1-2 dropped/occluded frames (~100ms)

    # Group candidates by time windows (one pitch per release window if available, else global)
    # Track format: list of (frame_idx, ts_ms, blob)
    scored_tracks: List[Tuple[float, List[Tuple[int, float, TemporalBlob]]]] = []

    release_delay = 0.46 if difference_interval_ms > 50 else 0.25
    for a in range(len(cands_by_frame) - 5):
        f_a, ts_a, blobs_a = cands_by_frame[a]
        # If strong release events exist, prioritize starting near one
        matched_rel = None
        if strong_releases:
            for ev in strong_releases:
                if ev.window_start_frame - 2 <= f_a <= ev.release_frame + max(8, round(fps * release_delay)):
                    matched_rel = ev
                    break
            if matched_rel is None:
                continue

        approaching = camera_angle == "behind_catcher"
        source_pose = pose_states[f_a].keypoints if approaching and pose_states is not None else None
        head = source_pose[[0, 3, 4]] if source_pose is not None else None
        head = head[head[:, 2] >= 0.25, :2] if head is not None else None
        if head is not None and len(head):
            head_xy = head.mean(axis=0)
            _, _, _, torso = _pitcher_exclusion_boxes(pose_states[f_a], proc_w, proc_h, orig_w, orig_h)
            head_x, head_y = head_xy[0] / inv_sx, head_xy[1] / inv_sy
        else:
            torso = 0
            head_x = head_y = 0
        for b0 in blobs_a:
            if approaching and max(b0.w, b0.h) > max(5, min(proc_w, proc_h) * 0.024):
                continue
            if torso > 0 and math.hypot(b0.x - head_x, b0.y - head_y) <= torso * 0.3:
                continue
            # Try each valid 2nd-step seed within next 1..2 frames to establish initial velocity vector
            seeds: List[Tuple[int, float, TemporalBlob]] = []
            for b in range(a + 1, min(len(cands_by_frame), a + 4)):
                f_b, ts_b, blobs_b = cands_by_frame[b]
                df = f_b - f_a
                if df <= 0 or df > max_gap_frames:
                    continue
                for cand in blobs_b:
                    if cand.polarity != b0.polarity:
                        continue
                    dist = math.hypot(cand.x - b0.x, cand.y - b0.y)
                    if min_step_base * df <= dist <= max_step_base * df:
                        seeds.append((b, dist, cand))

            # Keep top 6 plausible initial seeds per start blob (prefer area>=3 over 2px specks)
            seeds.sort(key=lambda item: (0 if item[2].area >= 3 else 1, item[1]))
            for seed_entry_idx, _, b1 in seeds[:6]:
                f_b, ts_b, _ = cands_by_frame[seed_entry_idx]
                track: List[Tuple[int, float, TemporalBlob]] = [(f_a, ts_a, b0), (f_b, ts_b, b1)]
                df0 = max(1, f_b - f_a)
                vx = (b1.x - b0.x) / df0
                vy = (b1.y - b0.y) / df0
                prev_speed = math.hypot(vx, vy)
                speed_ratio = 1.08 if approaching else 0.85

                def _recover_low_contrast_blob(
                    f_target: int,
                    px: float,
                    py: float,
                    ux_dir: float,
                    uy_dir: float,
                    spd_val: float,
                    pol_target: int,
                    ref_b: TemporalBlob,
                    df_step: int,
                ) -> Optional[TemporalBlob]:
                    """針對高速運動模糊中間幀進行局部低對比度補采，並沿運動方向合併碎塊。"""
                    g_c = _ensure_gray(f_target)
                    g_p = _ensure_gray(f_target - stride)
                    g_n = _ensure_gray(f_target + stride)
                    if g_c is None or g_p is None or g_n is None:
                        return None
                    r_box = int(round(max(12.0, min(40.0, spd_val * df_step * 0.6))))
                    rx0 = max(x_min, int(round(px - r_box)))
                    rx1 = min(x_max, int(round(px + r_box + 1)))
                    ry0 = max(y_min, int(round(py - r_box)))
                    ry1 = min(y_max, int(round(py + r_box + 1)))
                    if rx1 <= rx0 + 2 or ry1 <= ry0 + 2:
                        return None
                    sc_p = g_c[ry0:ry1, rx0:rx1]
                    sp_p = g_p[ry0:ry1, rx0:rx1]
                    sn_p = g_n[ry0:ry1, rx0:rx1]
                    d1_p = sc_p - sp_p
                    d2_p = sc_p - sn_p
                    if pol_target == 1:
                        m_p = (sc_p >= 78) & (d1_p >= 9) & (d2_p >= 9)
                    else:
                        m_p = (sp_p >= 150) & (sn_p >= 150) & (d1_p <= -12) & (d2_p <= -12)
                    if not np.any(m_p):
                        return None
                    num_p, _, stats_p, cent_p = cv2.connectedComponentsWithStats(m_p.astype(np.uint8), connectivity=8)
                    st_p = pose_states[f_target] if (pose_states is not None and f_target < len(pose_states)) else None
                    b_box, w_xy, g_xy, t_sz = _pitcher_exclusion_boxes(st_p, proc_w, proc_h, orig_w, orig_h)
                    frags: List[TemporalBlob] = []
                    for kk in range(1, num_p):
                        a_k = int(stats_p[kk, cv2.CC_STAT_AREA])
                        bw_k = int(stats_p[kk, cv2.CC_STAT_WIDTH])
                        bh_k = int(stats_p[kk, cv2.CC_STAT_HEIGHT])
                        if a_k < 2 or a_k > max_area:
                            continue
                        if max(bw_k, bh_k) > max_dim or min(bw_k, bh_k) > max_short_axis:
                            continue
                        if max(bw_k, bh_k) / max(1.0, float(min(bw_k, bh_k))) > 5.5:
                            continue
                        cx_k = float(cent_p[kk][0]) + rx0
                        cy_k = float(cent_p[kk][1]) + ry0
                        if camera_angle != "behind_catcher" and b_box is not None:
                            bx0, by0, bx1, by1 = b_box
                            if bx0 <= cx_k <= bx1 and by0 <= cy_k <= by1:
                                near_w = w_xy is not None and math.hypot(cx_k - w_xy[0], cy_k - w_xy[1]) <= t_sz * 0.45
                                if not near_w:
                                    continue
                        if camera_angle != "behind_catcher" and g_xy is not None and t_sz > 0:
                            if math.hypot(cx_k - g_xy[0], cy_k - g_xy[1]) <= t_sz * 0.28:
                                continue
                        br_k = float(g_c[min(proc_h - 1, max(0, int(round(cy_k)))), min(proc_w - 1, max(0, int(round(cx_k))))])
                        frags.append(TemporalBlob(cx_k, cy_k, float(bw_k), float(bh_k), float(a_k), br_k, pol_target))
                    if not frags:
                        return None
                    frags = _merge_collinear_fragments(frags, ux_dir, uy_dir, spd_val, max_dim, max_short_axis)
                    best_f: Optional[TemporalBlob] = None
                    best_fe = 1e9
                    for cand in frags:
                        dx_k = cand.x - ref_b.x
                        dy_k = cand.y - ref_b.y
                        step_dk = math.hypot(dx_k, dy_k)
                        if step_dk < min_step_base * 0.55 * df_step or step_dk > max_step_base * df_step:
                            continue
                        err_k = math.hypot(cand.x - px, cand.y - py)
                        if err_k <= max(12.0, spd_val * df_step * 0.6) and err_k < best_fe:
                            best_fe = err_k
                            best_f = cand
                    return best_f

                for c in range(seed_entry_idx + 1, len(cands_by_frame)):
                    f_c, ts_c, blobs_c = cands_by_frame[c]
                    last_f, last_ts, last_b = track[-1]
                    df = f_c - last_f
                    if df > max_gap_frames:
                        break
                    if ts_c - ts_a > 920.0:
                        break

                    # 若當前與上一幀之間存在被跳過的空白幀（例如中間幀僅有低對比度模糊拖影），先嘗試局部低對比補采
                    if df > 1 and len(track) >= 2 and prev_speed > 0.5:
                        for f_mid in range(last_f + 1, f_c):
                            if f_mid < stride or f_mid >= len(frames) - stride:
                                continue
                            df_m = f_mid - last_f
                            pred_vx_m = vx * speed_ratio
                            pred_vy_m = vy * speed_ratio
                            pred_spd_m = math.hypot(pred_vx_m, pred_vy_m)
                            if pred_spd_m <= 0.5:
                                continue
                            pmx = last_b.x + pred_vx_m * df_m
                            pmy = last_b.y + pred_vy_m * df_m
                            m_norm = math.hypot(pred_vx_m, pred_vy_m) + 1e-6
                            rec_mid = _recover_low_contrast_blob(
                                f_mid, pmx, pmy, pred_vx_m / m_norm, pred_vy_m / m_norm,
                                pred_spd_m, b0.polarity, last_b, df_m,
                            )
                            if rec_mid is not None:
                                new_vx = (rec_mid.x - last_b.x) / df_m
                                new_vy = (rec_mid.y - last_b.y) / df_m
                                new_spd = math.hypot(new_vx, new_vy)
                                if prev_speed > 1.5:
                                    inst_ratio = max(0.55, min(1.6 if approaching else 1.35, new_spd / prev_speed))
                                    speed_ratio = 0.5 * speed_ratio + 0.5 * inst_ratio
                                vx, vy = new_vx, new_vy
                                prev_speed = new_spd
                                track.append((f_mid, round(times_ms[f_mid], 2), rec_mid))
                                last_f, last_ts, last_b = track[-1]

                    df = f_c - last_f
                    if df <= 0 or df > max_gap_frames:
                        continue

                    # Perspective-aware predicted velocity & position
                    pred_vx = vx * speed_ratio
                    pred_vy = vy * speed_ratio
                    pred_x = last_b.x + pred_vx * df
                    pred_y = last_b.y + pred_vy * df
                    pred_spd = math.hypot(pred_vx, pred_vy)
                    v_norm_dir = math.hypot(pred_vx, pred_vy) + 1e-6
                    ux_dir, uy_dir = pred_vx / v_norm_dir, pred_vy / v_norm_dir

                    # Search radius scales with predicted step (tight when slow near plate, wider near hand)
                    tol = max(7.5, min(28.0, pred_spd * df * 0.55 + 5.0))

                    # 若球在高速拖影下斷裂成同極性兩小塊，先沿運動方向合併候選碎片
                    merged_cands = _merge_collinear_fragments(
                        [b for b in blobs_c if b.polarity == b0.polarity],
                        ux_dir, uy_dir, pred_spd, max_dim, max_short_axis,
                    )

                    best_cand = None
                    best_err = 1e9
                    for cand in merged_cands:
                        dx = cand.x - last_b.x
                        dy = cand.y - last_b.y
                        step_d = math.hypot(dx, dy)
                        if step_d < min_step_base * 0.65 * df or step_d > max_step_base * df:
                            continue
                        step_spd = step_d / df
                        # Forward direction consistency — relax slightly for slow dead-center rainbow-arc apex where gravity bends vy downward
                        v_norm = math.hypot(vx, vy) + 1e-6
                        cos_sim = (dx * vx + dy * vy) / (step_d * v_norm + 1e-6)
                        is_gravity_apex = (
                            step_spd <= 7.0
                            and prev_speed <= 12.0
                            and dy >= vy * df - 2.0
                            and dy <= vy * df + 8.5 * df
                            and abs(dx - vx * df) <= max(4.5, abs(vx * df) * 0.9 + 3.5)
                        )
                        # Smooth speed evolution (prevents wild jumps to random background blobs; allow slower apex turn)
                        min_spd_ratio = 0.22 if is_gravity_apex else 0.38
                        if prev_speed > 2.0 and not (min_spd_ratio * prev_speed <= step_spd <= (2.1 if approaching else 1.65) * prev_speed):
                            continue
                        if cos_sim < 0.68 and not is_gravity_apex:
                            continue
                        err = math.hypot(cand.x - pred_x, cand.y - pred_y)
                        eff_tol = max(tol, 12.5) if (is_gravity_apex and df >= 2) else tol
                        if err <= eff_tol and err < best_err:
                            best_err = err
                            best_cand = cand

                    # 當前幀若仍無高對比候選，嘗試對 f_c 做低對比度局部補采
                    if best_cand is None and len(track) >= 2 and pred_spd > 0.5:
                        best_cand = _recover_low_contrast_blob(
                            f_c, pred_x, pred_y, ux_dir, uy_dir, pred_spd, b0.polarity, last_b, df
                        )

                    if best_cand is not None:
                        new_vx = (best_cand.x - last_b.x) / df
                        new_vy = (best_cand.y - last_b.y) / df
                        new_spd = math.hypot(new_vx, new_vy)
                        if prev_speed > 1.5:
                            inst_ratio = max(0.55, min(1.6 if approaching else 1.35, new_spd / prev_speed))
                            speed_ratio = 0.5 * speed_ratio + 0.5 * inst_ratio
                        vx, vy = new_vx, new_vy
                        prev_speed = new_spd
                        track.append((f_c, ts_c, best_cand))

                if len(track) < 6:
                    continue

                # Trim post-catch stagnation, recoil, or late-gap catcher-glove artifacts
                core_a = max(0, len(track) // 6)
                core_b = min(len(track) - 1, (len(track) * 3) // 4)
                dir_x = track[core_b][2].x - track[core_a][2].x
                dir_y = track[core_b][2].y - track[core_a][2].y
                dir_len = math.hypot(dir_x, dir_y)
                if dir_len < proc_w * 0.014:
                    continue
                ux, uy = dir_x / dir_len, dir_y / dir_len

                end_i = len(track) - 1
                while end_i >= 6:
                    dx = track[end_i][2].x - track[end_i - 1][2].x
                    dy = track[end_i][2].y - track[end_i - 1][2].y
                    st = math.hypot(dx, dy)
                    df_tail = track[end_i][0] - track[end_i - 1][0]
                    align = (dx * ux + dy * uy) / max(1e-6, st)
                    # Cut off post-catch glove movement after a frame gap (ball vanished into mitt)
                    prev_st = math.hypot(track[end_i - 1][2].x - track[end_i - 2][2].x, track[end_i - 1][2].y - track[end_i - 2][2].y)
                    is_post_catch_gap = end_i >= 8 and df_tail >= 2 and (st > prev_st * 1.25 or st < min_step_base * 1.4)
                    if st < min_step_base * 0.75 or align < 0.10 or is_post_catch_gap:
                        end_i -= 1
                    else:
                        break
                track = track[: end_i + 1]
                if len(track) < 6:
                    continue

                # Trim pre-release backward-cocking frames (preserve genuine rising-to-apex rainbow launch!)
                start_i = 0
                while len(track) - start_i >= 6:
                    dx = track[start_i + 1][2].x - track[start_i][2].x
                    dy = track[start_i + 1][2].y - track[start_i][2].y
                    st = math.hypot(dx, dy)
                    align = (dx * ux + dy * uy) / max(1e-6, st)
                    # Allow upward launch (dy < 0) if next step also continues smoothly along arc
                    is_rainbow_launch = dy < 0 and abs(dx) <= max(6.0, abs(dy) * 1.2)
                    if align < 0.25 and not is_rainbow_launch:
                        start_i += 1
                    else:
                        break
                track = track[start_i:]
                if len(track) < 6:
                    continue

                dt_ms = track[-1][1] - track[0][1]
                span = math.hypot(track[-1][2].x - track[0][2].x, track[-1][2].y - track[0][2].y)
                if not (300.0 <= dt_ms <= 900.0):
                    continue

                # 透視尺寸一致性：改用等效直徑 sqrt(w*h)，避免單軸高速拖影扭曲 sizeRatio
                early_szs = [_equiv_diameter(p[2].w, p[2].h) for p in track[: min(3, len(track))]]
                late_szs = [_equiv_diameter(p[2].w, p[2].h) for p in track[max(0, len(track) - 3) :]]
                start_sz = max(early_szs)
                end_sz = min(late_szs)
                size_ratio = max(start_sz / max(1.0, end_sz), max(late_szs) / max(1.0, min(early_szs)))

                # Allow tight dead-center optical-axis arcs (span >= 2.2% width) when depth-shrinking is strong
                min_span = proc_w * 0.022 if (size_ratio >= 1.45 and len(track) >= 8) else proc_w * 0.055
                if span < min_span:
                    continue

                # Reject tracks that end on/inside the pitcher's own body or head/ears (even when leaning sideways on follow-through)
                if pose_states is not None:
                    end_f = track[-1][0]
                    if 0 <= end_f < len(pose_states):
                        e_st = pose_states[end_f]
                        e_box, _, _, e_torso = _pitcher_exclusion_boxes(e_st, proc_w, proc_h, orig_w, orig_h)
                        ex_p, ey_p = track[-1][2].x, track[-1][2].y
                        if e_box is not None:
                            bx0, by0, bx1, by1 = e_box
                            bh = max(20.0, by1 - by0)
                            if bx0 <= ex_p <= bx1 and by0 - bh * 0.28 <= ey_p <= by1:
                                continue
                        e_kp = getattr(e_st, "keypoints", None) if e_st is not None else None
                        if e_kp is not None and e_torso > 0:
                            sx_p = proc_w / max(1.0, float(orig_w))
                            sy_p = proc_h / max(1.0, float(orig_h))
                            head_pts = [(float(e_kp[k, 0]) * sx_p, float(e_kp[k, 1]) * sy_p) for k in (0, 3, 4) if e_kp[k, 2] > 0.25]
                            if head_pts:
                                hx = sum(p[0] for p in head_pts) / len(head_pts)
                                hy = sum(p[1] for p in head_pts) / len(head_pts)
                                if math.hypot(ex_p - hx, ey_p - hy) <= e_torso * 0.45:
                                    continue

                # Perspective can make a receding ball rise in the image toward a distant catcher.
                early_size = sum(early_szs) / len(early_szs)
                late_size = sum(late_szs) / len(late_szs)
                if approaching and (late_size < early_size * 1.12 or not _has_approaching_perspective(track)):
                    continue
                upward_rise = track[0][2].y - track[-1][2].y
                horiz_span = abs(track[-1][2].x - track[0][2].x)
                if difference_interval_ms > 50 and camera_angle == "behind_pitcher":
                    receding_ball = (len(track) >= 10 and early_size >= late_size * 1.45
                                     and min(early_szs) > max(late_szs))
                    if not receding_ball or upward_rise < proc_h * 0.09 or horiz_span > upward_rise * 0.65:
                        continue
                elif upward_rise > proc_h * 0.04 and upward_rise > horiz_span * 0.45:
                    continue

                # Check quadratic ballistic parabola smoothness + gravity curvature
                pts_for_fit = [(p[2].x, p[2].y, p[1]) for p in track]
                mean_err, max_err, ay_curv = _fit_quadratic_residual(pts_for_fit)
                err_limit = max(3.5, proc_w * 0.009)
                if mean_err > err_limit or max_err > err_limit * 2.6:
                    continue

                # Check monotonic projection along flight direction OR valid downward-curving gravity rainbow arc
                projs = [(p[2].x - track[0][2].x) * ux + (p[2].y - track[0][2].y) * uy for p in track]
                is_monotonic = not any(projs[k] <= projs[k - 1] for k in range(1, len(projs)))
                is_gravity_rainbow = ay_curv >= 4.0 and mean_err <= 2.4 and size_ratio >= 1.40 and len(track) >= 8
                if not is_monotonic and not is_gravity_rainbow:
                    continue
                end_frame, _, ball = track[-1]
                if reception_check is not None and not reception_check(end_frame, ball.x * inv_sx, ball.y * inv_sy):
                    continue

                # Score track quality (favor capturing the full release-to-glove span over dropping frame 0)
                score = (
                    len(track) * 22.0
                    + (span / proc_w) * 140.0
                    - mean_err * 6.0
                    + (18.0 if size_ratio >= 1.35 else 0.0)
                    + (10.0 if b0.polarity == 1 else 0.0)
                )

                # Bonus if start aligns tightly with detected throwing wrist & release frame
                if matched_rel is not None:
                    f_diff = abs(track[0][0] - matched_rel.release_frame)
                    if f_diff <= max(3, int(round(fps * 0.10))):
                        score += 45.0 - f_diff * 8.0
                    wx = matched_rel.wrist_xy[0] * scale
                    wy = matched_rel.wrist_xy[1] * scale
                    w_dist = math.hypot(track[0][2].x - wx, track[0][2].y - wy)
                    if w_dist <= proc_w * 0.25:
                        score += 30.0
                    elif w_dist > proc_w * 0.55:
                        score -= 45.0  # far from pitcher's throwing hand -> penalize heavily

                if camera_angle == "behind_catcher" and strong_releases:
                    _, start_ms, start_ball = track[0]
                    if not any(
                        -100 <= start_ms - event.release_ms <= 150
                        and math.hypot(start_ball.x * inv_sx - event.wrist_xy[0],
                                       start_ball.y * inv_sy - event.wrist_xy[1]) <= min(orig_w, orig_h) * 0.11
                        for event in strong_releases
                    ):
                        continue
                scored_tracks.append((score, track))

    if not scored_tracks:
        return []

    # Deduplicate overlapping tracks (keep highest-scoring non-overlapping pitch tracks)
    scored_tracks.sort(key=lambda item: item[0], reverse=True)
    chosen_tracks: List[List[TemporalDetection]] = []
    used_windows: List[Tuple[float, float]] = []

    for score, tr in scored_tracks:
        if score < 75.0:
            continue
        t0, t1 = tr[0][1], tr[-1][1]
        if any(not (t1 < u0 - 350.0 or t0 > u1 + 350.0) for u0, u1 in used_windows):
            continue
        used_windows.append((t0, t1))

        # Probe -1..-2 frames BEFORE first blob to recover motion-blurred fingertip release right at the pitcher's hand
        ext_tr = list(tr)
        for _ in range(2):
            if len(ext_tr) < 6:
                break
            f_first, ts_first, b_first = ext_tr[0]
            f_second, _, b_second = ext_tr[1]
            f_prev = f_first - 1
            if (f_prev - stride) not in grays or f_prev not in grays or (f_prev + stride) not in grays:
                break
            df_first = max(1, f_second - f_first)
            vx0 = (b_second.x - b_first.x) / df_first
            vy0 = (b_second.y - b_first.y) / df_first
            spd0 = math.hypot(vx0, vy0)
            perspective = 0.85 if camera_angle == "behind_catcher" else 1.15
            pred_px = b_first.x - vx0 * perspective
            pred_py = b_first.y - vy0 * perspective
            search_r = int(round(max(14.0, min(36.0, spd0 * 0.75 + 10.0))))
            px0 = max(0, int(round(pred_px - search_r)))
            px1 = min(proc_w, int(round(pred_px + search_r + 1)))
            py0 = max(0, int(round(pred_py - search_r)))
            py1 = min(proc_h, int(round(pred_py + search_r + 1)))
            if px1 <= px0 + 2 or py1 <= py0 + 2:
                break
            sc_patch = grays[f_prev][py0:py1, px0:px1]
            sp_patch = grays[f_prev - stride][py0:py1, px0:px1]
            sn_patch = grays[f_prev + stride][py0:py1, px0:px1]
            if b_first.polarity == 1:
                m_patch = (sc_patch >= 90) & ((sc_patch - sp_patch) >= 12) & ((sc_patch - sn_patch) >= 12)
            else:
                m_patch = (sp_patch >= 165) & (sn_patch >= 165) & ((sc_patch - sp_patch) <= -14) & ((sc_patch - sn_patch) <= -14)
            ys_p, xs_p = np.where(m_patch)
            if 3 <= len(xs_p) <= 650:
                nx = float(np.mean(xs_p)) + px0
                ny = float(np.mean(ys_p)) + py0
                nbw = float(np.ptp(xs_p) + 1)
                nbh = float(np.ptp(ys_p) + 1)
                dot_back = (b_first.x - nx) * vx0 + (b_first.y - ny) * vy0
                step_back = math.hypot(b_first.x - nx, b_first.y - ny)
                ts_prev = round(times_ms[f_prev], 2)
                new_span_ms = ext_tr[-1][1] - ts_prev
                first_size = _equiv_diameter(b_first.w, b_first.h)
                recovered_size = _equiv_diameter(nbw, nbh)
                size_plausible = (recovered_size <= first_size * 1.15 + 1
                                  if camera_angle == "behind_catcher" else recovered_size >= first_size * 0.70)
                if (
                    dot_back > 0
                    and step_back >= max(1.5, spd0 * 0.45)
                    and step_back <= max(42.0, spd0 * 2.2)
                    and math.hypot(nx - pred_px, ny - pred_py) <= search_r * 0.85
                    and size_plausible
                    and new_span_ms <= 900.0
                ):
                    ext_tr.insert(
                        0,
                        (
                            f_prev,
                            ts_prev,
                            TemporalBlob(nx, ny, nbw, nbh, float(len(xs_p)), float(np.mean(sc_patch[ys_p, xs_p])), b_first.polarity),
                        ),
                    )
                else:
                    break
            else:
                break

        # Probe +1 frame after last blob for tiny catcher-mitt impact (1-3px final arrival frame)
        if len(ext_tr) >= 6:
            f_last, ts_last, b_last = ext_tr[-1]
            f_prev, _, b_prev = ext_tr[-2]
            df_last = max(1, f_last - f_prev)
            step_x = (b_last.x - b_prev.x) / df_last
            step_y = (b_last.y - b_prev.y) / df_last
            f_next = f_last + 1
            if (f_next - stride) in grays and f_next in grays and (f_next + stride) in grays:
                pred_nx = b_last.x + step_x * 0.85
                pred_ny = b_last.y + step_y * 0.85
                px0 = max(0, int(round(pred_nx - 10)))
                px1 = min(proc_w, int(round(pred_nx + 11)))
                py0 = max(0, int(round(pred_ny - 10)))
                py1 = min(proc_h, int(round(pred_ny + 11)))
                if px1 > px0 + 2 and py1 > py0 + 2:
                    sc_patch = grays[f_next][py0:py1, px0:px1]
                    sp_patch = grays[f_next - stride][py0:py1, px0:px1]
                    sn_patch = grays[f_next + stride][py0:py1, px0:px1]
                    if b_last.polarity == 1:
                        m_patch = (sc_patch >= 100) & ((sc_patch - sp_patch) >= 14) & ((sc_patch - sn_patch) >= 14)
                    else:
                        m_patch = (sp_patch >= 165) & (sn_patch >= 165) & ((sc_patch - sp_patch) <= -14) & ((sc_patch - sn_patch) <= -14)
                    ys_p, xs_p = np.where(m_patch)
                    if 2 <= len(xs_p) <= 36:
                        nx = float(np.mean(xs_p)) + px0
                        ny = float(np.mean(ys_p)) + py0
                        nbw = float(np.ptp(xs_p) + 1)
                        nbh = float(np.ptp(ys_p) + 1)
                        dot_fwd = (nx - b_last.x) * step_x + (ny - b_last.y) * step_y
                        not_glove_recoil = _equiv_diameter(nbw, nbh) <= _equiv_diameter(b_last.w, b_last.h) * 1.8 + 2.0
                        if dot_fwd > 0 and not_glove_recoil and math.hypot(nx - pred_nx, ny - pred_ny) <= 7.0:
                            ext_tr.append((
                                f_next,
                                round(times_ms[f_next], 2),
                                TemporalBlob(nx, ny, nbw, nbh, float(len(xs_p)), float(np.mean(sc_patch[ys_p, xs_p])), b_last.polarity),
                            ))

        chosen_tracks.append(
            [
                TemporalDetection(
                    frame_idx=f_idx,
                    timestamp_ms=ts_ms,
                    x=b.x * inv_sx,
                    y=b.y * inv_sy,
                    width=max(4.0, b.w * inv_sx),
                    height=max(4.0, b.h * inv_sy),
                    confidence=0.82,
                )
                for f_idx, ts_ms, b in ext_tr
            ]
        )

    chosen_tracks.sort(key=lambda tr: tr[0].timestamp_ms)
    return chosen_tracks
