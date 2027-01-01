import { describe, expect, it } from 'vitest';
import { extractFlyingBallTrackFromFrames, hasApproachingPerspective, MotionFrame } from './motionBallTracker';

function makeFrame(
  w: number,
  h: number,
  tsMs: number,
  bg = 70,
  draw?: (gray: Uint8Array) => void,
  exclusion?: MotionFrame['exclusion'],
): MotionFrame {
  const gray = new Uint8Array(w * h);
  gray.fill(bg);
  if (draw) draw(gray);
  return { timestampMs: tsMs, gray, exclusion };
}

function drawRect(gray: Uint8Array, w: number, h: number, cx: number, cy: number, bw: number, bh: number, val: number) {
  const x0 = Math.max(0, Math.round(cx - bw / 2));
  const x1 = Math.min(w - 1, Math.round(cx + bw / 2));
  const y0 = Math.max(0, Math.round(cy - bh / 2));
  const y1 = Math.min(h - 1, Math.round(cy + bh / 2));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      gray[y * w + x] = val;
    }
  }
}

describe('extractFlyingBallTrackFromFrames (Hybrid Temporal+Pose Ballistic Tracker)', () => {
  it('tracks a shrinking 3D perspective fastball while ignoring static UI icons & camera pans', () => {
    const pw = 300;
    const ph = 520;
    const frames: MotionFrame[] = [];
    // Simulate wba_shirakawa-like perspective flight: 12 frames (366ms..400ms) + 6 camera-pan frames at end
    const xs = [150, 172, 189, 202, 212, 220, 227, 233, 238, 242, 246, 249];
    const ys = [190, 198, 204, 209, 213, 216, 219, 222, 224, 226, 228, 230];
    const sz = [9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3];

    for (let i = 0; i < 24; i++) {
      const ts = i * 33.33;
      const isPan = i >= 18;
      frames.push(
        makeFrame(pw, ph, ts, isPan ? 70 + (i - 17) * 28 : 70, (g) => {
          // Static bright UI icons (like IG heart/comment/red dot) on EVERY frame
          drawRect(g, pw, ph, 275, 220, 12, 12, 245);
          drawRect(g, pw, ph, 275, 290, 12, 12, 245);
          if (i >= 3 && i < 3 + xs.length) {
            const k = i - 3;
            drawRect(g, pw, ph, xs[k], ys[k], sz[k], sz[k], 235);
          }
        }),
      );
    }

    const dets = extractFlyingBallTrackFromFrames(
      frames,
      pw,
      ph,
      590,
      1280,
      null,
      [{ releaseMs: 100, throwingHand: 'R', score: 25.0, wristX: 295, wristY: 465 }],
    );

    expect(dets.length).toBeGreaterThanOrEqual(10);
    expect(dets[0].timestampMs).toBeCloseTo(100, 0);
    expect(dets[dets.length - 1].x).toBeGreaterThan(dets[0].x);
    expect(dets[dets.length - 1].timestampMs - dets[0].timestampMs).toBeGreaterThanOrEqual(300);
  });

  it('keeps the primary result and exposes a competing arrival for live validation', () => {
    const width = 300;
    const height = 520;
    const xs = [150, 172, 189, 202, 212, 220, 227, 233, 238, 242, 246, 249];
    const ys = [190, 198, 204, 209, 213, 216, 219, 222, 224, 226, 228, 230];
    const sizes = [9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3];
    const frames = Array.from({ length: 20 }, (_, frame) =>
      makeFrame(width, height, frame * 33.33, 70, (gray) => {
        const at = frame - 3;
        if (at < 0 || at >= xs.length) return;
        drawRect(gray, width, height, xs[at], ys[at], sizes[at], sizes[at], 235);
        drawRect(gray, width, height, xs[at] - 45, ys[at] + 90, sizes[at], sizes[at], 225);
      }),
    );
    const primary = extractFlyingBallTrackFromFrames(frames, width, height, width, height);
    let competingArrivals: number[] = [];
    const shortlisted = extractFlyingBallTrackFromFrames(
      frames, width, height, width, height, undefined, undefined, 'behind_pitcher', undefined, 31.25,
      (tracks) => { competingArrivals = tracks.map((track) => track[track.length - 1].y); },
    );
    expect(shortlisted).toEqual(primary);
    expect(primary.length).toBeGreaterThanOrEqual(8);
    expect(competingArrivals.some((y) => Math.abs(y - primary[primary.length - 1].y) > 50)).toBe(true);
  });

  it('rejects steep upward windup hand-raise motions and pitcher pants blobs', () => {
    const pw = 300;
    const ph = 520;
    const frames: MotionFrame[] = [];
    for (let i = 0; i < 18; i++) {
      const ts = i * 33.33;
      frames.push(
        makeFrame(
          pw,
          ph,
          ts,
          65,
          (g) => {
            // Upward hand raise during windup (y decreases steeply)
            if (i >= 2 && i <= 14) {
              const k = i - 2;
              drawRect(g, pw, ph, 130 - k * 4, 240 - k * 10, 6, 6, 230);
            }
            // Moving white pants leg inside pitcher bodyBox
            if (i >= 2 && i <= 14) {
              const k = i - 2;
              drawRect(g, pw, ph, 90 + k * 5, 340, 7, 7, 235);
            }
          },
          {
            ts,
            bodyBox: { x0: 60 * 2, y0: 280 * 2, x1: 180 * 2, y1: 420 * 2 },
          },
        ),
      );
    }

    const dets = extractFlyingBallTrackFromFrames(frames, pw, ph, 600, 1040, null, null);
    expect(dets).toHaveLength(0);
  });

  it('retains steep screen-space rise when a ball recedes and shrinks', () => {
    const width = 300, height = 520;
    const frames = Array.from({ length: 21 }, (_, frame) => {
      const step = frame - 2;
      const hasBall = step >= 0 && step < 16;
      return makeFrame(width, height, frame * 33.37, 60, hasBall ? (gray) => {
        const size = Math.max(5, 13 - step * 0.55);
        drawRect(gray, width, height, 242 + step, 345 - 14 * step + 0.28 * step * step, size, size, 240);
      } : undefined);
    });
    const detections = extractFlyingBallTrackFromFrames(
      frames, width, height, width, height, null, null, 'behind_pitcher', undefined, 66.7,
    );
    expect(detections.length).toBeGreaterThanOrEqual(12);
    expect(detections.at(-1)!.y).toBeLessThan(detections[0].y - 100);
  });

  it('tracks a dead-center optical-axis rainbow parabola with apex gap and shrinking ball', () => {
    const pw = 540;
    const ph = 960;
    const frames: MotionFrame[] = [];
    // Simulate pitch-v1/v2 style indoor throw: rises to apex (y decreases), brief 2-frame gap, then falls into catcher mitt
    const trajectory: Array<{ f: number; x: number; y: number; sz: number }> = [
      { f: 4, x: 262, y: 446, sz: 10 },
      { f: 5, x: 256, y: 441, sz: 7 },
      { f: 6, x: 254, y: 438, sz: 4 },
      { f: 7, x: 251, y: 438, sz: 2 },
      // frames 8, 9 occluded behind net / apex
      { f: 10, x: 251, y: 441, sz: 2 },
      { f: 11, x: 250, y: 443, sz: 2 },
      { f: 12, x: 251, y: 445, sz: 2 },
      { f: 13, x: 250, y: 447, sz: 2 },
      { f: 14, x: 251, y: 449, sz: 2 },
      { f: 15, x: 251, y: 451, sz: 2 },
      { f: 16, x: 252, y: 453, sz: 2 },
      { f: 17, x: 254, y: 455, sz: 2 },
      { f: 18, x: 255, y: 457, sz: 2 },
      { f: 19, x: 255, y: 459, sz: 2 },
    ];
    const byFrame = new Map(trajectory.map((pt) => [pt.f, pt]));

    for (let f = 0; f < 24; f++) {
      const pt = byFrame.get(f);
      frames.push(
        makeFrame(
          pw,
          ph,
          f * 33.37,
          45,
          pt ? (g) => drawRect(g, pw, ph, pt.x, pt.y, pt.sz, pt.sz, 235) : undefined,
          {
            // Pitcher foreground body sits right below the optical axis; head halo extends upward
            ts: f * 33.37,
            bodyBox: { x0: 120, y0: 645, x1: 315, y1: 960 },
          },
        ),
      );
    }

    const dets = extractFlyingBallTrackFromFrames(
      frames,
      pw,
      ph,
      720,
      1280,
      null,
      [{ releaseMs: 4 * 33.37, score: 24.0, throwingHand: 'R', wristX: 350, wristY: 590 }],
    );

    expect(dets.length).toBeGreaterThanOrEqual(12);
    const flightMs = dets[dets.length - 1].timestampMs - dets[0].timestampMs;
    expect(flightMs).toBeGreaterThanOrEqual(450);
    expect(flightMs).toBeLessThanOrEqual(600);
  });

  it('tracks high-speed 60fps and 120fps trajectories using adaptive stride', () => {
    const pw = 360;
    const ph = 640;
    // 60fps（24 帧飞行约 383ms）
    const frames60: MotionFrame[] = Array.from({ length: 34 }, (_, i) => {
      const k = i - 4;
      const inFlight = k >= 0 && k < 24;
      return makeFrame(pw, ph, i * (1000 / 60), 65, inFlight ? (g) => {
        const sz = Math.max(3, 9 - k * 0.25);
        drawRect(g, pw, ph, 130 + k * 5.2, 220 + k * 2.1, sz, sz, 235);
      } : undefined);
    });
    const dets60 = extractFlyingBallTrackFromFrames(frames60, pw, ph, pw, ph);
    expect(dets60.length).toBeGreaterThanOrEqual(16);

    // 120fps（48 帧飞行约 392ms）
    const frames120: MotionFrame[] = Array.from({ length: 64 }, (_, i) => {
      const k = i - 6;
      const inFlight = k >= 0 && k < 48;
      return makeFrame(pw, ph, i * (1000 / 120), 65, inFlight ? (g) => {
        const sz = Math.max(3, 9 - k * 0.12);
        drawRect(g, pw, ph, 130 + k * 2.6, 220 + k * 1.05, sz, sz, 235);
      } : undefined);
    });
    const dets120 = extractFlyingBallTrackFromFrames(frames120, pw, ph, pw, ph);
    expect(dets120.length).toBeGreaterThanOrEqual(30);
  });

  it('tracks elongated motion-blurred streaks (aspect 4.5-5.0) and recovers low-contrast middle frames', () => {
    const pw = 400;
    const ph = 700;
    const frames: MotionFrame[] = Array.from({ length: 22 }, (_, i) => {
      const k = i - 3;
      const inFlight = k >= 0 && k < 14;
      return makeFrame(pw, ph, i * 33.33, 70, inFlight ? (g) => {
        const cx = 140 + k * 12;
        const cy = 240 + k * 5;
        // 中间帧 (k=4, k=8) 为低对比度模糊拖影 (c=82 -> d1=d2=12 < 14) 且拉长 aspect≈4.67 (14x3)
        const isLowContrastBlur = k === 4 || k === 8;
        const val = isLowContrastBlur ? 82 : 225;
        const bw = k < 6 ? 14 : Math.max(4, 10 - (k - 6));
        const bh = k < 6 ? 3 : Math.max(4, 10 - (k - 6));
        drawRect(g, pw, ph, cx, cy, bw, bh, val);
      } : undefined);
    });

    const dets = extractFlyingBallTrackFromFrames(frames, pw, ph, pw, ph);
    expect(dets.length).toBeGreaterThanOrEqual(11);
    // 验证低对比度中间帧 (ts=7*33.33≈233.3, 11*33.33≈366.6) 被成功补采接通
    const hasMid1 = dets.some((d) => Math.abs(d.timestampMs - 7 * 33.33) < 5);
    const hasMid2 = dets.some((d) => Math.abs(d.timestampMs - 11 * 33.33) < 5);
    expect(hasMid1).toBe(true);
    expect(hasMid2).toBe(true);
  });

  it('merges collinear fragmented streak pieces and falls back to wider stride when long streaks self-cancel', () => {
    const pw = 420;
    const ph = 700;
    // 长拖影（宽 24px，每帧步进 14px）：在主步长 1 帧 (31.25ms) 时首尾重叠自消仅剩极窄边缘或空洞；
    // 在中间帧同时模拟拖影断裂成两块间距 5px 的碎片，验证同帧合并与多尺度 60ms 步长回退
    const frames: MotionFrame[] = Array.from({ length: 24 }, (_, i) => {
      const k = i - 4;
      const inFlight = k >= 0 && k < 14;
      return makeFrame(pw, ph, i * 33.33, 68, inFlight ? (g) => {
        const cx = 120 + k * 14;
        const cy = 260 + k * 5;
        if (k === 6) {
          // 断裂为两小段（水平间距 <= 6px，垂直偏差 0px）
          drawRect(g, pw, ph, cx - 7, cy, 7, 4, 225);
          drawRect(g, pw, ph, cx + 5, cy, 7, 4, 225);
        } else {
          const bw = k < 7 ? 24 : 7;
          const bh = k < 7 ? 4 : 5;
          drawRect(g, pw, ph, cx, cy, bw, bh, 225);
        }
      } : undefined);
    });

    const dets = extractFlyingBallTrackFromFrames(frames, pw, ph, pw, ph);
    expect(dets.length).toBeGreaterThanOrEqual(10);
  });

  it('recovers high-contrast ball under mild handheld/close-up motion (~20% frame change) via relaxed fallback', () => {
    const pw = 400;
    const ph = 700;
    const frames: MotionFrame[] = Array.from({ length: 22 }, (_, i) => {
      const k = i - 3;
      const inFlight = k >= 0 && k < 14;
      return makeFrame(pw, ph, i * 33.33, 60, (g) => {
        // 模拟近景投手下半身大幅挥动（占底部 20% 画面，触发严格模式 >14% 拒绝，但应由轻度微晃兜底救回）
        const sway = (i % 2 === 0 ? 1 : -1) * 24;
        for (let y = Math.floor(ph * 0.78); y < ph; y++) {
          const row = y * pw;
          for (let x = 0; x < pw; x++) {
            g[row + x] = Math.max(0, Math.min(255, 90 + sway));
          }
        }
        if (inFlight) {
          const cx = 140 + k * 11;
          const cy = 220 + k * 5;
          const sz = Math.max(4, Math.round(10 - k * 0.45));
          drawRect(g, pw, ph, cx, cy, sz, sz, 235);
        }
      });
    });

    const dets = extractFlyingBallTrackFromFrames(frames, pw, ph, pw, ph);
    expect(dets.length).toBeGreaterThanOrEqual(10);
  });
});

it('requires sustained perspective change for a ball coming toward the catcher', () => {
  const drift = Array.from({ length: 24 }, (_, index) => ({
    x: 400 + 5 * index, y: 200 + 0.7 * index, timestampMs: index * 33.37,
    size: index < 3 ? 4 : index === 23 ? 18 : 8,
  }));
  expect(hasApproachingPerspective(drift)).toBe(false);
  const flight = drift.map((point, index) => ({
    ...point, x: 400 + index * 2 + 0.13 * index ** 2,
    y: 200 + 0.16 * index ** 2, size: 4 + index * 0.25,
  }));
  expect(hasApproachingPerspective(flight)).toBe(true);
});
