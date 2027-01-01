import fs from 'node:fs';
import path from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import {
  BLOOD_CORE_MAGIC,
  getBloodCore,
  initBloodCoreFromBytes,
  resetBloodCoreForTesting,
} from './bloodCoreBridge';
import { equivalentBallDiameter, isFlightCorridorBall, spatialCellBin } from './ballFilter';
import { measureCheckpointFlight } from './checkpointFlight';
import { LiveFpsMonitor } from './liveFpsMonitor';
import { LiveRecordingController, validateYoloFastPathWithoutPose } from './liveRecordingController';
import { extractFlyingBallTrackFromFrames, hasApproachingPerspective, MotionFrame } from './motionBallTracker';
import { SpeedEstimator } from './speedEstimator';
import { measureVideoFlight } from './videoFlightTime';

const WASM_PATH = path.resolve(process.cwd(), 'public/wasm/pitch_core.wasm');

describe('Blood pitch-core Wasm parity & integration', () => {
  beforeAll(() => {
    const bytes = fs.readFileSync(WASM_PATH);
    const mod = new WebAssembly.Module(bytes);
    expect(WebAssembly.Module.imports(mod).length).toBe(0);
    initBloodCoreFromBytes(bytes);
    expect(getBloodCore()).not.toBeNull();
  });

  afterAll(() => {
    resetBloodCoreForTesting();
  });

  it('activates freestanding Blood Wasm with expected magic and ballFilter parity', () => {
    expect(BLOOD_CORE_MAGIC).toBe(0x5043_0001);
    expect(equivalentBallDiameter(16, 4)).toBe(8);
    expect(spatialCellBin({ x: 500, y: 250 }, 14)).toBe((35 << 16) | 17);
    expect(isFlightCorridorBall({ x: 320, y: 360, width: 32, height: 8 }, 1280, 720, false)).toBe(true);
    expect(isFlightCorridorBall({ x: 640, y: 360, width: 180, height: 43 }, 1280, 720, false)).toBe(false);
  });

  it('runs flight physics (videoFlight, checkpointFlight, SpeedEstimator) via Blood Wasm', () => {
    const vf = measureVideoFlight(1.0, 1.5, 18.44, 1.0);
    expect(vf).not.toBeNull();
    expect(vf!.averageKmh).toBeCloseTo(132.768, 2);

    const cp = measureCheckpointFlight(
      [
        { x: 480, y: 240, width: 8, height: 8, confidence: 0.9, timestampMs: 1000 },
        { x: 480, y: 270, width: 8, height: 8, confidence: 0.9, timestampMs: 1030 },
        { x: 485, y: 350, width: 7, height: 7, confidence: 0.9, timestampMs: 1130 },
        { x: 490, y: 460, width: 6, height: 6, confidence: 0.9, timestampMs: 1230 },
        { x: 500, y: 570, width: 5, height: 5, confidence: 0.9, timestampMs: 1470 },
        { x: 500, y: 595, width: 5, height: 5, confidence: 0.9, timestampMs: 1500 },
      ],
      {
        releaseBox: { cx: 0.48, cy: 0.26, width: 0.28, height: 0.34 },
        strikeZoneBox: { cx: 0.5, cy: 0.58, width: 0.13, height: 0.21 },
      },
      1000,
      1000,
      18.44,
    );
    expect(cp).not.toBeNull();
    expect(cp!.averageKmh).toBeGreaterThan(130);
    expect(cp!.averageKmh).toBeLessThan(160);

    const estimator = new SpeedEstimator({
      distanceMeters: 18.44,
      referenceHeightMeters: 2.0,
      imagePoints: [
        { x: 0, y: 0 },
        { x: 1000, y: 0 },
        { x: 1000, y: 200 },
        { x: 0, y: 200 },
      ],
    });
    const g = 9.81;
    let res = null;
    for (let i = 0; i < 6; i++) {
      const t = i * 0.05;
      const worldX = 40 * t; // 144 km/h
      const worldY = 1.8 - 0.5 * g * t * t;
      const px = estimator.getHomography().worldToPixel({ x: worldX, y: worldY });
      res = estimator.pushDetection({
        x: px.x,
        y: px.y,
        width: 8,
        height: 8,
        confidence: 0.9,
        timestampMs: i * 50,
      });
    }
    expect(res).not.toBeNull();
    expect(res!.speedKmh).toBeCloseTo(144.0, 0);
  });

  it('runs LiveFpsMonitor & LiveRecordingController validation through Blood Wasm', () => {
    const fps = new LiveFpsMonitor(60);
    for (let i = 0; i < 15; i++) fps.recordFrame(i * (1000 / 60));
    expect(fps.getTelemetry()).toEqual({ targetFps: 60, measuredFps: 60, isBelowTarget: false });

    const jitter = validateYoloFastPathWithoutPose(
      [
        { x: 200, y: 200 },
        { x: 170, y: 180 },
        { x: 220, y: 215 },
        { x: 190, y: 195 },
        { x: 245, y: 230 },
      ],
      1280,
      720,
      false,
    );
    expect(jitter).toEqual({ valid: false, reason: 'non_forward_motion' });

    const ctrl = new LiveRecordingController();
    const first = ctrl.tryAcquirePublish({
      catchMs: 2400,
      releaseMs: 1950,
      source: 'yolo',
      poseAvailable: true,
      track: Array.from({ length: 6 }, (_, i) => ({ x: 200 + i * 20, y: 200 + i * 10, timestampMs: 1950 + i * 33 })),
      videoWidth: 1280,
      videoHeight: 720,
    });
    expect(first.allowed).toBe(true);
    const dup = ctrl.tryAcquirePublish({
      catchMs: 2650,
      releaseMs: 1980,
      source: 'motion',
      poseAvailable: true,
      track: Array.from({ length: 6 }, (_, i) => ({ x: 200 + i * 20, y: 200 + i * 10, timestampMs: 1980 + i * 33 })),
      videoWidth: 1280,
      videoHeight: 720,
    });
    expect(dup.reason).toBe('duplicate_window');
  });

  it('extracts 3D perspective fastball track identically between TS fallback and Blood Wasm', () => {
    const w = 300;
    const h = 520;
    const xs = [150, 172, 189, 202, 212, 220, 227, 233, 238, 242, 246, 249];
    const ys = [190, 198, 204, 209, 213, 216, 219, 222, 224, 226, 228, 230];
    const sz = [9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3];
    const frames: MotionFrame[] = [];
    for (let i = 0; i < 24; i++) {
      const isPan = i >= 18;
      const gray = new Uint8Array(w * h).fill(isPan ? 70 + (i - 17) * 28 : 70);
      if (i >= 3 && i < 3 + xs.length) {
        const k = i - 3;
        const cx = xs[k];
        const cy = ys[k];
        const half = Math.floor(sz[k] / 2);
        for (let y = cy - half; y <= cy + half; y++) {
          for (let x = cx - half; x <= cx + half; x++) {
            gray[y * w + x] = 235;
          }
        }
      }
      frames.push({ timestampMs: i * 33.33, gray });
    }

    const trackBlood = extractFlyingBallTrackFromFrames(frames, w, h, 590, 1024);
    expect(trackBlood.length).toBeGreaterThanOrEqual(8);

    // 临时切换回纯 TS 对比逐帧结果一致性
    const savedBytes = fs.readFileSync(WASM_PATH);
    resetBloodCoreForTesting();
    const trackTs = extractFlyingBallTrackFromFrames(frames, w, h, 590, 1024);
    initBloodCoreFromBytes(savedBytes);

    expect(trackBlood.length).toBe(trackTs.length);
    for (let i = 0; i < trackBlood.length; i++) {
      expect(trackBlood[i].x).toBeCloseTo(trackTs[i].x, 4);
      expect(trackBlood[i].y).toBeCloseTo(trackTs[i].y, 4);
      expect(trackBlood[i].timestampMs).toBeCloseTo(trackTs[i].timestampMs, 4);
    }

    expect(
      hasApproachingPerspective([
        { x: 100, y: 200, timestampMs: 0, size: 4.0 },
        { x: 102, y: 202, timestampMs: 33, size: 4.2 },
        { x: 105, y: 205, timestampMs: 66, size: 4.6 },
        { x: 109, y: 210, timestampMs: 99, size: 5.1 },
        { x: 116, y: 218, timestampMs: 132, size: 7.2 },
        { x: 126, y: 230, timestampMs: 165, size: 8.4 },
      ]),
    ).toBe(true);

    const blood = getBloodCore()!;
    const a = new Uint8Array(64 * 64).fill(50);
    const b = new Uint8Array(64 * 64).fill(50);
    const panned = new Uint8Array(64 * 64).fill(120);
    expect(blood.isBorderSteady(a, b, 64, 64, 0.1)).toBe(true);
    expect(blood.isBorderSteady(a, panned, 64, 64, 0.1)).toBe(false);
  });
});
