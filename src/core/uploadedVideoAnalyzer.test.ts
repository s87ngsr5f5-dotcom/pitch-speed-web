import { describe, expect, it } from 'vitest';
import {
  SteadyActivityProfiler,
  computeTemporalHalfFramePadMs,
  detectFpsFromMediaTimes,
  fallbackFrameTimes,
  persistentBackgroundBins,
  pickPitchScanWindows,
  probeFpsWithSampler,
} from './uploadedVideoAnalyzer';

describe('pickPitchScanWindows', () => {
  it('locks onto steady pitching motion burst in a 9.8s video while ignoring idle start and tripod pan end', () => {
    const samples = [];
    for (let t = 0; t <= 9.8; t += 0.1) {
      // Idle 0..4.0s, leg-lift/stride burst 4.1..5.3s (peaks at ~4.7s), ball flight 5.54..5.95s, tripod pan 8.2..9.8s (0 energy)
      const energy = t >= 4.1 && t <= 5.3 ? 0.055 : t > 5.3 && t <= 6.2 ? 0.025 : 0.0005;
      samples.push({ timeSec: Number(t.toFixed(2)), energy });
    }
    const wins = pickPitchScanWindows(9.8, samples, []);
    expect(wins.length).toBeGreaterThanOrEqual(1);
    expect(wins[0].startSec).toBeLessThanOrEqual(4.5);
    expect(wins[0].endSec).toBeGreaterThanOrEqual(6.2);
    expect(wins[0].endSec).toBeLessThan(8.2);
  });

  it('centers YOLO scan window around live 1.0x YOLO seed hit on short clip', () => {
    const wins = pickPitchScanWindows(3.2, [], [2.42]);
    expect(wins.length).toBeGreaterThanOrEqual(1);
    expect(wins[0].preferYolo).toBe(true);
    expect(wins[0].startSec).toBeLessThan(2.0);
    expect(wins[0].endSec).toBeGreaterThan(2.9);
  });
});

describe('persistentBackgroundBins', () => {
  const frames = (point: (i: number) => [number, number], count = 22) =>
    Array.from({ length: count }, (_, i) => {
      const [x, width] = point(i);
      return [{ x, y: 150, width, height: width, confidence: 0.6, timestampMs: i * 33.33 }];
    });

  it('removes a stable light with pixel jitter but keeps a shrinking ball in the same cell', () => {
    expect(persistentBackgroundBins(frames((i) => [145 + i % 2, 7])).size).toBe(1);
    expect(persistentBackgroundBins(frames((i) => [145 + i % 2, 11 - i * 0.3])).size).toBe(0);
  });

  it('keeps short bursts even when the apparent ball moves almost straight down the optical axis', () => {
    expect(persistentBackgroundBins(frames((i) => [145 + i % 2, 6], 12)).size).toBe(0);
  });

  it('recognizes the same fixed object in separated groups of frames', () => {
    const earlier = frames((i) => [145 + i % 2, 7], 3);
    const later = frames((i) => [145 + i % 2, 7], 3)
      .map(([point]) => [{ ...point, timestampMs: point.timestampMs + 1200 }]);
    expect(persistentBackgroundBins(later).size).toBe(0);
    expect(persistentBackgroundBins([...earlier, ...later]).size).toBe(1);
  });
});

describe('fallbackFrameTimes', () => {
  it('preserves a skipped observation inside a flight', () => {
    const times = Array.from({ length: 16 }, (_, i) => Math.round(i * 1000 / 30));
    times.splice(7, 1);
    expect(fallbackFrameTimes(times)).toEqual(times);
  });
  it('retains ordinary 36 Hz seek jitter correction', () => {
    expect(fallbackFrameTimes([0, 28, 56, 83, 111, 167])[4]).toBe(133.47);
  });

  it('normalizes 60fps and 120fps seek jitter periods', () => {
    const times60 = Array.from({ length: 10 }, (_, i) => Number((i * 16.683 + (i % 2 ? 0.5 : -0.4)).toFixed(2)));
    expect(fallbackFrameTimes(times60)[4]).toBeCloseTo(4 * 16.683 + times60[0], 1);

    const times120 = Array.from({ length: 10 }, (_, i) => Number((i * 8.342 + (i % 2 ? 0.3 : -0.2)).toFixed(2)));
    expect(fallbackFrameTimes(times120)[4]).toBeCloseTo(4 * 8.342 + times120[0], 1);
  });
});

describe('FPS probing & dynamic temporal half-frame padding', () => {
  it('detects 30fps, 60fps, and 120fps from presentation mediaTime sequences', () => {
    expect(detectFpsFromMediaTimes([0, 0.033, 0.066])).toBeNull();
    expect(detectFpsFromMediaTimes(Array.from({ length: 8 }, (_, i) => i / 30))).toBe(30);
    expect(detectFpsFromMediaTimes(Array.from({ length: 8 }, (_, i) => i / 60))).toBe(60);
    expect(detectFpsFromMediaTimes(Array.from({ length: 8 }, (_, i) => i / 120))).toBe(120);

    const profiler = new SteadyActivityProfiler();
    for (let i = 0; i < 10; i++) profiler.recordMediaTime(i / 60);
    expect(profiler.getObservedFps()).toBe(60);
  });

  it('computes dynamic temporal half-frame pad for 30fps, 60fps, and 120fps tracks', () => {
    const mkTrack = (dtMs: number) =>
      Array.from({ length: 10 }, (_, i) => ({ timestampMs: i * dtMs }));
    expect(computeTemporalHalfFramePadMs(mkTrack(33.33))).toBeCloseTo(16.67, 1);
    expect(computeTemporalHalfFramePadMs(mkTrack(16.67))).toBeCloseTo(8.34, 1);
    expect(computeTemporalHalfFramePadMs(mkTrack(8.33))).toBeCloseTo(4.17, 1);
  });

  it('accurately probes 30fps, 50fps, 60fps, and 120fps via two-stage micro-step sampler', async () => {
    const makeDiscreteVideoSampler = (fps: number) => {
      let calls = 0;
      const sampler = async (timeSec: number) => {
        calls++;
        return Math.floor((timeSec + 1e-9) * fps) / fps;
      };
      return { sampler, getCalls: () => calls };
    };

    const s30 = makeDiscreteVideoSampler(30);
    expect(await probeFpsWithSampler(0.5, 4.0, s30.sampler)).toBe(30);
    // 30fps 在第一阶段 8 步即可提前终止，不浪费二阶段 seek
    expect(s30.getCalls()).toBe(8);

    const s50 = makeDiscreteVideoSampler(50);
    expect(await probeFpsWithSampler(0.5, 4.0, s50.sampler)).toBe(50);

    const s60 = makeDiscreteVideoSampler(60);
    expect(await probeFpsWithSampler(0.5, 4.0, s60.sampler)).toBe(60);

    const s120 = makeDiscreteVideoSampler(120);
    expect(await probeFpsWithSampler(0.5, 4.0, s120.sampler)).toBe(120);
  });

  it('locates pitching burst beyond 20s in a 28s clip while ignoring post-pitch camera pan', () => {
    const samples = [];
    for (let t = 0; t <= 28.0; t += 0.2) {
      // 0..21s 准备闲置，22..24s 真实投球，25..28s 结尾移镜（energy=0）
      const energy = t >= 22.0 && t <= 23.6 ? 0.06 : 0.0002;
      samples.push({ timeSec: Number(t.toFixed(2)), energy });
    }
    const wins = pickPitchScanWindows(28.0, samples, []);
    expect(wins.length).toBeGreaterThanOrEqual(1);
    expect(wins[0].startSec).toBeGreaterThanOrEqual(20.5);
    expect(wins[0].endSec).toBeGreaterThanOrEqual(24.0);
    expect(wins[0].endSec).toBeLessThanOrEqual(26.5);
  });
});
