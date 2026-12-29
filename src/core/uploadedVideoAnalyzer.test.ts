import { describe, expect, it } from 'vitest';
import { fallbackFrameTimes, persistentBackgroundBins, pickPitchScanWindows } from './uploadedVideoAnalyzer';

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
});
