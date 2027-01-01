import type { BallDetection, TunnelBoxConfig } from '../types';
import { getBloodCore } from './bloodCoreBridge';

export function measureCheckpointFlight(
  samples: BallDetection[],
  checkpoints: TunnelBoxConfig,
  width: number,
  height: number,
  distance: number,
) {
  const blood = getBloodCore();
  if (blood && samples.length >= 2) {
    const n = samples.length;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    const ts = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = samples[i].x;
      ys[i] = samples[i].y;
      ts[i] = samples[i].timestampMs;
    }
    const r = checkpoints.releaseBox;
    const s = checkpoints.strikeZoneBox;
    return blood.measureCheckpointFlight(xs, ys, ts, [
      r.cx,
      r.cy,
      r.width,
      r.height,
      s.cx,
      s.cy,
      s.width,
      s.height,
      width,
      height,
      distance,
    ]);
  }
  if (!(width > 0 && height > 0 && Number.isFinite(distance) && distance > 0)) return null;
  const release = checkpoints.releaseBox;
  const arrival = checkpoints.strikeZoneBox;
  const dx = arrival.cx - release.cx;
  const dy = arrival.cy - release.cy;
  const lengthSquared = dx * dx + dy * dy;
  if (!(lengthSquared >= 0.0025)) return null;
  const inBox = (sample: BallDetection, box: typeof release) =>
    Math.abs(sample.x / width - box.cx) <= box.width / 2 &&
    Math.abs(sample.y / height - box.cy) <= box.height / 2;
  const progress = (sample: BallDetection) =>
    ((sample.x / width - release.cx) * dx + (sample.y / height - release.cy) * dy) /
    lengthSquared;
  const crossingTime = (index: number, target: number, box: typeof release) => {
    const before = samples[index - 1].timestampMs;
    const after = samples[index].timestampMs;
    const nearby = samples.slice(Math.max(0, index - 3), index + 3).filter((sample) =>
      sample.timestampMs >= before - 70 && sample.timestampMs <= after + 70 && inBox(sample, box));
    const crossings: number[] = [];
    for (const left of nearby) {
      const from = progress(left);
      if (!(from < target)) continue;
      for (const right of nearby) {
        const to = progress(right);
        const gap = right.timestampMs - left.timestampMs;
        if (!(to >= target && gap > 0 && gap <= 135)) continue;
        crossings.push(left.timestampMs + gap * (target - from) / (to - from));
      }
    }
    crossings.sort((a, b) => a - b);
    const middle = (crossings.length - 1) / 2;
    const estimate = crossings.length
      ? (crossings[Math.floor(middle)] + crossings[Math.ceil(middle)]) / 2
      : (before + after) / 2;
    return Math.max(before, Math.min(after, estimate));
  };
  let start: [number, number] | undefined;
  let releaseTimestampMs = 0;
  for (let index = 1; index < samples.length; index++) {
    const before = samples[index - 1];
    const after = samples[index];
    const gap = after.timestampMs - before.timestampMs;
    if (gap <= 0 || gap > 100) continue;
    const left = progress(before);
    const right = progress(after);
    const crosses = (position: number) => left < position && right >= position;
    if (crosses(0) && [before, after].every(sample => inBox(sample, release))) {
      start = [before.timestampMs, after.timestampMs];
      releaseTimestampMs = crossingTime(index, 0, release);
    }
    if (!start || !crosses(1) || ![before, after].every(sample => inBox(sample, arrival))) continue;
    const shortest = before.timestampMs - start[1];
    const longest = after.timestampMs - start[0];
    if (shortest < 120 || longest > 1600) continue;
    const arrivalTimestampMs = crossingTime(index, 1, arrival);
    return {
      averageKmh: distance * 3600 / (arrivalTimestampMs - releaseTimestampMs),
      minKmh: distance * 3600 / longest,
      maxKmh: distance * 3600 / shortest,
      releaseTimestampMs,
      arrivalTimestampMs,
    };
  }
  return null;
}
