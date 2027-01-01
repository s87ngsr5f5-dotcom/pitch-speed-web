import { computeRealPitchFromDetections } from '../data/smartScoutDefaultSessions';
import { describe, expect, it } from 'vitest';
import { hasEndpointGap, bracketGloveContact, clipAtGloveEntry, DEFAULT_TUNNEL_CONFIGS, estimateAutomaticPitchFlight, estimatePitchFlight } from './smartScoutEngine';

const cameraAngle = 'behind_pitcher' as const;
const { releaseBox, strikeZoneBox } = DEFAULT_TUNNEL_CONFIGS[cameraAngle];
const videoWidth = 1000;
const videoHeight = 600;
const checkpoints = { releaseBox, strikeZoneBox };
const detections = Array.from({ length: 11 }, (_, index) => {
  const progress = index / 10;
  return {
    x: videoWidth * (releaseBox.cx + (strikeZoneBox.cx - releaseBox.cx) * progress),
    y: videoHeight * (releaseBox.cy + (strikeZoneBox.cy - releaseBox.cy) * progress),
    width: 6,
    height: 6,
    confidence: 0.8,
    timestampMs: 3100 + index * 40,
  };
});

it('brackets contact across a missed frame when the glove returns a larger blob', () => {
  const track = detections.map((point, i) => ({
    ...point, x: i, width: 4, height: 4, timestampMs: i * 33,
  }));
  track[9] = { ...track[9], width: 7, timestampMs: 325 };
  track[10] = { ...track[10], width: 11, height: 10, timestampMs: 365 };
  const result = bracketGloveContact(track, 365, (point) => point.x >= 8);
  expect(result).toHaveLength(9);
  expect(result?.at(-1)).toMatchObject({ x: 8, width: 4, timestampMs: 294.5 });
  expect(bracketGloveContact(track, 365, () => false)).toBeUndefined();
  expect(track[8].timestampMs).toBe(264);
});

it('bounds an occluded glove entry by the next captured frame rather than a late glove sample', () => {
  const track = detections.slice(0, 10).map((point, index) => ({
    ...point, x: index, timestampMs: index * 32,
  }));
  track[9] = { ...track[9], timestampMs: 366 };
  const clipped = clipAtGloveEntry(track, 366, [224, 256, 291, 323, 366], (point) => point.x >= 8);
  expect(clipped?.at(-1)).toMatchObject({ x: 8, timestampMs: 273.5 });
  expect(clipAtGloveEntry(track, 366, [224, 256, 366], (point) => point.x >= 8)?.at(-1)?.timestampMs).toBe(256);
});

it('stops a smooth flight before a same-size blob moves with the glove', () => {
  const track = detections.map((point, index) => ({
    ...point, x: 300 + index * 3.2, y: index < 9 ? 420 + index * 1.9 : 434.7,
    width: 4, height: 4, timestampMs: index * 33,
  }));
  const nearWrist = (point: (typeof track)[number], radius: number) =>
    point.x >= track[8].x && radius >= 0.55;
  const times = track.map((point) => point.timestampMs);
  expect(clipAtGloveEntry(track, 330, times, nearWrist)).toEqual(track.slice(0, 9));
  expect(clipAtGloveEntry(track, 330, times, () => false)).toBeUndefined();
  const straight = track.map((point, index) => ({ ...point, y: 420 + index * 1.9 }));
  expect(clipAtGloveEntry(straight, 330, times, nearWrist)).toBeUndefined();
});

it('keeps contact consistent when the first glove observation is missing', () => {
  const incoming = detections.slice(0, 9).map((point, index) => ({
    ...point, x: 300 + index * 3, y: 420 + index * 2,
    width: 4, height: 4, timestampMs: index * 33,
  }));
  const atGlove = { ...incoming[8], x: 328, y: 438, timestampMs: 330 };
  const times = [...incoming.map((point) => point.timestampMs), 297, 330];
  const nearWrist = (point: typeof atGlove, radius: number) => point.x >= 328 && radius >= 0.75;
  expect(clipAtGloveEntry([...incoming, atGlove], 330, times, nearWrist)).toEqual(incoming);
  expect(clipAtGloveEntry([...incoming, { ...atGlove, x: 330, y: 440 }], 330, times, nearWrist)).toBeUndefined();
});

function estimate(samples = detections) {
  return estimatePitchFlight({
    cameraAngle,
    videoWidth,
    videoHeight,
    distanceMeters: 18.44,
    detections: samples,
    checkpoints,
  });
}

describe('video pitch speed estimate', () => {
  it('uses presentation time between both checkpoints', () => {
    expect(estimate()).toMatchObject({ flightTimeMs: 400, speedKmh: 157.3, detectionCount: 11 });
  });

  it('rejects tracks missing an endpoint and balls that do not travel down the tunnel', () => {
    expect(estimate(detections.slice(4))).toBeNull();
    expect(estimate(detections.slice(0, 7))).toBeNull();
    expect(estimate(detections.map((d) => ({ ...d, y: detections[0].y })))).toBeNull();
  });

  it('does not start the clock while the ball is held in the release box', () => {
    const heldBeforeRelease = { ...detections[0], timestampMs: 3060 };
    expect(estimate([heldBeforeRelease, ...detections])).toMatchObject({ flightTimeMs: 400 });
  });

  it('does not connect detections across a gap or cap an impossible speed', () => {
    expect(estimate(detections.filter((_, index) => index < 3 || index > 6))).toBeNull();
    expect(estimate(detections.map((d) => ({ ...d, timestampMs: d.timestampMs / 3 })))).toBeNull();
  });
});

describe('automatic endpoints', () => {
  const flight = detections.map((sample) => ({ ...sample, x: sample.x - 180, y: sample.y + 60 }));
  const held = { ...flight[0], timestampMs: flight[0].timestampMs - 40 };
  const last = flight[flight.length - 1];
  const stopped = [40, 80].map((dt) => ({ ...last, timestampMs: last.timestampMs + dt }));
  const auto = (samples: typeof flight) => estimateAutomaticPitchFlight({
    detections: samples, videoWidth, videoHeight, cameraAngle, distanceMeters: 18.44,
  });

  it('estimates an off-center pitch from visible movement transitions', () => {
    expect(auto([held, ...flight, ...stopped])).toMatchObject({ flightTimeMs: 400, speedKmh: 157.3 });
  });

  it('does not finalize from apparent stopping frames while capture is still open', () => {
    expect(estimateAutomaticPitchFlight({
      detections: [held, ...flight, ...stopped],
      videoWidth, videoHeight, cameraAngle, distanceMeters: 18.44, isFinalized: false,
    })).toBeNull();
  });

  it('does not treat a ball disappearing or a late first detection as catch or release', () => {
    expect(auto([held, ...flight])).toBeNull();
    expect(auto([...flight, ...stopped])).toBeNull();
  });

  it('waits for finalization before using a shrinking track without a visible stop', () => {
    const shrinkingTrack = flight.map((sample, index) => ({
      ...sample, width: 11 - index * 0.65, height: 11 - index * 0.65,
    }));
    const input = { detections: shrinkingTrack, videoWidth, videoHeight, cameraAngle, distanceMeters: 18.44 };
    expect(estimateAutomaticPitchFlight({ ...input, isFinalized: false })).toBeNull();
    expect(estimateAutomaticPitchFlight({ ...input, isFinalized: true })).toMatchObject({ flightTimeMs: 400 });
  });

  it('keeps observed endpoint times when temporal tracking skips an interior frame', () => {
    const samples = flight.map((sample, index) => ({
      ...sample, timestampMs: sample.timestampMs + (index === 0 ? 0 : 40), width: 11 - index * 0.65, height: 11 - index * 0.65,
    })).filter((_, index) => index !== 1);
    const input = { detections: samples, videoWidth, videoHeight, cameraAngle, distanceMeters: 18.44 };
    expect(estimateAutomaticPitchFlight(input)).toMatchObject({ flightTimeMs: 406.6 });
    expect(estimateAutomaticPitchFlight({ ...input, adjustForSparseDetections: false }))
      .toMatchObject({ flightTimeMs: 440 });
  });

  it('uses equivalent diameter for blurred launches and scales sparse padding at 60fps', () => {
    // 起手运动模糊拉长 14x5（等效直径 sqrt(70)≈8.37）到远端 4x4（等效直径 4），sizeRatio ≈ 2.09 >= 1.30
    // 若仅用 min(w, h) 则 5/4 = 1.25 < 1.30 会被误杀；等效直径可准确识别透视缩小
    const blurredShrinking = Array.from({ length: 13 }, (_, i) => {
      const t = i / 12;
      const w = i < 3 ? 14 - i * 2 : Math.max(4, 9 - i * 0.45);
      const h = i < 3 ? 5 : Math.max(4, 9 - i * 0.45);
      return {
        x: 320 + 180 * t,
        y: 160 + 180 * t,
        width: w,
        height: h,
        confidence: 0.85,
        timestampMs: 1000 + i * 33.33,
      };
    });
    expect(estimateAutomaticPitchFlight({
      detections: blurredShrinking,
      videoWidth,
      videoHeight,
      cameraAngle,
      distanceMeters: 18.44,
      isFinalized: true,
    })).not.toBeNull();

    // 60fps 高速流（medianDt ≈ 16.67ms <= 22ms）首帧缺失 1 帧（间隔 33.34ms > 16.67 * 1.65）时按 16.67ms 补偿，而非 33.37ms
    const track60 = Array.from({ length: 25 }, (_, i) => {
      const t = i / 24;
      const sz = 11 - t * 4.5;
      return {
        x: 320 + 180 * t,
        y: 160 + 180 * t,
        width: sz,
        height: sz,
        confidence: 0.85,
        timestampMs: i * 16.67,
      };
    }).filter((_, i) => i !== 1);
    const res60 = estimateAutomaticPitchFlight({
      detections: track60,
      videoWidth,
      videoHeight,
      cameraAngle,
      distanceMeters: 18.44,
      isFinalized: true,
    });
    expect(res60).not.toBeNull();
    // 原 span = 24 * 16.67 = 400.08ms，扣除 1 帧 60fps 补偿 16.67ms ≈ 383.4ms（不会误扣 33.37ms）
    expect(res60!.flightTimeMs).toBeGreaterThan(380);
    expect(res60!.flightTimeMs).toBeLessThan(390);
  });

  it('compares projected speeds at contact using the two actual frame intervals', () => {
    const samples = flight.map((sample, index) => {
      const elapsed = index === flight.length - 1 ? 420 : index * (400 / 9);
      return { ...sample, x: 220 + elapsed * 0.32, y: 200 + elapsed * 0.32,
        timestampMs: elapsed, width: 14 - index * 0.72, height: 14 - index * 0.72 };
    });
    expect(auto(samples)).toMatchObject({ flightTimeMs: 420 });

    const lastSample = samples[samples.length - 1];
    const slowed = { ...lastSample, x: lastSample.x - 3.2, y: lastSample.y - 3.2 };
    const slowedTrack = [...samples.slice(0, -1), slowed];
    const result = auto(slowedTrack);
    expect(result?.flightTimeMs).toBe(413.5);
    expect(result?.flightStartMs).toBe(0);
    expect(result?.flightEndMs).toBeCloseTo(413.5, 5);
    const pitch = computeRealPitchFromDetections({
      detections: slowedTrack, videoWidth, videoHeight, cameraAngle,
      distanceMeters: 18.44, discipline: 'pitching',
    });
    expect(pitch?.measurement?.catchTimestampMs).toBe(420);
    expect(pitch?.measurement?.flightEndMs).toBeCloseTo(413.5, 5);
  });

  it('rejects a near-static track that gets its flight span from a jump at the end', () => {
    const falseTrack = flight.map((sample, index) => ({
      ...sample,
      x: 320 + index + (index === flight.length - 1 ? 38 : 0),
      y: 380,
      width: index === flight.length - 1 ? 13 : 8,
      height: index === flight.length - 1 ? 13 : 8,
    }));
    expect(auto(falseTrack)).toBeNull();
  });

  it('requires an approaching ball for the catcher-side view', () => {
    const run = (growth: number) => estimateAutomaticPitchFlight({
      detections: flight.map((sample, index) => ({
        ...sample, width: 9 + growth * index, height: 9 + growth * index,
      })),
      videoWidth, videoHeight, cameraAngle: 'behind_catcher', distanceMeters: 18.44, isFinalized: true,
    });
    expect(run(-0.4)).toBeNull();
    expect(run(0.5)).toMatchObject({ flightTimeMs: 400 });
  });

  it('does not bridge missing frames or accept a ball stopping at the image edge', () => {
    expect(auto([held, ...flight.filter((_, i) => i < 3 || i > 6), ...stopped])).toBeNull();
    expect(auto([held, ...flight, ...stopped].map((sample, i, all) => ({
      ...sample, x: 300 + Math.min(Math.max(i - 1, 0), all.length - 4) * 69,
    })))).toBeNull();
  });
});

it('reports a slow high arc as a lob without a spin estimate', () => {
  const samples = Array.from({ length: 19 }, (_, i) => {
    const t = i / 18;
    const size = 16 - 9 * t;
    return { x: 220 + 450 * t, y: 400 - 400 * t * (1 - t),
      timestampMs: i * 45, width: size, height: size, confidence: 0.9 };
  });
  const pitch = computeRealPitchFromDetections({
    detections: samples, cameraAngle, videoWidth, videoHeight,
    discipline: 'pitching', distanceMeters: 18.44, isFinalized: true,
  });
  expect(pitch?.pitchType).toBe('高拋球');
  expect(pitch?.totalSpinRpm).toBeUndefined();
  expect(pitch?.activeSpinRpm).toBeUndefined();
});

it('derives spin efficiency from the trajectory classification shown in the pitch record', () => {
  const samples = Array.from({ length: 17 }, (_, index) => {
    const t = index / 16;
    return { x: 300 + 320 * t, y: 240 + 100 * t, timestampMs: index * 40,
      width: 17 - 10 * t, height: 17 - 10 * t, confidence: 0.9 };
  });
  const pitch = computeRealPitchFromDetections({
    detections: samples, cameraAngle, videoWidth, videoHeight,
    discipline: 'pitching', distanceMeters: 18.44, isFinalized: true,
  });
  expect(pitch?.pitchType).toBe('四縫線快速球');
  expect(pitch?.efficiencyPct).toBe(94);
});

it('rejects missing source frames outside flight endpoints but tolerates interior skips', () => {
  const times = Array.from({ length: 24 }, (_, i) => i * 33);
  const skip = (index: number) => times.filter((_, i) => i !== index);
  expect(hasEndpointGap(skip(3), times[4], times[18])).toBe(true);
  expect(hasEndpointGap(skip(19), times[4], times[18])).toBe(true);
  expect(hasEndpointGap(skip(10), times[4], times[18])).toBe(false);
});
