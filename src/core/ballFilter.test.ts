import { describe, expect, it } from 'vitest';
import { equivalentBallDiameter, isFlightCorridorBall, spatialCellBin } from './ballFilter';

describe('ballFilter', () => {
  it('computes equivalent diameter using geometric mean', () => {
    expect(equivalentBallDiameter(8, 8)).toBe(8);
    expect(equivalentBallDiameter(16, 4)).toBe(8);
    expect(equivalentBallDiameter(14, 5)).toBeCloseTo(Math.sqrt(70), 4);
  });

  it('accepts motion-blurred baseballs with aspect ratio up to 4.5 when short edge is compact', () => {
    const blurred = { x: 320, y: 360, width: 32, height: 8 }; // aspect = 4.0, shortEdge = 8 <= 1280 * 0.045 (57.6)
    expect(isFlightCorridorBall(blurred, 1280, 720, false)).toBe(true);

    const verticalBlur = { x: 300, y: 400, width: 9, height: 39 }; // aspect = 4.33
    expect(isFlightCorridorBall(verticalBlur, 1280, 720, false)).toBe(true);
  });

  it('rejects elongated lights/lines with aspect > 4.5 or overly thick short edge', () => {
    const tubeLight = { x: 400, y: 200, width: 90, height: 15 }; // aspect = 6.0
    expect(isFlightCorridorBall(tubeLight, 1280, 720, false)).toBe(false);

    const thickBar = { x: 400, y: 200, width: 160, height: 48 }; // aspect = 3.33, shortEdge = 48 > 640*0.045(28.8)
    expect(isFlightCorridorBall(thickBar, 640, 720, false)).toBe(false);
  });

  it('suppresses any candidate sitting inside static background bins regardless of aspect ratio', () => {
    const elongatedDet = { x: 500, y: 250, width: 28, height: 8 }; // aspect = 3.5
    const roundDet = { x: 600, y: 300, width: 10, height: 10 }; // aspect = 1.0
    const staticBins = new Set([spatialCellBin(elongatedDet), spatialCellBin(roundDet)]);
    expect(isFlightCorridorBall(elongatedDet, 1280, 720, false, { staticBins })).toBe(false);
    expect(isFlightCorridorBall(roundDet, 1280, 720, false, { staticBins })).toBe(false);
    expect(isFlightCorridorBall({ ...roundDet, x: 640 }, 1280, 720, false, { staticBins })).toBe(true);
  });

  it('rejects out-of-bounds coordinates, non-positive sizes, and oversized landscape bars', () => {
    expect(isFlightCorridorBall({ x: -1, y: 300, width: 10, height: 10 }, 1280, 720, true)).toBe(false);
    expect(isFlightCorridorBall({ x: 1280, y: 300, width: 10, height: 10 }, 1280, 720, true)).toBe(false);
    expect(isFlightCorridorBall({ x: 300, y: 720, width: 10, height: 10 }, 1280, 720, true)).toBe(false);
    expect(isFlightCorridorBall({ x: 300, y: 300, width: 0, height: 10 }, 1280, 720, true)).toBe(false);
    // 横屏下短边超过 min(min(vw, vh) * 0.045, 32) 的巨型粗条必须拒绝
    expect(isFlightCorridorBall({ x: 640, y: 360, width: 180, height: 43 }, 1280, 720, false)).toBe(false);
    expect(isFlightCorridorBall({ x: 960, y: 540, width: 300, height: 72 }, 1920, 1080, false)).toBe(false);
  });

  it('enforces vertical flight corridor bounds only when no custom ROI region is set', () => {
    const outOfTop = { x: 400, y: 30, width: 10, height: 10 }; // ny = 0.041 < 0.08
    const outOfBottom = { x: 400, y: 600, width: 10, height: 10 }; // ny = 0.833 > 0.78
    expect(isFlightCorridorBall(outOfTop, 1280, 720, false)).toBe(false);
    expect(isFlightCorridorBall(outOfBottom, 1280, 720, false)).toBe(false);
    expect(isFlightCorridorBall(outOfTop, 1280, 720, true)).toBe(true);
  });
});
