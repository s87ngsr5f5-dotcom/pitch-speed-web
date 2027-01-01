import { describe, expect, it } from 'vitest';
import { LiveFpsMonitor } from './liveFpsMonitor';

describe('LiveFpsMonitor', () => {
  it('returns measuredFps = 0 until at least 10 frames (9 intervals) are recorded', () => {
    const monitor = new LiveFpsMonitor(60);
    for (let i = 0; i < 9; i++) {
      const telemetry = monitor.recordFrame(i * 16.67);
      expect(telemetry.measuredFps).toBe(0);
      expect(telemetry.isBelowTarget).toBe(false);
    }
    const tenth = monitor.recordFrame(9 * 16.67);
    expect(tenth.measuredFps).toBeCloseTo(60, 0);
    expect(tenth.isBelowTarget).toBe(false);
  });

  it('reports native 60fps and 120fps streams without flagging isBelowTarget', () => {
    const monitor60 = new LiveFpsMonitor(60);
    for (let i = 0; i < 15; i++) monitor60.recordFrame(i * (1000 / 60));
    expect(monitor60.getTelemetry()).toEqual({
      targetFps: 60,
      measuredFps: 60,
      isBelowTarget: false,
    });

    const monitor120 = new LiveFpsMonitor(120);
    for (let i = 0; i < 15; i++) monitor120.recordFrame(i * (1000 / 120));
    expect(monitor120.getTelemetry().measuredFps).toBeCloseTo(120, 0);
    expect(monitor120.getTelemetry().isBelowTarget).toBe(false);
  });

  it('flags isBelowTarget when hardware runs at 30fps against a 60fps target', () => {
    const monitor = new LiveFpsMonitor(60);
    for (let i = 0; i < 12; i++) monitor.recordFrame(i * (1000 / 30));
    const telemetry = monitor.getTelemetry();
    expect(telemetry.measuredFps).toBeCloseTo(30, 0);
    expect(telemetry.isBelowTarget).toBe(true);
  });

  it('ignores single-frame GC spikes and resets cleanly', () => {
    const monitor = new LiveFpsMonitor(60);
    let ts = 0;
    for (let i = 0; i < 12; i++) {
      ts += i === 5 ? 180 : 16.67;
      monitor.recordFrame(ts);
    }
    expect(monitor.getTelemetry().measuredFps).toBeCloseTo(60, 0);
    expect(monitor.getTelemetry().isBelowTarget).toBe(false);

    monitor.reset();
    expect(monitor.getTelemetry().measuredFps).toBe(0);
  });

  it('truthfully drops from 60fps to ~1.5fps when camera stalls while ignoring background pauses (> 5000ms)', () => {
    const monitor = new LiveFpsMonitor(60);
    let ts = 0;
    for (let i = 0; i < 20; i++) {
      ts += 16.67;
      monitor.recordFrame(ts);
    }
    expect(monitor.getTelemetry().measuredFps).toBeCloseTo(60, 0);

    // 单次切后台脉冲 (> 5000ms) 不应污染实测 FPS
    ts += 8000;
    monitor.recordFrame(ts);
    expect(monitor.getTelemetry().measuredFps).toBeCloseTo(60, 0);

    // 真实降帧至 1.5fps（dt ≈ 666.7ms）
    for (let i = 0; i < 4; i++) {
      ts += 666.7;
      monitor.recordFrame(ts);
    }
    const stalled = monitor.getTelemetry();
    expect(stalled.measuredFps).toBeLessThanOrEqual(2);
    expect(stalled.measuredFps).toBeGreaterThanOrEqual(1);
    expect(stalled.isBelowTarget).toBe(true);
  });
});
