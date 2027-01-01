import { describe, expect, it } from 'vitest';
import {
  LiveRecordingController,
  RECORDING_ROTATION_LIMIT_MS,
  validateYoloFastPathWithoutPose,
} from './liveRecordingController';

const makeStraightTrack = (count: number, startX = 200, startY = 200, stepX = 18, stepY = 12) =>
  Array.from({ length: count }, (_, i) => ({
    x: startX + i * stepX,
    y: startY + i * stepY,
    timestampMs: 1000 + i * 33,
  }));

describe('LiveRecordingController', () => {
  it('transitions IDLE_READY -> RECORDING_TRACKING -> FINALIZING_CLIP -> IDLE_READY when worker is ready', () => {
    const controller = new LiveRecordingController();
    expect(controller.getState()).toBe('IDLE_READY');
    expect(controller.shouldSuppressIdleRotation(100)).toBe(false);

    controller.pressRecord(true, 1000);
    expect(controller.getState()).toBe('RECORDING_TRACKING');
    expect(controller.isPendingStartOnReady()).toBe(false);
    expect(controller.shouldSuppressIdleRotation(7000)).toBe(true);
    // 超过 45s 安全上限时允许安全分段轮替
    expect(controller.shouldSuppressIdleRotation(1000 + RECORDING_ROTATION_LIMIT_MS)).toBe(false);

    controller.requestStopRecording();
    expect(controller.getState()).toBe('FINALIZING_CLIP');

    controller.completeFinalization();
    expect(controller.getState()).toBe('IDLE_READY');
  });

  it('defers recording with pendingStartOnReady until worker reports READY', () => {
    const controller = new LiveRecordingController();
    controller.pressRecord(false, 500);
    expect(controller.getState()).toBe('IDLE_READY');
    expect(controller.isPendingStartOnReady()).toBe(true);

    const started = controller.onWorkerReady(1400);
    expect(started).toBe(true);
    expect(controller.getState()).toBe('RECORDING_TRACKING');
    expect(controller.isPendingStartOnReady()).toBe(false);
    expect(controller.getSnapshot().recordingStartedAtMs).toBe(1400);
  });

  it('enforces ±1050ms dual-track deduplication and single clip finalization ownership', () => {
    const controller = new LiveRecordingController();
    const track = makeStraightTrack(6);

    const first = controller.tryAcquirePublish({
      catchMs: 2400,
      releaseMs: 1950,
      source: 'yolo',
      poseAvailable: true,
      track,
      videoWidth: 1280,
      videoHeight: 720,
    });
    expect(first).toEqual({ allowed: true, shouldFinalizeClip: true });

    // 同一球由 Motion 轨迹在 +300ms 后再次上报，必须被去重拦截且禁止再次 finalize clip
    const duplicateMotion = controller.tryAcquirePublish({
      catchMs: 2650,
      releaseMs: 1980,
      source: 'motion',
      poseAvailable: true,
      track,
      videoWidth: 1280,
      videoHeight: 720,
    });
    expect(duplicateMotion).toEqual({
      allowed: false,
      shouldFinalizeClip: false,
      reason: 'duplicate_window',
    });

    // 下一球（间隔 > 1050ms）正常放行并再次拥有唯一 finalize 权限
    const nextPitch = controller.tryAcquirePublish({
      catchMs: 4200,
      releaseMs: 3750,
      source: 'motion',
      poseAvailable: true,
      track,
      videoWidth: 1280,
      videoHeight: 720,
    });
    expect(nextPitch).toEqual({ allowed: true, shouldFinalizeClip: true });
  });

  it('validates YOLO fast-path safety constraints when poseGate is unavailable', () => {
    const controller = new LiveRecordingController();

    // 1. 无手套骤停时仅 4 帧被拦截
    const tooShort = controller.tryAcquirePublish({
      catchMs: 2000,
      releaseMs: 1600,
      source: 'yolo',
      poseAvailable: false,
      track: makeStraightTrack(4),
      videoWidth: 1280,
      videoHeight: 720,
      hitGloveStop: false,
    });
    expect(tooShort).toEqual({
      allowed: false,
      shouldFinalizeClip: false,
      reason: 'insufficient_frames',
    });

    // 2. hitGloveStop=true 且 4 帧 + 足够跨距 + 单向飞行 -> 放行
    const withStop = controller.tryAcquirePublish({
      catchMs: 2000,
      releaseMs: 1600,
      source: 'yolo',
      poseAvailable: false,
      track: makeStraightTrack(4),
      videoWidth: 1280,
      videoHeight: 720,
      hitGloveStop: true,
    });
    expect(withStop).toEqual({ allowed: true, shouldFinalizeClip: true });

    // 3. 来回晃动（前向比例 < 0.75）必须拦截
    const jitterCheck = validateYoloFastPathWithoutPose(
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
    expect(jitterCheck.valid).toBe(false);
    expect(jitterCheck.reason).toBe('non_forward_motion');
  });

  it('clears state and deduplication stamp on reset()', () => {
    const controller = new LiveRecordingController();
    controller.pressRecord(true, 100);
    controller.tryAcquirePublish({
      catchMs: 1500,
      releaseMs: 1100,
      source: 'yolo',
      poseAvailable: true,
      track: makeStraightTrack(5),
      videoWidth: 1280,
      videoHeight: 720,
    });
    controller.reset();
    expect(controller.getSnapshot()).toEqual({
      state: 'IDLE_READY',
      pendingStartOnReady: false,
      recordingStartedAtMs: null,
      lastPublishedPitch: null,
    });
  });

  it('preserves recordingStartedAtMs across 45s rotation and blocks concurrent publishes during FINALIZING_CLIP', () => {
    const controller = new LiveRecordingController();
    controller.pressRecord(true, 10_000);

    // 45s 达到时 shouldSuppressIdleRotation 返回 false 但不重置 UI 录影开始时间
    expect(controller.shouldSuppressIdleRotation(10_000 + RECORDING_ROTATION_LIMIT_MS)).toBe(false);
    expect(controller.getSnapshot().recordingStartedAtMs).toBe(10_000);

    // 显式登记分段轮替后重新进入抑制窗口，UI 计时起点仍保持 10_000
    controller.markSegmentRotated(10_000 + RECORDING_ROTATION_LIMIT_MS);
    expect(controller.shouldSuppressIdleRotation(10_000 + RECORDING_ROTATION_LIMIT_MS + 5_000)).toBe(true);
    expect(controller.getSnapshot().recordingStartedAtMs).toBe(10_000);

    // 进入 FINALIZING_CLIP 后，并发 YOLO/Motion 发布被拒绝，仅显式尾段补算放行且不重复 finalize
    controller.requestStopRecording();
    const blocked = controller.tryAcquirePublish({
      catchMs: 2500,
      releaseMs: 2050,
      source: 'yolo',
      poseAvailable: true,
      track: makeStraightTrack(6),
      videoWidth: 1280,
      videoHeight: 720,
    });
    expect(blocked).toEqual({
      allowed: false,
      shouldFinalizeClip: false,
      reason: 'finalizing',
    });

    const tailAllowed = controller.tryAcquirePublish({
      catchMs: 2500,
      releaseMs: 2050,
      source: 'motion',
      poseAvailable: true,
      track: makeStraightTrack(6),
      videoWidth: 1280,
      videoHeight: 720,
      allowDuringFinalizing: true,
    });
    expect(tailAllowed).toEqual({
      allowed: true,
      shouldFinalizeClip: false,
    });
  });
});
