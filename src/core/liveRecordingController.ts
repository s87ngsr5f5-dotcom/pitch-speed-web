import { BallDetection } from '../types';
import { getBloodCore } from './bloodCoreBridge';

export type LiveRecordingState = 'IDLE_READY' | 'RECORDING_TRACKING' | 'FINALIZING_CLIP';

export type PitchTrackSource = 'yolo' | 'motion';

export interface PublishedPitchStamp {
  catchMs: number;
  releaseMs: number;
  source: PitchTrackSource;
}

export interface PublishAttemptInput {
  catchMs: number;
  releaseMs: number;
  source: PitchTrackSource;
  /** poseGate 是否就绪且可用（!poseGate.isPoseAvailable(ts) 或 poseWorker 未 READY 时为 false） */
  poseAvailable: boolean;
  /** 球体轨迹（YOLO 快路径校验用） */
  track: readonly Pick<BallDetection, 'x' | 'y' | 'timestampMs'>[];
  videoWidth: number;
  videoHeight: number;
  /** 是否在末端检测到进手套骤停 */
  hitGloveStop?: boolean;
  /** 仅允许 handleStopRecording 尾段补算显式传入 true（且不重复触发 finalizeAndSaveLiveClip） */
  allowDuringFinalizing?: boolean;
}

export interface PublishDecision {
  allowed: boolean;
  /** 唯一 Clip 拥有权：仅在允许发布且首次确认该球时为 true，触发唯一一次 finalizeAndSaveLiveClip() */
  shouldFinalizeClip: boolean;
  reason?:
    | 'finalizing'
    | 'duplicate_window'
    | 'insufficient_frames'
    | 'insufficient_span'
    | 'non_forward_motion';
}

export interface RecordingControllerSnapshot {
  state: LiveRecordingState;
  pendingStartOnReady: boolean;
  recordingStartedAtMs: number | null;
  lastPublishedPitch: PublishedPitchStamp | null;
}

export const DUPLICATE_PITCH_WINDOW_MS = 1050;
export const RECORDING_ROTATION_LIMIT_MS = 45_000;
export const IDLE_ROTATION_INTERVAL_MS = 6_000;

/**
 * poseGate 未就绪时对 YOLO 快路径执行单向飞行走廊安全校验，防止准备期手臂晃动或回传球误报。
 * 要求：
 * - 帧数 >= 5（或进手套骤停且帧数 >= 4）
 * - 起止空间跨距 >= 0.03 * min(vw, vh)
 * - 沿主飞行方向的前向步数比例 >= 0.75
 */
export function validateYoloFastPathWithoutPose(
  track: readonly Pick<BallDetection, 'x' | 'y'>[],
  videoWidth: number,
  videoHeight: number,
  hitGloveStop = false,
): { valid: boolean; reason?: 'insufficient_frames' | 'insufficient_span' | 'non_forward_motion' } {
  const blood = getBloodCore();
  if (blood) {
    const n = track.length;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = track[i].x;
      ys[i] = track[i].y;
    }
    const code = blood.validateYoloFastPath(xs, ys, videoWidth, videoHeight, hitGloveStop);
    if (code === 0) return { valid: true };
    if (code === 1) return { valid: false, reason: 'insufficient_frames' };
    if (code === 2) return { valid: false, reason: 'insufficient_span' };
    return { valid: false, reason: 'non_forward_motion' };
  }

  const minFrames = hitGloveStop ? 4 : 5;
  if (track.length < minFrames) {
    return { valid: false, reason: 'insufficient_frames' };
  }

  const first = track[0];
  const last = track[track.length - 1];
  const dx = last.x - first.x;
  const dy = last.y - first.y;
  const span = Math.hypot(dx, dy);
  const shortSide = Math.min(videoWidth, videoHeight);
  if (!(shortSide > 0) || span < shortSide * 0.03) {
    return { valid: false, reason: 'insufficient_span' };
  }

  let forwardSteps = 0;
  const stepCount = track.length - 1;
  for (let i = 1; i < track.length; i++) {
    const sx = track[i].x - track[i - 1].x;
    const sy = track[i].y - track[i - 1].y;
    if (sx * dx + sy * dy > 0) forwardSteps++;
  }

  if (forwardSteps / Math.max(1, stepCount) < 0.75) {
    return { valid: false, reason: 'non_forward_motion' };
  }

  return { valid: true };
}

/**
 * 即时相机录影、双轨测速去重（±1050ms）与 Clip 唯一拥有权纯状态机控制器。
 * 完全不依赖 DOM/Browser API，供 SmartScoutLiveCamera.tsx 接线及 Vitest 单元测试验证。
 */
export class LiveRecordingController {
  private state: LiveRecordingState = 'IDLE_READY';
  private pendingStartOnReady = false;
  private recordingStartedAtMs: number | null = null;
  private lastRotationAtMs: number | null = null;
  private lastPublishedPitch: PublishedPitchStamp | null = null;

  getSnapshot(): RecordingControllerSnapshot {
    return {
      state: this.state,
      pendingStartOnReady: this.pendingStartOnReady,
      recordingStartedAtMs: this.recordingStartedAtMs,
      lastPublishedPitch: this.lastPublishedPitch ? { ...this.lastPublishedPitch } : null,
    };
  }

  getState(): LiveRecordingState {
    return this.state;
  }

  isPendingStartOnReady(): boolean {
    return this.pendingStartOnReady;
  }

  /**
   * 响应用户按下「錄影」按钮。
   * 若模型尚未就绪（!isWorkerReady），登记 pendingStartOnReady = true；
   * 若模型已就绪，立刻进入 RECORDING_TRACKING 状态并启动专属录影段。
   */
  pressRecord(isWorkerReady: boolean, nowMs: number): RecordingControllerSnapshot {
    if (this.state !== 'IDLE_READY') {
      return this.getSnapshot();
    }
    if (!isWorkerReady) {
      this.pendingStartOnReady = true;
      return this.getSnapshot();
    }
    this.pendingStartOnReady = false;
    this.state = 'RECORDING_TRACKING';
    this.recordingStartedAtMs = nowMs;
    this.lastRotationAtMs = nowMs;
    return this.getSnapshot();
  }

  /**
   * 模型 Worker 上报 READY 时调用：若此前用户已按下录影，立刻自动转入 RECORDING_TRACKING。
   */
  onWorkerReady(nowMs: number): boolean {
    if (this.pendingStartOnReady && this.state === 'IDLE_READY') {
      this.pendingStartOnReady = false;
      this.state = 'RECORDING_TRACKING';
      this.recordingStartedAtMs = nowMs;
      this.lastRotationAtMs = nowMs;
      return true;
    }
    return false;
  }

  /**
   * 取消尚未就绪的等待启动标记（如切换来源或退出）。
   */
  cancelPendingStart(): void {
    this.pendingStartOnReady = false;
  }

  /**
   * 手动停止录影或单球进手套准备封存 Clip 时进入 FINALIZING_CLIP。
   */
  requestStopRecording(): RecordingControllerSnapshot {
    this.pendingStartOnReady = false;
    if (this.state === 'RECORDING_TRACKING') {
      this.state = 'FINALIZING_CLIP';
    }
    return this.getSnapshot();
  }

  /**
   * 单球 Clip 封存/补算完成，返回 IDLE_READY。
   */
  completeFinalization(): RecordingControllerSnapshot {
    this.state = 'IDLE_READY';
    this.recordingStartedAtMs = null;
    this.lastRotationAtMs = null;
    return this.getSnapshot();
  }

  /**
   * 外部实际完成一次分段轮替后显式记录轮替时间戳，绝不影响 recordingStartedAtMs 计时显示。
   */
  markSegmentRotated(nowMs: number): void {
    if (this.state === 'RECORDING_TRACKING') {
      this.lastRotationAtMs = nowMs;
    }
  }

  /**
   * 纯查询（无副作用）：录影中或封存中暂停 6 秒闲置短轮替，仅在距上次分段轮替达到 45s 安全上限时返回 false。
   */
  shouldSuppressIdleRotation(nowMs?: number): boolean {
    if (this.state === 'IDLE_READY') return false;
    const anchorMs = this.lastRotationAtMs ?? this.recordingStartedAtMs;
    if (
      this.state === 'RECORDING_TRACKING' &&
      nowMs !== undefined &&
      anchorMs !== null &&
      nowMs - anchorMs >= RECORDING_ROTATION_LIMIT_MS
    ) {
      return false;
    }
    return true;
  }

  /**
   * 判定目标时间点是否落在最近已发布投球的 ±1050ms 去重窗口内。
   */
  isDuplicatePitchWindow(catchMs: number, releaseMs: number): boolean {
    if (!this.lastPublishedPitch) return false;
    const blood = getBloodCore();
    if (blood) {
      return blood.isDuplicatePitchWindow(
        catchMs,
        releaseMs,
        this.lastPublishedPitch.catchMs,
        this.lastPublishedPitch.releaseMs,
        DUPLICATE_PITCH_WINDOW_MS,
      );
    }
    return (
      Math.abs(catchMs - this.lastPublishedPitch.catchMs) <= DUPLICATE_PITCH_WINDOW_MS ||
      Math.abs(releaseMs - this.lastPublishedPitch.releaseMs) <= DUPLICATE_PITCH_WINDOW_MS
    );
  }

  /**
   * 双轨（YOLO / Motion）发布仲裁与 Clip 唯一拥有权获取：
   * - 同一球 ±1050ms 窗口内仅首次触发 allowed=true 与 shouldFinalizeClip=true
   * - poseGate 未就绪时，YOLO 快路径必须满足单向飞行走廊安全校验
   */
  tryAcquirePublish(input: PublishAttemptInput): PublishDecision {
    if (this.state === 'FINALIZING_CLIP' && !input.allowDuringFinalizing) {
      return {
        allowed: false,
        shouldFinalizeClip: false,
        reason: 'finalizing',
      };
    }

    if (this.isDuplicatePitchWindow(input.catchMs, input.releaseMs)) {
      return {
        allowed: false,
        shouldFinalizeClip: false,
        reason: 'duplicate_window',
      };
    }

    if (input.source === 'yolo' && !input.poseAvailable) {
      const check = validateYoloFastPathWithoutPose(
        input.track,
        input.videoWidth,
        input.videoHeight,
        Boolean(input.hitGloveStop),
      );
      if (!check.valid) {
        return {
          allowed: false,
          shouldFinalizeClip: false,
          reason: check.reason,
        };
      }
    }

    this.lastPublishedPitch = {
      catchMs: input.catchMs,
      releaseMs: input.releaseMs,
      source: input.source,
    };

    return {
      allowed: true,
      // 尾段补算已由 handleStopRecording 提前封存 clip，禁止再次并发 finalizeAndSaveLiveClip
      shouldFinalizeClip: this.state !== 'FINALIZING_CLIP',
    };
  }

  /**
   * 切换相机或视频源时清空状态与去重记录。
   */
  reset(): void {
    this.state = 'IDLE_READY';
    this.pendingStartOnReady = false;
    this.recordingStartedAtMs = null;
    this.lastRotationAtMs = null;
    this.lastPublishedPitch = null;
  }
}
