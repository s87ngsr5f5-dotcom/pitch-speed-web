import { isDistantPitcherPose, isForegroundPitcherEndpoint, isNearCatcherGlove, isNearPitcherRelease, isOutsideForegroundPlayer, matchesDistantPitcherRelease } from './pitcherPoseGate';
import {
  SmartScoutPitchRecord,
  computeRealPitchFromDetections,
} from '../data/smartScoutDefaultSessions';
import { MAX_PITCH_SAMPLE_GAP_MS } from './smartScoutEngine';
import { extractFlyingBallTrackFromFrames, MotionFrame } from './motionBallTracker';
import { PitcherPoseGate, PoseKeypoints, PoseReleaseEvent } from './pitcherPoseGate';
import { BallDetection, TunnelBoxConfig } from '../types';
import { isFlightCorridorBall, spatialCellBin } from './ballFilter';
import { getBloodCore, initBloodCore } from './bloodCoreBridge';

export interface ActivitySample {
  timeSec: number;
  energy: number;
}

export interface ScanWindow {
  startSec: number;
  endSec: number;
  preferYolo: boolean;
}

/**
 * Ultra-lightweight (< 0.15ms/frame) 120px coarse steady-camera activity profiler.
 * Runs during normal 1.0x playback with zero GPU readback stall to pinpoint the
 * exact 1.6-2.0s pitching window while ignoring standing idle periods & camera pans.
 */
export class SteadyActivityProfiler {
  private canvas: HTMLCanvasElement | null = null;
  private prevGray: Uint8Array | null = null;
  private pw = 0;
  private ph = 0;
  private lastTimeSec = -1;
  private mediaTimesSec: number[] = [];
  samples: ActivitySample[] = [];

  reset(): void {
    this.prevGray = null;
    this.lastTimeSec = -1;
    this.mediaTimesSec = [];
    this.samples = [];
  }

  /** 记录 1.0x 播放期间 rVFC 提供的真实 mediaTime（秒），用于轻量探测视频原生 FPS */
  recordMediaTime(mediaTimeSec: number): void {
    if (!Number.isFinite(mediaTimeSec) || mediaTimeSec < 0) return;
    const prev = this.mediaTimesSec[this.mediaTimesSec.length - 1];
    if (prev === undefined || mediaTimeSec > prev + 0.002) {
      this.mediaTimesSec.push(mediaTimeSec);
      if (this.mediaTimesSec.length > 120) this.mediaTimesSec.shift();
    }
  }

  /** 基于播放期观察到的 mediaTime 差值中位数判别原生 FPS（不足样本时返回 null） */
  getObservedFps(): number | null {
    return detectFpsFromMediaTimes(this.mediaTimesSec);
  }

  sample(video: HTMLVideoElement, timeSec: number): void {
    if (video.videoWidth === 0 || video.videoHeight === 0) return;
    if (timeSec <= this.lastTimeSec + 0.01) return;
    this.lastTimeSec = timeSec;

    const w = video.videoWidth;
    const h = video.videoHeight;
    const scale = Math.min(1, 120 / Math.min(w, h));
    const pw = Math.max(48, Math.round(w * scale));
    const ph = Math.max(48, Math.round(h * scale));

    if (!this.canvas) this.canvas = document.createElement('canvas');
    if (this.pw !== pw || this.ph !== ph) {
      this.pw = pw;
      this.ph = ph;
      this.canvas.width = pw;
      this.canvas.height = ph;
      this.prevGray = null;
    }

    const ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    try {
      ctx.drawImage(video, 0, 0, pw, ph);
      const rgba = ctx.getImageData(0, 0, pw, ph).data;
      const gray = new Uint8Array(pw * ph);
      for (let i = 0, j = 0; i < gray.length; i++, j += 4) {
        gray[i] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
      }

      if (this.prevGray && this.prevGray.length === gray.length) {
        let total = 0;
        let highDiff = 0;
        let changed = 0;
        let activePixels = 0;
        let borderTotal = 0;
        let borderChanged = 0;
        const yMin = Math.floor(ph * 0.14);
        const yMax = Math.ceil(ph * 0.78);
        const bxMargin = Math.max(4, Math.floor(pw * 0.12));
        const byMargin = Math.max(4, Math.floor(ph * 0.12));

        for (let y = 0; y < ph; y += 2) {
          const row = y * pw;
          const inField = y >= yMin && y < yMax;
          const onBorderY = y < byMargin || y >= ph - byMargin;
          for (let x = 0; x < pw; x += 2) {
            const idx = row + x;
            const d = Math.abs(gray[idx] - this.prevGray[idx]);
            total++;
            if (d > 4) highDiff++;
            if (d >= 14) changed++;
            if (inField && d >= 18) activePixels++;
            if (onBorderY || x < bxMargin || x >= pw - bxMargin) {
              borderTotal++;
              if (d >= 14) borderChanged++;
            }
          }
        }
        // 同时核查全局与画面外圈静止度，防止片尾镜头缓慢移走产生假高能量把窗口吸到片尾
        const blood = getBloodCore();
        const borderSteady = blood
          ? blood.isBorderSteady(this.prevGray, gray, pw, ph, 0.10)
          : borderTotal === 0 || borderChanged / borderTotal <= 0.10;
        const isSteady = total > 0 && highDiff / total <= 0.5 && changed / total <= 0.14 && borderSteady;
        const energy = isSteady ? activePixels / Math.max(1, total) : 0;
        this.samples.push({ timeSec, energy });
        if (this.samples.length > 600) this.samples.shift();
      }
      this.prevGray = gray;
    } catch {
      // ignore transient canvas readback failure
    }
  }

  /** Choose 1–2 focused ~1.8s candidate pitch windows for zero-drop analysis. */
  pickCandidateWindows(durationSec: number, yoloSeedTimesSec: number[]): ScanWindow[] {
    return pickPitchScanWindows(durationSec, this.samples, yoloSeedTimesSec);
  }
}

/** Pure helper (unit-testable) to select 1–2 optimal ~1.8s pitch scan windows. */
export function pickPitchScanWindows(
  durationSec: number,
  samples: ActivitySample[],
  yoloSeedTimesSec: number[],
): ScanWindow[] {
  if (!Number.isFinite(durationSec) || durationSec <= 0.4) return [];
  // 支持最长 60s 实拍长片，不再硬截断在 20s 导致片中后段投球遗漏
  const dur = Math.min(durationSec, 60);
  const windows: ScanWindow[] = [];

  // 1) If YOLO already saw candidate detections during 1.0x playback, lock onto them first!
  if (yoloSeedTimesSec.length > 0) {
    const sorted = [...yoloSeedTimesSec].sort((a, b) => a - b);
    const mid = sorted[Math.floor(sorted.length / 2)];
    const start = Math.max(0.05, Math.min(sorted[0] - 0.55, mid - 0.75));
    const end = Math.min(dur - 0.05, Math.max(sorted[sorted.length - 1] + 0.65, start + 1.5));
    windows.push({ startSec: start, endSec: Math.min(dur - 0.05, Math.max(end, start + 1.1)), preferYolo: true });
  }

  // 2) Short clip (<= 4.2s): full clip is already ~100 frames — cover whole steady range
  if (dur <= 4.2) {
    if (windows.length === 0) {
      windows.push({ startSec: 0.08, endSec: Math.max(0.5, dur - 0.05), preferYolo: true });
    } else if (windows[0].endSec - windows[0].startSec < dur * 0.7) {
      windows.push({ startSec: 0.08, endSec: Math.max(0.5, dur - 0.05), preferYolo: false });
    }
    return windows;
  }

  // 3) Longer clip (> 4.2s): pick up to 2 non-overlapping peak steady-camera motion bursts
  //    (ignores idle & camera pan, and guarantees finding the pitch even if a post-pitch walk-off also had high motion!)
  if (samples.length >= 6) {
    for (let attempt = 0; attempt < 2 && windows.length < 2; attempt++) {
      let bestCenter = dur * 0.5;
      let bestSum = -1;
      for (let i = 0; i < samples.length; i++) {
        const t0 = samples[i].timeSec;
        const center = t0 + 0.75;
        // Skip centers already covered by an existing window
        if (windows.some((w) => center >= w.startSec && center <= w.endSec)) continue;
        let sum = 0;
        for (let j = i; j < samples.length && samples[j].timeSec - t0 <= 1.5; j++) {
          sum += samples[j].energy;
        }
        if (sum > bestSum) {
          bestSum = sum;
          bestCenter = center;
        }
      }
      if (bestSum > 0.001) {
        // Biomechanics rule: peak body motion (leg lift + stride) precedes ball flight by 0.5–1.8s,
        // so extend the window asymmetrically forward (+2.15s) to guarantee full release-to-glove capture!
        const s = Math.max(0.05, bestCenter - 0.65);
        const e = Math.min(dur - 0.05, bestCenter + 2.15);
        const overlaps = windows.some((w) => !(e < w.startSec + 0.3 || s > w.endSec - 0.3));
        if (!overlaps) {
          windows.push({ startSec: s, endSec: e, preferYolo: false });
        }
      } else {
        break;
      }
    }
  }

  if (windows.length === 0) {
    const mid = dur * 0.5;
    windows.push({ startSec: Math.max(0.05, mid - 1.5), endSec: Math.min(dur - 0.05, mid + 1.5), preferYolo: true });
  }
  // Keep YOLO-seeded windows first, and sort steady motion windows chronologically so the actual pitch
  // is always analyzed before any post-pitch walk-off motion!
  return windows
    .slice(0, 2)
    .sort((a, b) => (a.preferYolo === b.preferYolo ? a.startSec - b.startSec : a.preferYolo ? -1 : 1));
}

function spatialBin(det: BallDetection): number {
  return spatialCellBin(det, 14);
}

function hasStableAppearance(samples: BallDetection[]): boolean {
  const robustRange = (values: number[]) => {
    values.sort((a, b) => a - b);
    const trim = Math.floor(values.length / 10);
    return values[values.length - 1 - trim] - values[trim];
  };
  const sizes = samples.map((sample) => Math.max(sample.width, sample.height));
  const sizeSpread = robustRange(sizes);
  return sizeSpread <= Math.max(2, sizes[Math.floor(sizes.length / 2)] * 0.24) &&
    Math.hypot(robustRange(samples.map((sample) => sample.x)), robustRange(samples.map((sample) => sample.y))) <= 4;
}

/** A 14px cell can hold a real shrinking ball for many consecutive frames. */
export function persistentBackgroundBins(frames: readonly BallDetection[][]): Set<number> {
  const samplesByBin = new Map<number, BallDetection[]>();
  for (const detections of frames) {
    const binsThisFrame = new Set<number>();
    for (const detection of detections) {
      const bin = spatialBin(detection);
      if (binsThisFrame.has(bin)) continue;
      binsThisFrame.add(bin);
      const samples = samplesByBin.get(bin);
      if (samples) samples.push(detection);
      else samplesByBin.set(bin, [detection]);
    }
  }
  const result = new Set<number>();
  for (const [bin, samples] of samplesByBin) {
    if (samples.length < 6 || samples.at(-1)!.timestampMs - samples[0].timestampMs < 450) continue;
    if (hasStableAppearance(samples)) result.add(bin);
  }
  return result;
}

/**
 * 根据一组连续单调递增的 mediaTime（秒）中位帧间隔判别视频原生帧率（常见 30 / 60 / 120fps）。
 */
export function detectFpsFromMediaTimes(mediaTimesSec: readonly number[]): number | null {
  if (mediaTimesSec.length < 6) return null;
  const dtsMs: number[] = [];
  for (let i = 1; i < mediaTimesSec.length; i++) {
    const dtMs = (mediaTimesSec[i] - mediaTimesSec[i - 1]) * 1000;
    if (dtMs >= 3 && dtMs <= 100) dtsMs.push(dtMs);
  }
  if (dtsMs.length < 5) return null;
  dtsMs.sort((a, b) => a - b);
  const medianDt = dtsMs[Math.floor(dtsMs.length / 2)];
  const rawFps = 1000 / medianDt;
  // 吸附至常见标准帧率（±10% 内），否则取实测并夹限 [24, 240]
  for (const stdFps of [24, 25, 30, 50, 60, 120, 240]) {
    if (Math.abs(rawFps - stdFps) <= stdFps * 0.1) return stdFps;
  }
  return Math.max(24, Math.min(240, Math.round(rawFps)));
}

/**
 * 计算三帧差分轨迹端点动态半帧补偿（毫秒）：
 * 30fps 下 ≈ 16.7ms，60fps 下 ≈ 8.3ms，120fps 下 ≈ 4.2ms，避免高速流多加多余飞行时间。
 */
export function computeTemporalHalfFramePadMs(
  track: readonly Pick<BallDetection, 'timestampMs'>[],
): number {
  const dts: number[] = [];
  for (let i = 1; i < track.length; i++) {
    const dt = track[i].timestampMs - track[i - 1].timestampMs;
    if (dt > 1 && dt < 200) dts.push(dt);
  }
  if (dts.length === 0) return 16.7;
  dts.sort((a, b) => a - b);
  const medianDt = dts[Math.floor(dts.length / 2)];
  return Number((0.5 * Math.min(33.4, medianDt)).toFixed(2));
}

/**
 * 两阶段轻量帧率探针核心逻辑（纯函数可单测）：
 * 1) 第一阶段以 1/60s 步长采样 8 步（跨度 ~116.7ms）：
 *    - 30fps 视频仅得 ~4 个唯一展示帧（< 6），8 步即快速判定并退回 30fps；
 *    - 50/60/120fps 视频可得 >= 6 个唯一展示帧。
 * 2) 若第一阶段检出 >= 6 个唯一展示帧，追加 7 个半步（+1/120s 偏移）以分辨 60fps 与 120fps。
 */
export async function probeFpsWithSampler(
  startSec: number,
  durationSec: number,
  sampleAt: (timeSec: number) => Promise<number | null>,
): Promise<number> {
  const safeDuration = Math.max(0.2, durationSec);
  const base = Math.max(0.02, Math.min(Math.max(0.02, safeDuration - 0.16), startSec));
  const collected: number[] = [];

  const appendUnique = (mediaTime: number | null) => {
    if (mediaTime === null || !Number.isFinite(mediaTime)) return;
    if (!collected.some((t) => Math.abs(t - mediaTime) <= 0.002)) {
      collected.push(mediaTime);
    }
  };

  // 第一阶段：8 步 × 1/60s（跨度 7/60 ≈ 116.7ms）
  const step60 = 1 / 60;
  for (let i = 0; i < 8; i++) {
    const t = Math.min(safeDuration - 0.01, base + i * step60);
    appendUnique(await sampleAt(t));
  }

  // 若高帧率候选（>= 6 个唯一帧），插采 7 个半步以精确区分 50 / 60 / 120fps
  if (collected.length >= 6) {
    for (let i = 0; i < 7; i++) {
      const t = Math.min(safeDuration - 0.01, base + (i + 0.5) * step60);
      appendUnique(await sampleAt(t));
    }
  }

  collected.sort((a, b) => a - b);
  return detectFpsFromMediaTimes(collected) ?? 30;
}

/**
 * 在未经过 1.0x rVFC 播放观测时，在窗口起点执行两阶段轻量探针判别 30/50/60/120fps。
 */
async function probeVideoFps(video: HTMLVideoElement, startSec: number, durationSec: number): Promise<number> {
  if (typeof video.requestVideoFrameCallback !== 'function') return 30;
  return probeFpsWithSampler(startSec, durationSec, async (t) => {
    const { ready, mediaTime } = await seekPresentationFrame(video, t);
    return ready ? mediaTime : null;
  });
}

function seekVideoTo(video: HTMLVideoElement, timeSec: number): Promise<boolean> {
  const target = Math.max(0, Math.min(video.duration || timeSec, timeSec));
  const ready = () => !video.seeking && video.readyState >= 2 && Math.abs(video.currentTime - target) < 0.003;
  if (ready()) return Promise.resolve(true);
  return new Promise((resolve) => {
    const finish = () => {
      window.clearTimeout(timeout);
      video.removeEventListener('seeked', finish);
      video.removeEventListener('error', finish);
      resolve(ready());
    };
    const timeout = window.setTimeout(finish, 1500);
    video.addEventListener('seeked', finish, { once: true });
    video.addEventListener('error', finish, { once: true });
    if (Math.abs(video.currentTime - target) >= 0.003) video.currentTime = target;
  });
}

// A missing observation must not shorten every flight that crosses the gap.
// Seek samples are quantized at 36 Hz, so two ticks can be a normal 30 fps step.
export function fallbackFrameTimes(times: number[]): number[] {
  if (times.length < 2) return times;
  const gaps = times.slice(1).map((time, i) => time - times[i]);
  const median = [...gaps].sort((a, b) => a - b)[Math.floor(gaps.length / 2)];
  const avg = (times[times.length - 1] - times[0]) / gaps.length;
  const period = [33.367, 16.683, 8.342].find(dt => Math.abs(avg - dt) <= dt * 0.12);
  if (!period || median <= 0) return times;
  const maxNormal = Math.ceil(period / (median + 1)) * median + 2;
  if (gaps.some(gap => gap <= 0 || gap > maxNormal)) return times;
  return times.map((_, i) => Number((times[0] + i * period).toFixed(2)));
}

async function seekPresentationFrame(video: HTMLVideoElement, seconds: number) {
  if (typeof video.requestVideoFrameCallback !== 'function') {
    return { ready: await seekVideoTo(video, seconds), mediaTime: null };
  }
  let frameId = 0;
  let expire: number | undefined;
  const presented = new Promise<number | null>((resolve) => {
    frameId = video.requestVideoFrameCallback((_, metadata) => {
      window.clearTimeout(expire);
      const time = metadata.mediaTime;
      resolve(time <= seconds + 0.005 && time >= seconds - 0.075 ? time : null);
    });
    expire = window.setTimeout(() => {
      video.cancelVideoFrameCallback(frameId);
      resolve(null);
    }, 55);
  });
  const ready = await seekVideoTo(video, seconds);
  const mediaTime = await presented;
  return { ready, mediaTime };
}

function waitVideoReady(video: HTMLVideoElement): Promise<boolean> {
  return new Promise((resolve) => {
    if (video.readyState >= 2 && video.videoWidth > 0) {
      resolve(true);
      return;
    }
    let done = false;
    const finish = (ok: boolean) => {
      if (done) return;
      done = true;
      window.clearTimeout(timer);
      video.removeEventListener('loadeddata', onLoad);
      video.removeEventListener('error', onErr);
      resolve(ok);
    };
    const onLoad = () => finish(video.videoWidth > 0);
    const onErr = () => finish(false);
    const timer = window.setTimeout(() => finish(video.readyState >= 2 && video.videoWidth > 0), 4000);
    video.addEventListener('loadeddata', onLoad, { once: true });
    video.addEventListener('error', onErr, { once: true });
  });
}

export interface SmartAnalyzeParams {
  videoUrl: string;
  durationSec: number;
  collectAll?: boolean;
  searchEntireClip?: boolean;
  windows: ScanWindow[];
  yoloSeedTimesSec?: number[];
  cameraAngle: 'behind_pitcher' | 'behind_catcher';
  discipline: 'pitching' | 'hitting';
  distanceMeters: number;
  checkpoints?: TunnelBoxConfig;
  preferredPitchType: string;
  region?: { x: number; y: number; width: number; height: number } | null;
  releaseEvents?: PoseReleaseEvent[] | null;
  /** 1.0x 播放期间通过 rVFC 测得的原生帧率（未提供时将自动以 8 步微探针探测） */
  observedPlaybackFps?: number | null;
  onScanFrame: (bitmap: ImageBitmap, timestampMs: number, width: number, height: number) => Promise<BallDetection[]>;
  onScanPoseFrame?: (
    bitmap: ImageBitmap,
    timestampMs: number,
    width: number,
    height: number,
    distantPitcher?: boolean,
  ) => Promise<Array<[number, number, number]> | null>;
  isCancelled: () => boolean;
  onProgress?: (msg: string) => void;
}

export interface SmartAnalyzeResult {
  record: Omit<SmartScoutPitchRecord, 'id' | 'pitchNumber' | 'timestamp'>;
  /** 球体出手时刻（秒），用于在播完后自动聚焦有球段落并同步视频逐帧回放 */
  releaseSec: number;
  catchSec: number;
  source: 'yolo' | 'temporal';
}

/**
 * Zero-frame-drop post-playback window analyzer for uploaded videos.
 * Plays smoothly at 1.0x first, then scans ONLY the focused ~1.8s pitch window(s)
 * via a hidden detached <video> using (1) Zero-Drop YOLO and (2) Crisp 440px TemporalBallistic.
 */
export async function analyzeUploadedPitchWindows(
  params: SmartAnalyzeParams,
  ballObservations = new Map<number, BallDetection[]>(),
): Promise<SmartAnalyzeResult[]> {
  await initBloodCore();
  const {
    videoUrl,
    durationSec,
    collectAll = false,
    searchEntireClip = false,
    windows: initialWindows,
    yoloSeedTimesSec = [],
    cameraAngle,
    discipline,
    distanceMeters,
    checkpoints,
    preferredPitchType,
    region,
    releaseEvents,
    onScanFrame,
    onScanPoseFrame,
    isCancelled,
    onProgress,
  } = params;

  if (initialWindows.length === 0 && !(durationSec > 0.4)) return [];

  const hidden = document.createElement('video');
  hidden.muted = true;
  hidden.playsInline = true;
  hidden.preload = 'auto';
  hidden.src = videoUrl;

  try {
    const ready = await waitVideoReady(hidden);
    if (!ready || isCancelled()) return [];

    const origW = hidden.videoWidth;
    const origH = hidden.videoHeight;
    const workCanvas = document.createElement('canvas');

    // Deterministic window selection (100% immune to 1.0x CPU jitter so identical videos ALWAYS produce identical speed!):
    // - Short clips (<= 4.5s): always scan the exact fixed full clip [0, dur - 0.04].
    // - Long clips (> 4.5s): deterministic 0.5s coarse steady-activity probe with 0.1s-quantized window bounds.
    const quantizeWin = (w: ScanWindow): ScanWindow => {
      const s = Math.max(0, Math.floor(w.startSec * 10) / 10 - 0.3);
      const e = Math.min(Math.max(s + 0.4, durationSec - 0.04), Math.ceil(w.endSec * 10) / 10);
      return { startSec: s, endSec: e, preferYolo: w.preferYolo };
    };
    let windows: ScanWindow[];
    if (durationSec <= 4.5) {
      windows = [{ startSec: 0, endSec: Math.max(0.4, durationSec - 0.04), preferYolo: true }];
    } else {
      windows = initialWindows.map(quantizeWin);
      const pScale = Math.min(1, 120 / Math.max(1, Math.min(origW, origH)));
      const cpw = Math.max(48, Math.round(origW * pScale));
      const cph = Math.max(48, Math.round(origH * pScale));
      workCanvas.width = cpw;
      workCanvas.height = cph;
      const pCtx = workCanvas.getContext('2d', { willReadFrequently: true });
      if (pCtx) {
        const probed: ActivitySample[] = [];
        const durCap = Math.min(durationSec, 60);
        const readSmallGray = (): Uint8Array => {
          pCtx.drawImage(hidden, 0, 0, cpw, cph);
          const rgba = pCtx.getImageData(0, 0, cpw, cph).data;
          const g = new Uint8Array(cpw * cph);
          for (let p = 0, j = 0; p < g.length; p++, j += 4) {
            g[p] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
          }
          return g;
        };
        const yMin = Math.floor(cph * 0.14);
        const yMax = Math.ceil(cph * 0.78);
        const bxMargin = Math.max(4, Math.floor(cpw * 0.12));
        const byMargin = Math.max(4, Math.floor(cph * 0.12));
        for (let t = 0.4; t <= durCap - 0.35; t += 0.5) {
          if (isCancelled()) return [];
          try {
            if (!(await seekVideoTo(hidden, t))) continue;
            const g1 = readSmallGray();
            if (!(await seekVideoTo(hidden, Math.min(durCap - 0.05, t + 0.036)))) continue;
            const g2 = readSmallGray();
            let total = 0, highDiff = 0, changed = 0, active = 0;
            let borderTotal = 0, borderChanged = 0;
            for (let y = 0; y < cph; y += 2) {
              const row = y * cpw;
              const inField = y >= yMin && y < yMax;
              const onBorderY = y < byMargin || y >= cph - byMargin;
              for (let x = 0; x < cpw; x += 2) {
                const idx = row + x;
                const d = Math.abs(g2[idx] - g1[idx]);
                total++;
                if (d > 4) highDiff++;
                if (d >= 14) changed++;
                if (inField && d >= 18) active++;
                if (onBorderY || x < bxMargin || x >= cpw - bxMargin) {
                  borderTotal++;
                  if (d >= 14) borderChanged++;
                }
              }
            }
            const blood = getBloodCore();
            const borderSteady = blood
              ? blood.isBorderSteady(g1, g2, cpw, cph, 0.10)
              : borderTotal === 0 || borderChanged / borderTotal <= 0.10;
            const isSteady = total > 0 && highDiff / total <= 0.5 && changed / total <= 0.14 && borderSteady;
            probed.push({ timeSec: t, energy: isSteady ? active / Math.max(1, total) : 0 });
          } catch {
            // ignore transient frame error
          }
        }
        // Pass [] (not jittery 1.0x yoloSeedTimesSec) so long-clip windows are 100% deterministic across runs
        const detWins = pickPitchScanWindows(durationSec, probed, []).map((win) => ({
          ...quantizeWin(win), preferYolo: true,
        }));
        if (detWins.length > 0) windows = detWins;
      }
    }

    // 轻量 FPS 探测（优先采用 1.0x 播放期 rVFC 实测帧率，否则执行 8 次微步探针）
    const detectedFps =
      params.observedPlaybackFps && params.observedPlaybackFps > 0
        ? params.observedPlaybackFps
        : await probeVideoFps(hidden, windows[0]?.startSec ?? 0.05, durationSec);
    if (isCancelled()) return [];
    const yoloHz = Math.min(120, Math.max(30, detectedFps));
    const stepSec = 1 / yoloHz;
    const temporalHz = Math.min(120, Math.max(36, Math.round(detectedFps * 1.15)));
    const temporalStepSec = 1 / temporalHz;
    const catcherTemporalFirst = cameraAngle === 'behind_catcher' && !checkpoints;
    if (collectAll || searchEntireClip) {
      windows = [];
      // Consecutive windows overlap by more than the maximum accepted flight time.
      for (let startSec = 0; startSec < durationSec - 0.32; startSec += 1.8) {
        windows.push({ startSec, endSec: Math.min(durationSec - 0.04, startSec + 3.2), preferYolo: !catcherTemporalFirst });
      }
    }
    const results: SmartAnalyzeResult[] = [];
    const remember = (candidate: SmartAnalyzeResult) => {
      const releaseTime = (result: SmartAnalyzeResult) => result.record.measurement?.releaseTimestampMs ??
        result.catchSec * 1000 - (result.record.measurement?.flightTimeMs ?? 0);
      const index = results.findIndex((existing) =>
        Math.abs(existing.catchSec - candidate.catchSec) < 1.05 ||
        Math.abs(releaseTime(existing) - releaseTime(candidate)) < 1050,
      );
      if (index < 0) {
        results.push(candidate);
        return;
      }
      const existing = results[index];
      const candidateCount = candidate.record.measurement?.detectionCount ?? 0;
      const existingCount = existing.record.measurement?.detectionCount ?? 0;
      if ((candidate.source === 'yolo' && existing.source !== 'yolo') ||
          (candidate.source === existing.source && candidateCount > existingCount)) results[index] = candidate;
    };
    const yoloWindows = new Set<ScanWindow>();

    const hasPlausibleCatch = async (record: SmartAnalyzeResult['record'], catchSec: number, verifyGlove = false) => {
      if (checkpoints) return true;
      if (!onScanPoseFrame) return !verifyGlove;
      const x = record.ribbonPath.endX * origW;
      const y = record.ribbonPath.endY * origH;
      const catchOffsets = cameraAngle === 'behind_catcher' || verifyGlove
        ? [0, -stepSec, -2 * stepSec, -3 * stepSec, stepSec] : [0];
      for (const delta of catchOffsets) {
        const time = Math.max(0, Math.min(durationSec - 0.04, catchSec + delta));
        if (!(await seekVideoTo(hidden, time))) continue;
        if (isCancelled()) return false;
        try {
          const bitmap = await createImageBitmap(hidden);
          const pose = await onScanPoseFrame(bitmap, Math.round(time * 1000), origW, origH);
          if (cameraAngle === 'behind_catcher') {
            if (isNearCatcherGlove(pose, x, y, origH)) return true;
          } else {
            if (!verifyGlove) return !isForegroundPitcherEndpoint(pose, x, y, origH);
            if (!isOutsideForegroundPlayer(pose, x, y)) continue;
            const side = Math.max(1, Math.round(Math.min(origW, origH) * 0.24));
            const left = Math.max(0, Math.min(origW - side, Math.round(x - side / 2)));
            const top = Math.max(0, Math.min(origH - side, Math.round(y - side / 2)));
            const crop = await createImageBitmap(hidden, left, top, side, side);
            const catcher = await onScanPoseFrame(crop, Math.round(time * 1000), side, side);
            if (isNearCatcherGlove(catcher, x - left, y - top, side)) return true;
          }
        } catch {
          // The other reception frames can still show the glove.
        }
      }
      // 不強求一定要用骨架偵測到遠處蹲捕手或球網的手腕，只要端點不落在前景投手身體上即可放行
      return !verifyGlove;
    };

    const scanBallFrame = async (tSec: number): Promise<BallDetection[]> => {
      const tsMs = Math.round(tSec * 1000);
      const cached = ballObservations.get(tsMs);
      if (cached) return cached;
      if (isCancelled() || !(await seekVideoTo(hidden, tSec)) || isCancelled()) return [];

      let bmp: ImageBitmap;
      try {
        if (region) {
          const cw = Math.max(1, Math.round(region.width * origW));
          const ch = Math.max(1, Math.round(region.height * origH));
          if (workCanvas.width !== cw) workCanvas.width = cw;
          if (workCanvas.height !== ch) workCanvas.height = ch;
          const c2 = workCanvas.getContext('2d');
          if (!c2) return [];
          c2.drawImage(hidden, region.x * origW, region.y * origH, region.width * origW, region.height * origH, 0, 0, cw, ch);
          bmp = await createImageBitmap(workCanvas);
        } else {
          bmp = await createImageBitmap(hidden);
        }
      } catch {
        workCanvas.width = origW;
        workCanvas.height = origH;
        const c2 = workCanvas.getContext('2d');
        if (!c2) return [];
        c2.drawImage(hidden, 0, 0, origW, origH);
        bmp = await createImageBitmap(workCanvas);
      }

      const detections = await onScanFrame(bmp, tsMs, region ? bmp.width : origW, region ? bmp.height : origH);
      if (isCancelled()) return [];
      const mapped = detections.map((det) => region
        ? { ...det, x: region.x * origW + det.x, y: region.y * origH + det.y } : det
      ).filter((det) => isFlightCorridorBall(det, origW, origH, Boolean(region)));
      ballObservations.set(tsMs, mapped);
      if (ballObservations.size > 900) {
        const oldest = ballObservations.keys().next().value;
        if (oldest !== undefined) ballObservations.delete(oldest);
      }
      return mapped;
    };

    const linkCandidates = (candidatesByFrame: BallDetection[][], staticBins: Set<number>) => {
      // Follow the closest predicted candidate, while removing repeated fixed lights from all frames.
      // Keep separated bursts so a false first burst cannot lock out the actual pitch later in a window.
      const track: BallDetection[] = [];
      for (const frame of candidatesByFrame) {
        const candidates = frame.filter((det) => !staticBins.has(spatialBin(det)));
        const [best] = candidates;
        if (!best) continue;
        const prev = track[track.length - 1];
        const before = track[track.length - 2];
        const gap = best.timestampMs - (prev?.timestampMs ?? -Infinity);
        if (!prev || gap > MAX_PITCH_SAMPLE_GAP_MS) {
          if (best.confidence >= 0.22) track.push(best);
          continue;
        }

        const dt = before ? prev.timestampMs - before.timestampMs : 0;
        const factor = before && dt > 0 && dt <= MAX_PITCH_SAMPLE_GAP_MS ? gap / dt : 0;
        const x = prev.x + (prev.x - (before?.x ?? prev.x)) * factor;
        const y = prev.y + (prev.y - (before?.y ?? prev.y)) * factor;
        const closest = candidates.map((det) => ({ det, error: Math.hypot(det.x - x, det.y - y) }))
          .filter(({ det, error }) => error <= Math.max(46, origW * 0.14) &&
            Math.hypot(det.x - prev.x, det.y - prev.y) <= origW * 0.22)
          .sort((lhs, rhs) => lhs.error - rhs.error)[0];
        if (closest) track.push(closest.det);
      }
      return track;
    };

    const buildYoloPitch = (track: BallDetection[]) => track.length < 5
      ? null
      : computeRealPitchFromDetections({
          detections: track,
          videoWidth: origW,
          videoHeight: origH,
          cameraAngle,
          discipline,
          distanceMeters,
          checkpoints,
          preferredPitchType,
          videoUrl,
          isFinalized: true,
        });

    // Pass 1: scan the candidate windows at 30 Hz (both behind_pitcher and behind_catcher).
    for (const win of windows) {
      if (!win.preferYolo) continue;
      if (isCancelled()) return [];
      onProgress?.('AI 精準鎖定球路中…');
      const nSteps = Math.max(1, Math.floor((win.endSec - win.startSec) / stepSec));
      const candidatesByFrame: BallDetection[][] = [];
      for (let i = 0; i <= nSteps; i++) {
        if (isCancelled()) return [];
        candidatesByFrame.push(await scanBallFrame(Math.min(win.endSec, win.startSec + i * stepSec)));
      }

      const staticBins = persistentBackgroundBins(candidatesByFrame);
      let track = linkCandidates(candidatesByFrame, staticBins);
      let record = buildYoloPitch(track);
      const catchMs = record?.measurement?.catchTimestampMs;
      const endpoint = track.find((sample) => sample.timestampMs === catchMs);
      if (endpoint && !checkpoints && durationSec <= 12 && win.startSec >= 0.45) {
        const bin = spatialBin(endpoint);
        const terminal = candidatesByFrame.flatMap((frame) => {
          const match = frame.find((candidate) => spatialBin(candidate) === bin);
          return match && match.timestampMs >= endpoint.timestampMs ? [[match]] : [];
        });
        // A stationary feature can disappear during the delivery. When a candidate
        // stops at a stable location, audit the portion omitted by the activity scan.
        if (terminal.length >= 3 && hasStableAppearance(terminal.map(([point]) => point))) {
          const observations = new Map(terminal.map((frame) => [frame[0].timestampMs, frame]));
          for (let time = 0; time < win.startSec; time += 2 * stepSec) {
            if (isCancelled()) return [];
            const match = (await scanBallFrame(time)).find((point) => spatialBin(point) === bin);
            if (!match) continue;
            observations.set(match.timestampMs, [match]);
            for (const delta of [-stepSec, stepSec]) {
              const neighbor = time + delta;
              if (neighbor < 0 || neighbor >= win.startSec) continue;
              const other = (await scanBallFrame(neighbor)).find((point) => spatialBin(point) === bin);
              if (other) observations.set(other.timestampMs, [other]);
            }
            const ordered = [...observations.values()].sort((a, b) => a[0].timestampMs - b[0].timestampMs);
            if (persistentBackgroundBins(ordered).has(bin)) {
              staticBins.add(bin);
              track = linkCandidates(candidatesByFrame, staticBins);
              record = buildYoloPitch(track);
              break;
            }
          }
        }
      }
      if (record) {
        const catchSec = (record.measurement?.catchTimestampMs ?? track[track.length - 1].timestampMs) / 1000;
        const releaseSec = Math.max(
          0,
          (record.measurement?.releaseTimestampMs ?? track[0].timestampMs) / 1000,
        );
        if (!(await hasPlausibleCatch(record, catchSec)) || isCancelled()) continue;
        const candidate = { record, releaseSec: Math.min(releaseSec, catchSec), catchSec, source: 'yolo' as const };
        if (!collectAll) return [candidate];
        remember(candidate);
        yoloWindows.add(win);
      }
    }

    // Pass 2: Crisp 540px Zero-Drop Pose + 3-Frame Temporal Ballistic Scan (exact 1:1 resolution parity with Desktop Studio!)
    const tScale = Math.min(1, 540 / Math.max(1, Math.min(origW, origH)));
    const pw = Math.max(64, Math.round(origW * tScale));
    const ph = Math.max(64, Math.round(origH * tScale));
    workCanvas.width = pw;
    workCanvas.height = ph;
    const tCtx = workCanvas.getContext('2d', { willReadFrequently: true });
    if (!tCtx) return [];

    // Fast duplicate-frame check (prevents VFR/fractional-fps seek duplicates from zeroing 3-frame temporal diffs!)
    const isDuplicateGray = (a: Uint8Array, b: Uint8Array): boolean => {
      const len = a.length;
      if (len !== b.length || len === 0) return false;
      const stride = Math.max(1, Math.floor(len / 400));
      let sum = 0;
      let cnt = 0;
      for (let idx = 0; idx < len; idx += stride) {
        sum += Math.abs(a[idx] - b[idx]);
        cnt++;
      }
      return cnt > 0 && sum / cnt < 0.35;
    };

    // 依據偵測到的原生 FPS 自適應無掉幀採樣步長（30fps 維持 36Hz；60/120fps 提升至 69–120Hz）

    for (const win of windows) {
      if (isCancelled()) return [];
      if (yoloWindows.has(win)) continue;
      onProgress?.('AI 軌跡彈道追蹤中…');

      const nSteps = Math.max(1, Math.floor((win.endSec - win.startSec) / temporalStepSec));
      const motionFrames: MotionFrame[] = [];
      const presentationTimes: Array<number | null> = [];
      const pitcherPoses: { frameIndex: number; pose: PoseKeypoints | null }[] = [];
      const localPoseGate = new PitcherPoseGate();
      let catcherPose: PoseKeypoints | null = null;
      const moundColumns = [0.37, 0.57, 0.17];
      let moundLeft = moundColumns[0];
      let previousMediaTime = -Infinity;

      for (let i = 0; i <= nSteps; i++) {
        if (isCancelled()) return [];
        const tSec = Math.min(win.endSec, win.startSec + i * temporalStepSec);
        const frame = await seekPresentationFrame(hidden, tSec);
        if (!frame.ready) continue;
        if (isCancelled()) return [];
        const tsMs = Math.round(tSec * 1000);
        try {
          tCtx.drawImage(hidden, 0, 0, pw, ph);
          const rgba = tCtx.getImageData(0, 0, pw, ph).data;
          const gray = new Uint8Array(pw * ph);
          for (let p = 0, j = 0; p < gray.length; p++, j += 4) {
            gray[p] = (rgba[j] * 77 + rgba[j + 1] * 150 + rgba[j + 2] * 29) >> 8;
          }
          // Skip VFR duplicate decoded frames so 3-frame temporal diff never collapses to 0!
          if (motionFrames.length > 0 && isDuplicateGray(gray, motionFrames[motionFrames.length - 1].gray)) {
            continue;
          }
          const sampleCatcher = catcherTemporalFirst && motionFrames.length % 2 === 0;
          const sampleDistantPitcher = catcherTemporalFirst && !sampleCatcher;
          const samplePitcher = (!region && cameraAngle === 'behind_pitcher') || sampleDistantPitcher;
          if (onScanPoseFrame && (samplePitcher || sampleCatcher)) {
            try {
              let kp: PoseKeypoints | null;
              if (sampleDistantPitcher) {
                const y = Math.round(ph * 0.12);
                const width = Math.max(1, Math.round(pw * 0.268));
                const height = Math.max(1, Math.round(ph * 0.43));
                kp = null;
                // Reuse the last tile with a distant pitcher. Off-center cameras
                // can put the mound outside the central crop.
                for (const left of [moundLeft, ...moundColumns.filter((column) => column !== moundLeft)]) {
                  if (isCancelled()) return [];
                  const x = Math.round(pw * left);
                  const bitmap = await createImageBitmap(workCanvas, x, y, width, height);
                  const cropped = await onScanPoseFrame(bitmap, tsMs, width, height);
                  const mapped = cropped?.map(([px, py, confidence]) =>
                    [(px + x) * origW / pw, (py + y) * origH / ph, confidence] as const,
                  ) ?? null;
                  if (isDistantPitcherPose(mapped, catcherPose, origH)) {
                    kp = mapped;
                    moundLeft = left;
                    break;
                  }
                }
                if (!isDistantPitcherPose(kp, catcherPose, origH) && !isCancelled()) {
                  const fullFrame = await createImageBitmap(workCanvas);
                  kp = await onScanPoseFrame(fullFrame, tsMs, origW, origH, true);
                }
                if (!isDistantPitcherPose(kp, catcherPose, origH)) kp = null;
              } else {
                const bitmap = await createImageBitmap(workCanvas);
                kp = await onScanPoseFrame(bitmap, tsMs, origW, origH);
              }
              if (isCancelled()) return [];
              if (samplePitcher) {
                localPoseGate.ingest(kp, tsMs);
                pitcherPoses.push({ frameIndex: motionFrames.length, pose: kp });
              }
              if (sampleCatcher) catcherPose = kp;
            } catch {
              if (sampleCatcher) catcherPose = null;
              if (samplePitcher) pitcherPoses.push({ frameIndex: motionFrames.length, pose: null });
            }
          }
          const excl = !region ? localPoseGate.getLatestExclusion(tsMs) : null;
          motionFrames.push({ timestampMs: tsMs, gray, exclusion: excl, catcherPose });
          const mediaTime = frame.mediaTime !== null && frame.mediaTime > previousMediaTime ? frame.mediaTime : null;
          presentationTimes.push(mediaTime);
          if (mediaTime !== null) previousMediaTime = mediaTime;
        } catch {
          // ignore frame
        }
      }

      // Keep presentation timestamps when the browser exposes most decoded frame times.
      // Interpolate isolated missing callbacks between observed frames and keep the seek phase otherwise.
      const anchors = presentationTimes.flatMap((time, index) => time === null ? [] : [{ index, ms: time * 1000 }]);
      if (anchors.length >= 6 && anchors.length >= motionFrames.length * 0.7) {
        const seekTimes = motionFrames.map((frame) => frame.timestampMs);
        let next = 0;
        for (let index = 0; index < motionFrames.length; index++) {
          while (next < anchors.length - 1 && anchors[next].index < index) next++;
          const after = anchors[next];
          const before = anchors[Math.max(0, next - 1)];
          const time = presentationTimes[index];
          if (time !== null) {
            motionFrames[index].timestampMs = time * 1000;
          } else if (before.index < index && index < after.index) {
            const t = (index - before.index) / (after.index - before.index);
            motionFrames[index].timestampMs = before.ms + (after.ms - before.ms) * t;
          } else {
            const anchor = index < after.index ? after : anchors[anchors.length - 1];
            const shift = anchor.ms - seekTimes[anchor.index];
            motionFrames[index].timestampMs += shift;
          }
        }
      } else if (motionFrames.length >= 6) {
        const times = fallbackFrameTimes(motionFrames.map(f => f.timestampMs));
        motionFrames.forEach((frame, i) => { frame.timestampMs = times[i]; });
      }

      // Use the decoded clock for both camera angles. Neither the wrist velocity
      // nor the ball-flight search window should depend on the seek schedule.
      const gestureGate = new PitcherPoseGate();
      for (const { frameIndex, pose } of pitcherPoses) {
        gestureGate.ingest(pose, motionFrames[frameIndex].timestampMs);
      }
      const localDom = gestureGate.getDominantReleases();
      const winReleases =
        localDom.length > 0
          ? localDom
          : (releaseEvents ?? []).filter(
              (r) => r.releaseMs >= win.startSec * 1000 - 200 && r.releaseMs <= win.endSec * 1000 + 200,
            );
      if (catcherTemporalFirst && winReleases.length === 0) {
        console.info(`[SmartScout] win=[${win.startSec.toFixed(2)}..${win.endSec.toFixed(2)}s] no distant pitcher release, falling back to unguided ballistic scan`);
      }
      let alternativeTracks: BallDetection[][] = [];
      let dets = extractFlyingBallTrackFromFrames(
        motionFrames, pw, ph, origW, origH, region,
        winReleases.length > 0 ? winReleases : null, cameraAngle, undefined, undefined,
        (tracks) => { alternativeTracks = tracks; },
      );
      // Soft-pose fallback: if a slightly shifted pose peak blinded the release window, retry with body/pants exclusion only!
      if (dets.length < 6 && winReleases.length > 0) {
        dets = extractFlyingBallTrackFromFrames(
          motionFrames, pw, ph, origW, origH, region, null, cameraAngle, undefined, undefined,
          (tracks) => { alternativeTracks = tracks; },
        );
      }

      console.info(
        `[SmartScout] win=[${win.startSec.toFixed(2)}..${win.endSec.toFixed(2)}s] uniqueFrames=${motionFrames.length} releases=${localDom.map((r) => `${Math.round(r.releaseMs)}ms(${r.score.toFixed(1)})`).join(',')} dets=${dets.length}`,
      );

      const analyzeTemporalTrack = async (track: BallDetection[]): Promise<SmartAnalyzeResult | undefined> => {
        if (track.length < 6) return;
        const rawSpanMs = track[track.length - 1].timestampMs - track[0].timestampMs;
        const halfPadMs = computeTemporalHalfFramePadMs(track);
        const alignedDets =
          rawSpanMs >= 335 && rawSpanMs < 395
            ? track.map((d, idx) =>
                idx === 0
                  ? { ...d, timestampMs: d.timestampMs - halfPadMs }
                  : idx === track.length - 1
                    ? { ...d, timestampMs: d.timestampMs + halfPadMs }
                    : d,
              )
            : track;
        const record = computeRealPitchFromDetections({
          detections: alignedDets,
          videoWidth: origW,
          videoHeight: origH,
          cameraAngle,
          discipline,
          distanceMeters,
          checkpoints,
          preferredPitchType,
          videoUrl,
          isFinalized: true,
          adjustForSparseDetections: false,
        });
        if (!record) return;
        if (catcherTemporalFirst && winReleases.length > 0) {
          const releaseIndex = alignedDets.findIndex((sample) =>
            sample.timestampMs === record.measurement?.releaseTimestampMs);
          const releaseMs = track[Math.max(0, releaseIndex)].timestampMs;
          const x = record.ribbonPath.startX * origW;
          const y = record.ribbonPath.startY * origH;
          if (!matchesDistantPitcherRelease(winReleases, releaseMs, x, y, Math.min(origW, origH)) && track.length < 9) return;
        }
        const stopMs = record.measurement?.catchTimestampMs ?? track[track.length - 1].timestampMs;
        const startMs = record.measurement?.releaseTimestampMs ?? track[0].timestampMs;
        const catchIndex = catcherTemporalFirst ? alignedDets.findIndex((sample) => sample.timestampMs === stopMs) : -1;
        const catchSec = stopMs / 1000;
        const releaseSec = Math.max(0, Math.min(catchSec, startMs / 1000));
        const observationSec = catchIndex >= 0 ? track[catchIndex].timestampMs / 1000 : catchSec;
        if (!(await hasPlausibleCatch(record, observationSec, false)) || isCancelled()) return;
        return { record, releaseSec, catchSec, source: 'temporal' };
      };

      let candidate = await analyzeTemporalTrack(dets);
      if (!candidate) {
        for (const track of alternativeTracks.slice(0, 5)) {
          if (isCancelled()) return [];
          candidate = await analyzeTemporalTrack(track);
          if (candidate) break;
        }
      }
      if (!candidate && cameraAngle === 'behind_pitcher' && !checkpoints && (region || winReleases.length > 0)) {
        const focusedFrames = motionFrames.map((frame) => ({ ...frame, exclusion: null }));
        // 弯腰/近景出手时前几帧可能擦过投手躯干遮罩：先在出手窗口内补扫 31.25ms 无遮罩高速通道（救回 act_16 等）
        if (!region && winReleases.length > 0) {
          let fastUnmaskedAlts: BallDetection[][] = [];
          const fastTrack = extractFlyingBallTrackFromFrames(
            focusedFrames, pw, ph, origW, origH, null, winReleases, cameraAngle, undefined, 31.25,
            (tracks) => { fastUnmaskedAlts = tracks; },
          );
          for (const proposal of [fastTrack, ...fastUnmaskedAlts.slice(0, 3)]) {
            if (isCancelled()) return [];
            const trial = await analyzeTemporalTrack(proposal);
            if (trial && (trial.record.measurement?.detectionCount ?? 0) >
                         (candidate?.record.measurement?.detectionCount ?? 0)) {
              candidate = trial;
            }
          }
        }
        if (!candidate) {
          const corridors = region ? [region] : [0.02, 0.2, 0.38, 0.56, 0.78].map((x) => ({
            x, width: Math.min(0.22, 0.98 - x), y: 0.08, height: 0.7,
          }));
          // A low-arm delivery can pass through the foreground pose box during fingertip release.
          // The narrow search retains release timing and checks the end against the pitcher pose again.
          for (const corridor of corridors) {
            if (isCancelled()) return [];
            let focusedAlternatives: BallDetection[][] = [];
            const track = extractFlyingBallTrackFromFrames(
              focusedFrames, pw, ph, origW, origH, corridor, winReleases, cameraAngle, undefined, 66.7,
              (tracks) => { focusedAlternatives = tracks; },
            );
            let trial: SmartAnalyzeResult | undefined;
            for (const proposal of [track, ...focusedAlternatives.slice(0, 3)]) {
              if (isCancelled()) return [];
              trial = await analyzeTemporalTrack(proposal);
              if (trial) break;
            }
            if (trial && (trial.record.measurement?.detectionCount ?? 0) >
                         (candidate?.record.measurement?.detectionCount ?? 0)) candidate = trial;
          }
        }
      }
      if (candidate) {
        if (!collectAll) return [candidate];
        remember(candidate);
      }
    }

    if (!searchEntireClip && !collectAll && durationSec > 4.5 && !isCancelled()) {
      hidden.pause();
      hidden.removeAttribute('src');
      hidden.load();
      return await analyzeUploadedPitchWindows({ ...params, searchEntireClip: true }, ballObservations);
    }
    return results.sort((a, b) => a.catchSec - b.catchSec);
  } finally {
    hidden.pause();
    hidden.removeAttribute('src');
    hidden.load();
  }
}
