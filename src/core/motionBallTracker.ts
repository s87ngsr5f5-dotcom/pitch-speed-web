import { BallDetection } from '../types';
import { equivalentBallDiameter } from './ballFilter';
import { getBloodCore } from './bloodCoreBridge';
import { isNearCatcherGlove, matchesDistantPitcherRelease, PitcherExclusionSnapshot, PoseKeypoints, PoseReleaseEvent } from './pitcherPoseGate';

export interface MotionFrame {
  timestampMs: number;
  gray: Uint8Array;
  /** Optional pitcher torso/pants & hand snapshot in ORIGINAL video pixel coordinates */
  exclusion?: PitcherExclusionSnapshot | null;
  catcherPose?: PoseKeypoints | null;
}

interface CandidateBlob {
  x: number;
  y: number;
  w: number;
  h: number;
  area: number;
  brightness: number;
  polarity: 1 | -1;
}

interface TrackNode {
  frameIdx: number;
  timestampMs: number;
  blob: CandidateBlob;
}

/** 3x3 linear solver for quadratic least squares a*u^2 + b*u + c */
function fitQuadraticResidual(nodes: TrackNode[]): { meanErr: number; maxErr: number; ayCurv: number } {
  const n = nodes.length;
  if (n < 4) return { meanErr: 999, maxErr: 999, ayCurv: 0 };
  const blood = getBloodCore();
  if (blood) {
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    const ts = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = nodes[i].blob.x;
      ys[i] = nodes[i].blob.y;
      ts[i] = nodes[i].timestampMs;
    }
    return blood.fitQuadraticResidual(xs, ys, ts);
  }
  const t0 = nodes[0].timestampMs;
  const span = Math.max(1, nodes[n - 1].timestampMs - t0);

  // Normal equations A^T A (3x3 symmetric)
  let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
  let bx0 = 0, bx1 = 0, bx2 = 0;
  let by0 = 0, by1 = 0, by2 = 0;

  for (let i = 0; i < n; i++) {
    const u = (nodes[i].timestampMs - t0) / span;
    const u2 = u * u;
    s0 += 1;
    s1 += u;
    s2 += u2;
    s3 += u2 * u;
    s4 += u2 * u2;
    const x = nodes[i].blob.x;
    const y = nodes[i].blob.y;
    bx0 += x; bx1 += u * x; bx2 += u2 * x;
    by0 += y; by1 += u * y; by2 += u2 * y;
  }

  const solve3 = (rhs0: number, rhs1: number, rhs2: number): [number, number, number] | null => {
    const m = [
      [s4, s3, s2, rhs2],
      [s3, s2, s1, rhs1],
      [s2, s1, s0, rhs0],
    ];
    for (let col = 0; col < 3; col++) {
      let pivot = col;
      for (let r = col + 1; r < 3; r++) {
        if (Math.abs(m[r][col]) > Math.abs(m[pivot][col])) pivot = r;
      }
      if (Math.abs(m[pivot][col]) < 1e-10) return null;
      if (pivot !== col) {
        const tmp = m[col];
        m[col] = m[pivot];
        m[pivot] = tmp;
      }
      const div = m[col][col];
      for (let c = col; c < 4; c++) m[col][c] /= div;
      for (let r = 0; r < 3; r++) {
        if (r === col) continue;
        const f = m[r][col];
        for (let c = col; c < 4; c++) m[r][c] -= f * m[col][c];
      }
    }
    return [m[0][3], m[1][3], m[2][3]];
  };

  const cx = solve3(bx0, bx1, bx2);
  const cy = solve3(by0, by1, by2);
  if (!cx || !cy) return { meanErr: 999, maxErr: 999, ayCurv: 0 };

  let sumErr = 0;
  let maxErr = 0;
  for (let i = 0; i < n; i++) {
    const u = (nodes[i].timestampMs - t0) / span;
    const px = cx[0] * u * u + cx[1] * u + cx[2];
    const py = cy[0] * u * u + cy[1] * u + cy[2];
    const e = Math.hypot(px - nodes[i].blob.x, py - nodes[i].blob.y);
    sumErr += e;
    if (e > maxErr) maxErr = e;
  }
  return { meanErr: sumErr / n, maxErr, ayCurv: cy[0] };
}

/** Fast strided camera-pan / camera-shake rejection (identical to Desktop temporal_ball_tracker.py). */
function isCameraSteady(
  prev: Uint8Array,
  curr: Uint8Array,
  next: Uint8Array,
  procWidth: number,
  procHeight: number,
  relaxedCameraMotion = false,
): boolean {
  const blood = getBloodCore();
  if (blood) {
    return blood.isCameraSteady(prev, curr, next, procWidth, procHeight, relaxedCameraMotion);
  }
  const stepX = 4;
  const stepY = 4;
  let total = 0;
  let changedPrev = 0;
  let changedNext = 0;
  let highDiffCount = 0;

  for (let y = 0; y < procHeight; y += stepY) {
    const row = y * procWidth;
    for (let x = 0; x < procWidth; x += stepX) {
      const idx = row + x;
      const dp = Math.abs(curr[idx] - prev[idx]);
      const dn = Math.abs(curr[idx] - next[idx]);
      total++;
      if (dp >= 14) changedPrev++;
      if (dn >= 14) changedNext++;
      if (dp > 4) highDiffCount++;
    }
  }
  if (total === 0) return false;
  // 严格模式维持 MAD<=4 (>50%) & changed<=14%；仅当无轨迹回退至轻度手持微晃模式时放宽至 54% / 28% 并配合更高差分对比度
  const maxHighDiff = relaxedCameraMotion ? 0.54 : 0.5;
  const maxChanged = relaxedCameraMotion ? 0.28 : 0.14;
  if (highDiffCount / total > maxHighDiff) return false;
  if (changedPrev / total > maxChanged || changedNext / total > maxChanged) return false;
  return true;
}

/** A ball approaching a fixed camera grows, or moves faster across the image as it closes in. */
export function hasApproachingPerspective(
  track: readonly { x: number; y: number; timestampMs: number; size: number }[],
): boolean {
  if (track.length < 6) return false;
  const blood = getBloodCore();
  if (blood) {
    const n = track.length;
    const xs = new Float64Array(n);
    const ys = new Float64Array(n);
    const ts = new Float64Array(n);
    const sizes = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = track[i].x;
      ys[i] = track[i].y;
      ts[i] = track[i].timestampMs;
      sizes[i] = track[i].size;
    }
    return blood.hasApproachingPerspective(xs, ys, ts, sizes);
  }
  const third = Math.floor(track.length / 3);
  const early = track.slice(0, third);
  const middle = track.slice(third, -third);
  const late = track.slice(-third);
  const medianSize = (part: typeof track) => {
    const sizes = part.map(({ size }) => size).sort((a, b) => a - b);
    return sizes[Math.floor(sizes.length / 2)];
  };
  const rate = (part: typeof track) => {
    const a = part[0];
    const b = part[part.length - 1];
    return Math.hypot(b.x - a.x, b.y - a.y) / Math.max(1, b.timestampMs - a.timestampMs);
  };
  const establishedSize = Math.max(medianSize(early), medianSize(middle));
  const endSize = medianSize(late);
  return endSize >= establishedSize * 1.55 ||
    (endSize >= establishedSize * 1.1 && rate(late) >= 1.38 * rate(early));
}

/**
 * Pose-Gated, Camera-Pan-Safe 3-Frame Temporal-Difference Ballistic Ball Tracker
 * (Web PWA parity with Desktop `temporal_ball_tracker.py`).
 *
 * Recovers tiny (2-14px) flying baseballs in unseen outdoor stadiums, portrait IG
 * screen recordings (e.g. wba_shirakawa.mp4), and high-motion-blur fastballs where
 * single-frame 320px YOLO misses the ball — while rejecting camera pans, static UI icons,
 * white baseball pants, and pre-release windup arm raises.
 */
export function extractFlyingBallTrackFromFrames(
  frames: MotionFrame[],
  procWidth: number,
  procHeight: number,
  origWidth: number,
  origHeight: number,
  region?: { x: number; y: number; width: number; height: number } | null,
  releaseEvents?: PoseReleaseEvent[] | null,
  cameraAngle: 'behind_pitcher' | 'behind_catcher' = 'behind_pitcher',
  liveSamples?: BallDetection[],
  differenceIntervalMs = 31.25,
  onAlternatives?: (tracks: BallDetection[][]) => void,
): BallDetection[] {
  const primary = runTemporalBallisticPass(
    frames,
    procWidth,
    procHeight,
    origWidth,
    origHeight,
    region,
    releaseEvents,
    cameraAngle,
    liveSamples,
    differenceIntervalMs,
    differenceIntervalMs > 50,
    onAlternatives,
  );
  if (primary.length >= 6 || differenceIntervalMs > 45) {
    return primary;
  }

  // 多尺度差分步长回退：主步长 (~31.25ms) 因高速长拖影首尾重叠自消而无完整轨道时，
  // 尝试更大差分步长 (~60ms) 重新分离拖影核心
  const fallbackAlts: BallDetection[][] = [];
  const fallback = runTemporalBallisticPass(
    frames,
    procWidth,
    procHeight,
    origWidth,
    origHeight,
    region,
    releaseEvents,
    cameraAngle,
    liveSamples,
    60,
    false,
    onAlternatives ? (tracks) => fallbackAlts.push(...tracks) : undefined,
    false,
  );
  if (fallback.length >= 6) {
    if (onAlternatives && fallbackAlts.length > 0) {
      onAlternatives(fallbackAlts);
    }
    return fallback;
  }

  // 轻度手持微晃/近景大人物挥臂高对比度兜底：仅在严格固定机位两轮均未命中时启用，绝不干扰已命中影片
  const handheldAlts: BallDetection[][] = [];
  const handheld = runTemporalBallisticPass(
    frames,
    procWidth,
    procHeight,
    origWidth,
    origHeight,
    region,
    releaseEvents,
    cameraAngle,
    liveSamples,
    differenceIntervalMs,
    false,
    onAlternatives ? (tracks) => handheldAlts.push(...tracks) : undefined,
    true,
  );
  if (onAlternatives && (fallbackAlts.length > 0 || handheldAlts.length > 0)) {
    onAlternatives([...handheldAlts, ...fallbackAlts]);
  }
  return handheld.length >= 6 ? handheld : fallback;
}

/** 合并同帧同极性沿指定轴（或运动方向）断裂的拖影碎片 */
function mergeCollinearBlobs(
  blobs: CandidateBlob[],
  dirX?: number,
  dirY?: number,
  maxGap = 8,
  maxDim = 48,
  maxShortDim = 18,
): CandidateBlob[] {
  if (blobs.length <= 1) return blobs;
  const hasDir = dirX !== undefined && dirY !== undefined && Math.hypot(dirX, dirY) > 1e-6;
  const dirLen = hasDir ? Math.hypot(dirX!, dirY!) : 1;
  const ux = hasDir ? dirX! / dirLen : 0;
  const uy = hasDir ? dirY! / dirLen : 0;

  const used = new Uint8Array(blobs.length);
  const merged: CandidateBlob[] = [];

  for (let i = 0; i < blobs.length; i++) {
    if (used[i]) continue;
    used[i] = 1;
    let cur = { ...blobs[i] };

    // 迭代吸纳同极性共线近邻碎片
    let grew = true;
    while (grew) {
      grew = false;
      for (let j = 0; j < blobs.length; j++) {
        if (used[j]) continue;
        const other = blobs[j];
        if (other.polarity !== cur.polarity) continue;

        const dx = other.x - cur.x;
        const dy = other.y - cur.y;
        const dist = Math.hypot(dx, dy);
        if (dist > maxGap + Math.max(cur.w, cur.h) + Math.max(other.w, other.h)) continue;

        // 确定切线单位向量：优先使用运动方向，否则使用两碎片质心连线并校验各自边缘间距
        let tx = ux;
        let ty = uy;
        if (!hasDir) {
          if (dist < 1e-6) continue;
          tx = dx / dist;
          ty = dy / dist;
        }
        const perpDev = Math.abs(dx * -ty + dy * tx);
        if (perpDev > 4) continue;

        // 计算沿主轴边界间距（近似投影间隔）
        const curHalfProj = 0.5 * (Math.abs(cur.w * tx) + Math.abs(cur.h * ty));
        const otherHalfProj = 0.5 * (Math.abs(other.w * tx) + Math.abs(other.h * ty));
        const alongDist = Math.abs(dx * tx + dy * ty);
        const edgeGap = alongDist - curHalfProj - otherHalfProj;
        if (edgeGap > maxGap) continue;

        const x0 = Math.min(cur.x - cur.w / 2, other.x - other.w / 2);
        const x1 = Math.max(cur.x + cur.w / 2, other.x + other.w / 2);
        const y0 = Math.min(cur.y - cur.h / 2, other.y - other.h / 2);
        const y1 = Math.max(cur.y + cur.h / 2, other.y + other.h / 2);
        const nw = Math.max(1, x1 - x0);
        const nh = Math.max(1, y1 - y0);
        const nShort = Math.min(nw, nh);
        const nLong = Math.max(nw, nh);
        const nAspect = nLong / Math.max(1, nShort);
        if (nAspect > 5.5 || nShort > maxShortDim || nLong > maxDim) continue;

        const totalArea = cur.area + other.area;
        cur = {
          x: (cur.x * cur.area + other.x * other.area) / totalArea,
          y: (cur.y * cur.area + other.y * other.area) / totalArea,
          w: nw,
          h: nh,
          area: totalArea,
          brightness: (cur.brightness * cur.area + other.brightness * other.area) / totalArea,
          polarity: cur.polarity,
        };
        used[j] = 1;
        grew = true;
      }
    }
    merged.push(cur);
  }
  return merged;
}

function runTemporalBallisticPass(
  frames: MotionFrame[],
  procWidth: number,
  procHeight: number,
  origWidth: number,
  origHeight: number,
  region?: { x: number; y: number; width: number; height: number } | null,
  releaseEvents?: PoseReleaseEvent[] | null,
  cameraAngle: 'behind_pitcher' | 'behind_catcher' = 'behind_pitcher',
  liveSamples?: BallDetection[],
  differenceIntervalMs = 31.25,
  focusedDepthOnly = false,
  onAlternatives?: (tracks: BallDetection[][]) => void,
  relaxedCameraMotion = false,
): BallDetection[] {
  if (frames.length < 7 || procWidth < 32 || procHeight < 32) return [];

  // Estimate FPS & temporal stride (~33ms separation so 60/120fps balls don't self-overlap)
  const dts: number[] = [];
  for (let i = 1; i < Math.min(frames.length, 40); i++) {
    const dt = frames[i].timestampMs - frames[i - 1].timestampMs;
    if (dt > 2 && dt < 200) dts.push(dt);
  }
  dts.sort((a, b) => a - b);
  const medianDt = dts.length > 0 ? dts[Math.floor(dts.length / 2)] : 33.3;
  const estFps = Math.max(15, Math.min(240, 1000 / Math.max(4, medianDt)));
  const stride = Math.max(1, Math.round(estFps * differenceIntervalMs / 1000));
  if (frames.length < stride * 2 + 5) return [];

  // Filter dominant release anchors (suppress minor pre-windup hand raises within 3.5s)
  const strongReleases: PoseReleaseEvent[] = (() => {
    if (!releaseEvents || releaseEvents.length === 0) return [];
    const s = releaseEvents.filter((r) => r.score >= 3.5);
    const base = s.length > 0 ? s : releaseEvents;
    if (base.length <= 1) return base;
    const kept = base.filter(
      (ev) =>
        !base.some(
          (other) =>
            other !== ev &&
            Math.abs(other.releaseMs - ev.releaseMs) <= 3500 &&
            other.score >= Math.max(10.0, ev.score * 3.2),
        ),
    );
    return kept.length > 0 ? kept : base;
  })();

  // Limit an automatic behind-catcher search to the observed pitcher and
  // receiver. A distant launch often occupies only a few pixels in this area.
  const approaching = cameraAngle === 'behind_catcher';
  let scanRegion = region;
  if (approaching && !scanRegion && strongReleases.length) {
    const releasePoints = strongReleases.flatMap((event) => event.wristX === undefined || event.wristY === undefined
      ? [] : [[event.wristX, event.wristY]]);
    const glovePoints = frames.flatMap((frame) => {
      if (!strongReleases.some(({ releaseMs }) => frame.timestampMs >= releaseMs + 250 &&
          frame.timestampMs <= releaseMs + 1000)) return [];
      return (frame.catcherPose ?? []).filter((point, index) => (index === 9 || index === 10) && point[2] >= 0.4);
    });
    if (releasePoints.length && glovePoints.length) {
      const points = [...releasePoints, ...glovePoints];
      const padding = Math.min(origWidth, origHeight) * 0.12;
      const left = Math.max(0, Math.min(...points.map((point) => point[0])) - padding) / origWidth;
      const right = Math.min(origWidth, Math.max(...points.map((point) => point[0])) + padding) / origWidth;
      const top = Math.max(0, Math.min(...points.map((point) => point[1])) - padding) / origHeight;
      const bottom = Math.min(origHeight, Math.max(...points.map((point) => point[1])) + padding) / origHeight;
      if (right > left && bottom > top) scanRegion = { x: left, y: top, width: right - left, height: bottom - top };
    }
  }
  const minX = scanRegion ? Math.floor(scanRegion.x * procWidth) : Math.floor(procWidth * 0.02);
  const maxX = scanRegion ? Math.ceil((scanRegion.x + scanRegion.width) * procWidth) : Math.ceil(procWidth * 0.98);
  const minY = scanRegion ? Math.floor(scanRegion.y * procHeight) : Math.floor(procHeight * 0.06);
  const maxY = scanRegion ? Math.ceil((scanRegion.y + scanRegion.height) * procHeight) : Math.ceil(procHeight * 0.80);

  const hasReceptionPoses = cameraAngle === 'behind_catcher' && frames.some((frame) => frame.catcherPose);
  const toProcX = procWidth / Math.max(1, origWidth);
  const toProcY = procHeight / Math.max(1, origHeight);
  const dimScale = Math.min(procWidth, procHeight) / 540;
  const largestLiveBall = liveSamples?.reduce((largest, sample) =>
    Math.max(largest, sample.width * toProcX, sample.height * toProcY), 0) ?? 0;
  const maxDim = Math.max(20, Math.round(48 * dimScale), Math.min(84, Math.ceil(largestLiveBall * 1.4)));
  const maxRoundDim = Math.max(16, Math.round(34 * dimScale), Math.min(76, Math.ceil(largestLiveBall * 1.3)));
  const maxStreakShortDim = Math.max(10, Math.round(18 * dimScale), Math.min(48, Math.ceil(largestLiveBall * 1.2)));
  const maxArea = Math.max(180, Math.round(520 * dimScale * dimScale), Math.round(largestLiveBall * largestLiveBall * 0.9));

  const totalPixels = procWidth * procHeight;
  const changed = new Int32Array(totalPixels);
  const brightMask = new Uint8Array(totalPixels);
  const darkMask = new Uint8Array(totalPixels);
  const queue = new Int32Array(totalPixels);

  const candsByIdx: Array<{ frameIdx: number; timestampMs: number; blobs: CandidateBlob[] }> = [];

  for (let i = stride; i < frames.length - stride; i++) {
    const ts = frames[i].timestampMs;
    // If dominant release events exist, only process frames inside [release - 100ms, release + 1200ms]
    if (strongReleases.length > 0) {
      const inWin = strongReleases.some((r) => ts >= r.releaseMs - 100 && ts <= r.releaseMs + 1200);
      if (!inWin) continue;
    }

    const prev = frames[i - stride].gray;
    const curr = frames[i].gray;
    const next = frames[i + stride].gray;

    if (!isCameraSteady(prev, curr, next, procWidth, procHeight, relaxedCameraMotion)) continue;
    let scanX0 = minX, scanX1 = maxX, scanY0 = minY, scanY1 = maxY;
    if (liveSamples && liveSamples.length >= 2) {
      const first = liveSamples[0], last = liveSamples[liveSamples.length - 1];
      if (ts < first.timestampMs - 150 || ts > last.timestampMs + 150) continue;
      let endIndex = liveSamples.findIndex((sample) => sample.timestampMs >= ts);
      if (endIndex < 0) endIndex = liveSamples.length - 1;
      const a = liveSamples[Math.max(0, endIndex - 1)], b = liveSamples[endIndex];
      const u = Math.max(0, Math.min(1, (ts - a.timestampMs) / Math.max(1, b.timestampMs - a.timestampMs)));
      const centerX = (a.x + (b.x - a.x) * u) * toProcX;
      const centerY = (a.y + (b.y - a.y) * u) * toProcY;
      const radius = Math.max(procWidth * 0.15, largestLiveBall * 2);
      scanX0 = Math.max(minX, Math.floor(centerX - radius));
      scanX1 = Math.min(maxX, Math.ceil(centerX + radius));
      scanY0 = Math.max(minY, Math.floor(centerY - radius));
      scanY1 = Math.min(maxY, Math.ceil(centerY + radius));
    }

    const excl = frames[i].exclusion;
    const bodyBox = excl?.bodyBox
      ? {
          x0: excl.bodyBox.x0 * toProcX,
          y0: excl.bodyBox.y0 * toProcY,
          x1: excl.bodyBox.x1 * toProcX,
          y1: excl.bodyBox.y1 * toProcY,
        }
      : null;
    const wrist = excl?.throwingWrist
      ? {
          x: excl.throwingWrist.x * toProcX,
          y: excl.throwingWrist.y * toProcY,
          torso: excl.throwingWrist.torso * toProcY,
        }
      : null;
    const glove = excl?.gloveWrist
      ? {
          x: excl.gloveWrist.x * toProcX,
          y: excl.gloveWrist.y * toProcY,
          torso: excl.gloveWrist.torso * toProcY,
        }
      : null;

    const blobs: CandidateBlob[] = [];
    const blobsA2: CandidateBlob[] = [];
    const blood = getBloodCore();
    if (blood) {
      const rawBlobs = blood.extractDiffBlobs(
        prev,
        curr,
        next,
        procWidth,
        procHeight,
        scanX0,
        scanY0,
        scanX1,
        scanY1,
        maxDim,
        maxRoundDim,
        maxStreakShortDim,
        maxArea,
        relaxedCameraMotion,
      );
      for (let bi = 0; bi < rawBlobs.length; bi++) {
        const tb = rawBlobs[bi];
        if (!approaching && bodyBox && tb.x >= bodyBox.x0 && tb.x <= bodyBox.x1 && tb.y >= bodyBox.y0 && tb.y <= bodyBox.y1) {
          const nearWrist = wrist && Math.hypot(tb.x - wrist.x, tb.y - wrist.y) <= wrist.torso * 0.45;
          if (!nearWrist) continue;
        }
        if (!approaching && glove && glove.torso > 0 && Math.hypot(tb.x - glove.x, tb.y - glove.y) <= glove.torso * 0.28) {
          continue;
        }
        if (tb.area === 2) blobsA2.push(tb);
        else blobs.push(tb);
      }
    } else {
      brightMask.fill(0);
      darkMask.fill(0);
      let brightCount = 0;
      let darkCount = 0;

      const brightMin = relaxedCameraMotion ? 100 : 92;
      const brightDiff = relaxedCameraMotion ? 18 : 14;
      const darkBg = relaxedCameraMotion ? 175 : 170;
      const darkDiff = relaxedCameraMotion ? -20 : -18;
      for (let y = scanY0; y < scanY1; y++) {
        const row = y * procWidth;
        for (let x = scanX0; x < scanX1; x++) {
          const idx = row + x;
          const c = curr[idx];
          const p = prev[idx];
          const n = next[idx];
          const d1 = c - p;
          const d2 = c - n;
          if (c >= brightMin && d1 >= brightDiff && d2 >= brightDiff) {
            brightMask[idx] = 1;
            changed[brightCount++] = idx;
          } else if (p >= darkBg && n >= darkBg && d1 <= darkDiff && d2 <= darkDiff) {
            darkMask[idx] = 1;
            changed[totalPixels - ++darkCount] = idx;
          }
        }
      }

      const extractFromMask = (mask: Uint8Array, polarity: 1 | -1) => {
        const count = polarity === 1 ? brightCount : darkCount;
        for (let index = 0; index < count; index++) {
          const startIdx = changed[polarity === 1 ? index : totalPixels - 1 - index];
          if (!mask[startIdx]) continue;
          const y = Math.floor(startIdx / procWidth);
          const x = startIdx - y * procWidth;
          let head = 0;
          let tail = 0;
          queue[tail++] = startIdx;
          mask[startIdx] = 0;

          let area = 0;
          let sumX = 0;
          let sumY = 0;
          let sumB = 0;
          let bx0 = x, bx1 = x, by0 = y, by1 = y;

          while (head < tail) {
            const p = queue[head++];
            const py = Math.floor(p / procWidth);
            const px = p - py * procWidth;
            area++;
            sumX += px;
            sumY += py;
            sumB += curr[p];
            if (px < bx0) bx0 = px;
            if (px > bx1) bx1 = px;
            if (py < by0) by0 = py;
            if (py > by1) by1 = py;

            if (px > scanX0 && mask[p - 1]) {
              mask[p - 1] = 0;
              queue[tail++] = p - 1;
            }
            if (px + 1 < scanX1 && mask[p + 1]) {
              mask[p + 1] = 0;
              queue[tail++] = p + 1;
            }
            if (py > scanY0 && mask[p - procWidth]) {
              mask[p - procWidth] = 0;
              queue[tail++] = p - procWidth;
            }
            if (py + 1 < scanY1 && mask[p + procWidth]) {
              mask[p + procWidth] = 0;
              queue[tail++] = p + procWidth;
            }
          }

          const bw = bx1 - bx0 + 1;
          const bh = by1 - by0 + 1;
          const shortSidePx = Math.min(bw, bh);
          const longSidePx = Math.max(bw, bh);
          const aspect = longSidePx / Math.max(1, shortSidePx);
          const shortLimit = aspect > 2.4 ? maxStreakShortDim : maxRoundDim;
          if (area < 2 || area > maxArea || longSidePx > maxDim || shortSidePx > shortLimit || aspect > 5.5) continue;

          const cx = sumX / area;
          const cy = sumY / area;
          if (area === 2) {
            const ry = Math.min(procHeight - 1, Math.max(0, Math.round(cy)));
            const rx = Math.min(procWidth - 1, Math.max(0, Math.round(cx)));
            const cIdx = ry * procWidth + rx;
            const cd1 = curr[cIdx] - prev[cIdx];
            const cd2 = curr[cIdx] - next[cIdx];
            if (polarity === 1) {
              if (cd1 + cd2 < 34) continue;
            } else if (cd1 + cd2 > -40) {
              continue;
            }
          }

          // Exclude pitcher's torso/pants/legs unless right next to throwing wrist
          if (!approaching && bodyBox && cx >= bodyBox.x0 && cx <= bodyBox.x1 && cy >= bodyBox.y0 && cy <= bodyBox.y1) {
            const nearWrist = wrist && Math.hypot(cx - wrist.x, cy - wrist.y) <= wrist.torso * 0.45;
            if (!nearWrist) continue;
          }
          // Exclude pitcher's non-throwing glove hand
          if (!approaching && glove && glove.torso > 0 && Math.hypot(cx - glove.x, cy - glove.y) <= glove.torso * 0.28) {
            continue;
          }

          const tb: CandidateBlob = { x: cx, y: cy, w: bw, h: bh, area, brightness: sumB / area, polarity };
          if (area === 2) blobsA2.push(tb);
          else blobs.push(tb);
        }
      };

      if (brightCount) extractFromMask(brightMask, 1);
      if (darkCount) extractFromMask(darkMask, -1);
    }

    // Only include up to 12 brightest 2px distant-ball blobs in clean/low-clutter frames (<=25 larger blobs)
    if (blobs.length <= 85) {
      if (blobs.length <= 25 && blobsA2.length > 0) {
        const rem = Math.min(12, 45 - blobs.length);
        if (rem > 0) {
          if (blobsA2.length > rem) {
            blobsA2.sort((a, b) => b.brightness - a.brightness);
          }
          blobs.push(...blobsA2.slice(0, rem));
        }
      }
      const mergedBlobs = mergeCollinearBlobs(blobs, undefined, undefined, 8, maxDim, maxStreakShortDim);
      if (mergedBlobs.length > 0) {
        candsByIdx.push({ frameIdx: i, timestampMs: ts, blobs: mergedBlobs });
      }
    }
  }

  if (candsByIdx.length < 5) return [];

  // 透视自适应弹道关联（按真实帧率缩放单帧最小步长，兼容 60/120fps 高速采样）
  const maxStepBase = Math.max(36, procWidth * 0.16);
  const minStepBase = Math.max(0.45, Math.max(1.0, procWidth * 0.0020) * Math.min(1, 30 / estFps));
  const maxGapFrames = Math.max(3, Math.round(estFps * 0.105));
  const seedSearchEntries = Math.max(4, Math.round(estFps * 0.09));

  /**
   * 中间模糊帧低对比度局部补采：
   * 当已建立 >= 2 帧速度向量且下一帧在预测半径 tol 内无 >= 14 候选时，
   * 在预测窗 pred ± max(12, spd * 0.6) 内以低对比度门限提取同极性模糊拖影并按运动方向合并碎片。
   */
  const recoverLowContrastBlurAtFrame = (
    fIdx: number,
    predX: number,
    predY: number,
    predVx: number,
    predVy: number,
    predSpd: number,
    polarity: 1 | -1,
  ): CandidateBlob | null => {
    if (fIdx - stride < 0 || fIdx + stride >= frames.length) return null;
    const gPrev = frames[fIdx - stride].gray;
    const gCurr = frames[fIdx].gray;
    const gNext = frames[fIdx + stride].gray;
    if (!isCameraSteady(gPrev, gCurr, gNext, procWidth, procHeight)) return null;

    const halfWin = Math.round(Math.max(12, Math.min(44, predSpd * 0.6 + 6)));
    const wx0 = Math.max(minX, Math.round(predX - halfWin));
    const wx1 = Math.min(maxX - 1, Math.round(predX + halfWin));
    const wy0 = Math.max(minY, Math.round(predY - halfWin));
    const wy1 = Math.min(maxY - 1, Math.round(predY + halfWin));
    if (wx1 <= wx0 || wy1 <= wy0) return null;

    const wWidth = wx1 - wx0 + 1;
    const wHeight = wy1 - wy0 + 1;
    const localMask = new Uint8Array(wWidth * wHeight);
    let hitTotal = 0;
    for (let y = wy0; y <= wy1; y++) {
      const row = y * procWidth;
      const lRow = (y - wy0) * wWidth;
      for (let x = wx0; x <= wx1; x++) {
        const idx = row + x;
        const c = gCurr[idx];
        const d1 = c - gPrev[idx];
        const d2 = c - gNext[idx];
        const hit =
          polarity === 1
            ? c >= 78 && d1 >= 9 && d2 >= 9
            : gPrev[idx] >= 150 && gNext[idx] >= 150 && d1 <= -12 && d2 <= -12;
        if (hit) {
          localMask[lRow + (x - wx0)] = 1;
          hitTotal++;
        }
      }
    }
    if (hitTotal < 2 || hitTotal > maxArea * 2) return null;

    const localQueue = new Int32Array(wWidth * wHeight);
    const frags: CandidateBlob[] = [];
    for (let ly = 0; ly < wHeight; ly++) {
      for (let lx = 0; lx < wWidth; lx++) {
        const startPos = ly * wWidth + lx;
        if (!localMask[startPos]) continue;
        localMask[startPos] = 0;
        let qHead = 0;
        let qTail = 0;
        localQueue[qTail++] = startPos;
        let area = 0, sx = 0, sy = 0, sb = 0;
        let bx0 = wx0 + lx, bx1 = bx0, by0 = wy0 + ly, by1 = by0;
        while (qHead < qTail) {
          const curP = localQueue[qHead++];
          const cyLocal = Math.floor(curP / wWidth);
          const cxLocal = curP - cyLocal * wWidth;
          const gx = wx0 + cxLocal;
          const gy = wy0 + cyLocal;
          area++;
          sx += gx;
          sy += gy;
          sb += gCurr[gy * procWidth + gx];
          if (gx < bx0) bx0 = gx;
          if (gx > bx1) bx1 = gx;
          if (gy < by0) by0 = gy;
          if (gy > by1) by1 = gy;
          if (cxLocal > 0 && localMask[curP - 1]) {
            localMask[curP - 1] = 0;
            localQueue[qTail++] = curP - 1;
          }
          if (cxLocal + 1 < wWidth && localMask[curP + 1]) {
            localMask[curP + 1] = 0;
            localQueue[qTail++] = curP + 1;
          }
          if (cyLocal > 0 && localMask[curP - wWidth]) {
            localMask[curP - wWidth] = 0;
            localQueue[qTail++] = curP - wWidth;
          }
          if (cyLocal + 1 < wHeight && localMask[curP + wWidth]) {
            localMask[curP + wWidth] = 0;
            localQueue[qTail++] = curP + wWidth;
          }
        }
        const bw = bx1 - bx0 + 1;
        const bh = by1 - by0 + 1;
        const sSide = Math.min(bw, bh);
        const lSide = Math.max(bw, bh);
        const lAspect = lSide / Math.max(1, sSide);
        const sLimit = lAspect > 2.4 ? maxStreakShortDim : maxRoundDim;
        if (area >= 2 && area <= maxArea && sSide <= sLimit && lSide <= maxDim && lAspect <= 5.5) {
          frags.push({ x: sx / area, y: sy / area, w: bw, h: bh, area, brightness: sb / area, polarity });
        }
      }
    }
    if (frags.length === 0) return null;

    const mergedFrags = mergeCollinearBlobs(
      frags,
      predVx,
      predVy,
      Math.max(8, predSpd * 0.5),
      maxDim,
      maxStreakShortDim,
    );

    const excl = frames[fIdx].exclusion;
    const bodyBox = excl?.bodyBox
      ? {
          x0: excl.bodyBox.x0 * toProcX,
          y0: excl.bodyBox.y0 * toProcY,
          x1: excl.bodyBox.x1 * toProcX,
          y1: excl.bodyBox.y1 * toProcY,
        }
      : null;
    const wrist = excl?.throwingWrist
      ? { x: excl.throwingWrist.x * toProcX, y: excl.throwingWrist.y * toProcY, torso: excl.throwingWrist.torso * toProcY }
      : null;

    let bestFrag: CandidateBlob | null = null;
    let bestFragErr = Infinity;
    for (const frag of mergedFrags) {
      if (!approaching && bodyBox && frag.x >= bodyBox.x0 && frag.x <= bodyBox.x1 && frag.y >= bodyBox.y0 && frag.y <= bodyBox.y1) {
        const nearWrist = wrist && Math.hypot(frag.x - wrist.x, frag.y - wrist.y) <= wrist.torso * 0.45;
        if (!nearWrist) continue;
      }
      const err = Math.hypot(frag.x - predX, frag.y - predY);
      if (err <= Math.max(12, predSpd * 0.6) && err < bestFragErr) {
        bestFragErr = err;
        bestFrag = frag;
      }
    }
    return bestFrag;
  };

  let bestTrack: TrackNode[] = [];
  let bestScore = -1;
  const alternatives: { score: number; track: TrackNode[] }[] = [];
  const sameArrival = (a: TrackNode[], b: TrackNode[]) => {
    const lastA = a[a.length - 1];
    const lastB = b[b.length - 1];
    return Math.abs(lastA.timestampMs - lastB.timestampMs) <= 80 &&
      Math.hypot(lastA.blob.x - lastB.blob.x, lastA.blob.y - lastB.blob.y) <= 18;
  };

  for (let a = 0; a < candsByIdx.length - 5; a++) {
    const startEntry = candsByIdx[a];
    let matchedRel: PoseReleaseEvent | null = null;
    if (strongReleases.length > 0) {
      matchedRel =
        strongReleases.find(
          (r) => startEntry.timestampMs >= r.releaseMs - 100 &&
            startEntry.timestampMs <= r.releaseMs + (differenceIntervalMs > 50 && r.score >= 3.5 ? 460 : 280),
        ) ?? null;
      if (!matchedRel) continue;
    }

    const distantPitcher = approaching ? frames[startEntry.frameIdx].exclusion : null;
    for (const b0 of startEntry.blobs) {
      if (approaching && Math.max(b0.w, b0.h) > Math.max(5, Math.min(procWidth, procHeight) * 0.024)) continue;
      const head = distantPitcher?.headPoint;
      if (head && Math.hypot(b0.x / toProcX - head.x, b0.y / toProcY - head.y) <= head.torso * 0.3) continue;
      const seeds: Array<{ entryIdx: number; dist: number; blob: CandidateBlob }> = [];
      for (let b = a + 1; b < Math.min(candsByIdx.length, a + seedSearchEntries); b++) {
        const entryB = candsByIdx[b];
        const df = entryB.frameIdx - startEntry.frameIdx;
        if (df <= 0 || df > maxGapFrames) continue;
        for (const cand of entryB.blobs) {
          if (cand.polarity !== b0.polarity) continue;
          const dist = Math.hypot(cand.x - b0.x, cand.y - b0.y);
          if (dist >= minStepBase * df && dist <= maxStepBase * df) {
            seeds.push({ entryIdx: b, dist, blob: cand });
          }
        }
      }

      seeds.sort((x, y) => (x.blob.area >= 3 ? 0 : 1) - (y.blob.area >= 3 ? 0 : 1) || x.dist - y.dist);
      for (let si = 0; si < Math.min(seeds.length, 6); si++) {
        const seed = seeds[si];
        const entryB = candsByIdx[seed.entryIdx];
        const track: TrackNode[] = [
          { frameIdx: startEntry.frameIdx, timestampMs: startEntry.timestampMs, blob: b0 },
          { frameIdx: entryB.frameIdx, timestampMs: entryB.timestampMs, blob: seed.blob },
        ];
        const df0 = Math.max(1, entryB.frameIdx - startEntry.frameIdx);
        let vx = (seed.blob.x - b0.x) / df0;
        let vy = (seed.blob.y - b0.y) / df0;
        let prevSpeed = Math.hypot(vx, vy);
        let speedRatio = approaching ? 1.08 : 0.85;

        let consecutiveLowContrast = 0;
        let lowContrastCount = 0;
        const lowContrastIndices = new Set<number>();

        const tryExtendWithLowContrast = (targetIdx: number): boolean => {
          if (consecutiveLowContrast >= 2 || track.length < 2) return false;
          if (targetIdx < stride || targetIdx >= frames.length - stride) return false;
          const last = track[track.length - 1];
          const df = targetIdx - last.frameIdx;
          if (df <= 0 || df > maxGapFrames) return false;
          if (frames[targetIdx].timestampMs - startEntry.timestampMs > 920) return false;
          const predVx = vx * speedRatio;
          const predVy = vy * speedRatio;
          const predX = last.blob.x + predVx * df;
          const predY = last.blob.y + predVy * df;
          const predSpd = Math.hypot(predVx, predVy);
          const recovered = recoverLowContrastBlurAtFrame(
            targetIdx,
            predX,
            predY,
            predVx,
            predVy,
            predSpd * df,
            b0.polarity,
          );
          if (!recovered) return false;
          const dx = recovered.x - last.blob.x;
          const dy = recovered.y - last.blob.y;
          const stepD = Math.hypot(dx, dy);
          const vNorm = Math.hypot(vx, vy) + 1e-6;
          const cosSim = (dx * vx + dy * vy) / (stepD * vNorm + 1e-6);
          if (stepD < minStepBase * 0.55 * df || stepD > maxStepBase * df || cosSim < 0.65) return false;
          const newVx = dx / df;
          const newVy = dy / df;
          const newSpd = Math.hypot(newVx, newVy);
          if (prevSpeed > 1.3) {
            const instRatio = Math.max(0.55, Math.min(approaching ? 1.6 : 1.35, newSpd / prevSpeed));
            speedRatio = 0.5 * speedRatio + 0.5 * instRatio;
          }
          vx = newVx;
          vy = newVy;
          prevSpeed = newSpd;
          lowContrastIndices.add(track.length);
          track.push({ frameIdx: targetIdx, timestampMs: frames[targetIdx].timestampMs, blob: recovered });
          consecutiveLowContrast++;
          lowContrastCount++;
          return true;
        };

        for (let c = seed.entryIdx + 1; c < candsByIdx.length; c++) {
          const entryC = candsByIdx[c];
          // 若两高对比帧之间存在被跳过的中间帧，尝试低对比度局部补采以接通极速模糊帧
          while (track[track.length - 1].frameIdx + 1 < entryC.frameIdx) {
            const missIdx = track[track.length - 1].frameIdx + 1;
            if (!tryExtendWithLowContrast(missIdx)) break;
          }

          const last = track[track.length - 1];
          const df = entryC.frameIdx - last.frameIdx;
          if (df > maxGapFrames) break;
          if (entryC.timestampMs - startEntry.timestampMs > 920) break;

          const predVx = vx * speedRatio;
          const predVy = vy * speedRatio;
          const predX = last.blob.x + predVx * df;
          const predY = last.blob.y + predVy * df;
          const predSpd = Math.hypot(predVx, predVy);
          const tol = Math.max(6.5, Math.min(24, predSpd * df * 0.55 + 4.5));

          // 沿当前运动方向合并同帧同极性断裂碎片（间距 <= max(8, spd * 0.5)，垂直偏差 <= 4px）
          const orientedBlobs = mergeCollinearBlobs(
            entryC.blobs,
            predVx,
            predVy,
            Math.max(8, predSpd * 0.5),
            maxDim,
            maxStreakShortDim,
          );

          let bestCand: CandidateBlob | null = null;
          let bestErr = 1e9;
          const vNorm = Math.hypot(vx, vy) + 1e-6;

          for (const cand of orientedBlobs) {
            if (cand.polarity !== b0.polarity) continue;
            const dx = cand.x - last.blob.x;
            const dy = cand.y - last.blob.y;
            const stepD = Math.hypot(dx, dy);
            if (stepD < minStepBase * 0.65 * df || stepD > maxStepBase * df) continue;
            const stepSpd = stepD / df;
            const cosSim = (dx * vx + dy * vy) / (stepD * vNorm + 1e-6);
            const isGravityApex =
              stepSpd <= 7.0 &&
              prevSpeed <= 12.0 &&
              dy >= vy * df - 2.0 &&
              dy <= vy * df + 8.5 * df &&
              Math.abs(dx - vx * df) <= Math.max(4.5, Math.abs(vx * df) * 0.9 + 3.5);
            const minSpdRatio = isGravityApex ? 0.22 : 0.38;
            if (prevSpeed > 1.8 && (stepSpd < minSpdRatio * prevSpeed || stepSpd > (approaching ? 2.1 : 1.65) * prevSpeed)) continue;
            if (cosSim < 0.68 && !isGravityApex) continue;
            const err = Math.hypot(cand.x - predX, cand.y - predY);
            const effTol = isGravityApex && df >= 2 ? Math.max(tol, 12.5) : tol;
            if (err <= effTol && err < bestErr) {
              bestErr = err;
              bestCand = cand;
            }
          }

          if (bestCand) {
            const newVx = (bestCand.x - last.blob.x) / df;
            const newVy = (bestCand.y - last.blob.y) / df;
            const newSpd = Math.hypot(newVx, newVy);
            if (prevSpeed > 1.3) {
              const instRatio = Math.max(0.55, Math.min(approaching ? 1.6 : 1.35, newSpd / prevSpeed));
              speedRatio = 0.5 * speedRatio + 0.5 * instRatio;
            }
            vx = newVx;
            vy = newVy;
            prevSpeed = newSpd;
            consecutiveLowContrast = 0;
            track.push({ frameIdx: entryC.frameIdx, timestampMs: entryC.timestampMs, blob: bestCand });
          } else {
            // 下一帧虽有其他背景块但预测半径 tol 内无 >= 14 候选时，于本帧执行低对比度局部补采
            tryExtendWithLowContrast(entryC.frameIdx);
          }
        }

        // 尾部若紧接着有低对比度模糊帧（如临近进手套），尝试再补采最多 1-2 帧
        while (track.length >= 4 && consecutiveLowContrast < 2) {
          const nextIdx = track[track.length - 1].frameIdx + 1;
          if (!tryExtendWithLowContrast(nextIdx)) break;
        }

        if (track.length < 6 || track.length - lowContrastCount < 4) continue;

        // Trim post-catch stagnation / reversal tail
        const coreA = Math.floor(track.length / 6);
        const coreB = Math.min(track.length - 1, Math.floor((track.length * 3) / 4));
        const dirX = track[coreB].blob.x - track[coreA].blob.x;
        const dirY = track[coreB].blob.y - track[coreA].blob.y;
        const dirLen = Math.hypot(dirX, dirY);
        if (dirLen < procWidth * 0.014) continue;
        const ux = dirX / dirLen;
        const uy = dirY / dirLen;

        let endI = track.length - 1;
        while (endI >= 6) {
          const dx = track[endI].blob.x - track[endI - 1].blob.x;
          const dy = track[endI].blob.y - track[endI - 1].blob.y;
          const st = Math.hypot(dx, dy);
          const dfTail = track[endI].frameIdx - track[endI - 1].frameIdx;
          const prevSt = Math.hypot(
            track[endI - 1].blob.x - track[endI - 2].blob.x,
            track[endI - 1].blob.y - track[endI - 2].blob.y,
          );
          const previousGap = track[endI - 1].frameIdx - track[endI - 2].frameIdx;
          const isPostCatchGap = endI >= 8 && dfTail >= 2 && (approaching
            ? st / dfTail > (prevSt / Math.max(1, previousGap)) * 2.1 || st / dfTail < minStepBase * 0.75
            : st > prevSt * 1.25 || st < minStepBase * 1.4);
          const align = (dx * ux + dy * uy) / Math.max(1e-6, st);
          if (st < minStepBase * 0.75 || align < 0.10 || isPostCatchGap) endI--;
          else break;
        }
        let trimmed = track.slice(0, endI + 1);
        if (trimmed.length < 6) continue;

        // Trim pre-release backward cocking frames (preserve genuine rising-to-apex rainbow launch!)
        let startI = 0;
        while (trimmed.length - startI >= 6) {
          const dx = trimmed[startI + 1].blob.x - trimmed[startI].blob.x;
          const dy = trimmed[startI + 1].blob.y - trimmed[startI].blob.y;
          const st = Math.hypot(dx, dy);
          const align = (dx * ux + dy * uy) / Math.max(1e-6, st);
          const isRainbowLaunch = dy < 0 && Math.abs(dx) <= Math.max(6, Math.abs(dy) * 1.2);
          if (align < 0.25 && !isRainbowLaunch) startI++;
          else break;
        }
        trimmed = trimmed.slice(startI);
        if (trimmed.length < 6) continue;

        const firstNode = trimmed[0];
        if (cameraAngle === 'behind_catcher' && strongReleases.length > 0 &&
            !matchesDistantPitcherRelease(strongReleases, firstNode.timestampMs,
              firstNode.blob.x / toProcX, firstNode.blob.y / toProcY, Math.min(origWidth, origHeight))) {
          continue;
        }

        const firstFrame = frames[firstNode.frameIdx];
        const wrist = firstFrame?.exclusion?.throwingWrist;
        if (matchedRel && wrist && wrist.torso >= origHeight * 0.045 &&
            firstNode.timestampMs < matchedRel.releaseMs - 45 &&
            Math.hypot(firstNode.blob.x / toProcX - wrist.x, firstNode.blob.y / toProcY - wrist.y) >
              Math.max(wrist.torso * 0.8, origWidth * 0.085)) {
          // A late pose peak may still warrant recovering an earlier launch near the hand.
          // Distant blobs before the pose peak lack release evidence.
          continue;
        }

        const dtMs = trimmed[trimmed.length - 1].timestampMs - trimmed[0].timestampMs;
        const span = Math.hypot(
          trimmed[trimmed.length - 1].blob.x - trimmed[0].blob.x,
          trimmed[trimmed.length - 1].blob.y - trimmed[0].blob.y,
        );
        const szWin = Math.min(trimmed.length, Math.max(3, Math.round(estFps / 10)));
        const earlySzs = trimmed
          .slice(0, szWin)
          .map((n) => equivalentBallDiameter(n.blob.w, n.blob.h));
        const lateSzs = trimmed
          .slice(Math.max(0, trimmed.length - szWin))
          .map((n) => equivalentBallDiameter(n.blob.w, n.blob.h));
        const startSz = Math.max(...earlySzs);
        const endSz = Math.min(...lateSzs);
        const sizeRatio = Math.max(startSz / Math.max(1, endSz), Math.max(...lateSzs) / Math.max(1, Math.min(...earlySzs)));
        const earlyAverage = earlySzs.reduce((sum, size) => sum + size, 0) / earlySzs.length;
        const lateAverage = lateSzs.reduce((sum, size) => sum + size, 0) / lateSzs.length;
        if (approaching && (lateAverage < earlyAverage * 1.12 ||
            !hasApproachingPerspective(trimmed.map(({ blob, timestampMs }) => ({
              x: blob.x, y: blob.y, size: equivalentBallDiameter(blob.w, blob.h), timestampMs,
            }))))) continue;
        const minSpan = sizeRatio >= 1.45 && trimmed.length >= 8 ? procWidth * 0.022 : procWidth * 0.055;
        if (dtMs < 300 || dtMs > 900 || span < minSpan) continue;

        // Reject tracks that end on/inside the pitcher's own body or head/ears (even when leaning sideways on follow-through)
        const end = trimmed[trimmed.length - 1];
        const endExcl = frames[end.frameIdx]?.exclusion;
        const endNode = end.blob;
        const receptionFrameSpan = Math.max(3, Math.round(estFps * 0.09));
        let foundReception = !hasReceptionPoses;
        if (hasReceptionPoses) {
          for (let offset = -receptionFrameSpan; offset <= receptionFrameSpan; offset++) {
            const frame = frames[end.frameIdx + offset];
            if (frame?.catcherPose && Math.abs(frame.timestampMs - end.timestampMs) <= 105 &&
                isNearCatcherGlove(frame.catcherPose, endNode.x / toProcX, endNode.y / toProcY, origHeight)) {
              foundReception = true;
              break;
            }
          }
        }
        if (!foundReception) continue;
        if (endExcl?.bodyBox) {
          const bb = endExcl.bodyBox;
          const bx0 = bb.x0 * toProcX;
          const by0 = bb.y0 * toProcY;
          const bx1 = bb.x1 * toProcX;
          const by1 = bb.y1 * toProcY;
          const bH = Math.max(20, by1 - by0);
          if (endNode.x >= bx0 && endNode.x <= bx1 && endNode.y >= by0 - bH * 0.28 && endNode.y <= by1) {
            continue;
          }
        }
        if (endExcl?.headPoint && endExcl.headPoint.torso > 0) {
          const hx = endExcl.headPoint.x * toProcX;
          const hy = endExcl.headPoint.y * toProcY;
          const hTorso = endExcl.headPoint.torso * toProcY;
          if (Math.hypot(endNode.x - hx, endNode.y - hy) <= hTorso * 0.45) {
            continue;
          }
        }

        // A ball receding toward a distant catcher can rise steeply in the image.
        // Require sustained shrinkage and retain the body and curvature checks.
        const upwardRise = trimmed[0].blob.y - trimmed[trimmed.length - 1].blob.y;
        const horizSpan = Math.abs(trimmed[trimmed.length - 1].blob.x - trimmed[0].blob.x);
        const focusedDepthSearch = focusedDepthOnly && cameraAngle === 'behind_pitcher';
        if (focusedDepthSearch) {
          const recedingBall = trimmed.length >= 10 && earlyAverage >= lateAverage * 1.45 &&
            Math.min(...earlySzs) > Math.max(...lateSzs);
          if (!recedingBall || upwardRise < procHeight * 0.09 || horizSpan > upwardRise * 0.65) continue;
        } else if (upwardRise > procHeight * 0.04 && upwardRise > horizSpan * 0.45) {
          continue;
        }

        // Quadratic parabola smoothness verification + gravity curvature
        const { meanErr, maxErr, ayCurv } = fitQuadraticResidual(trimmed);
        const errLimit = Math.max(3.2, procWidth * 0.009);
        if (meanErr > errLimit || maxErr > errLimit * 2.6) continue;

        // Monotonic projection along flight direction OR valid downward-curving gravity rainbow arc
        let monotonic = true;
        let prevProj = -1e9;
        for (const node of trimmed) {
          const proj = (node.blob.x - trimmed[0].blob.x) * ux + (node.blob.y - trimmed[0].blob.y) * uy;
          if (proj <= prevProj) {
            monotonic = false;
            break;
          }
          prevProj = proj;
        }
        const isGravityRainbow = ayCurv >= 4.0 && meanErr <= 2.4 && sizeRatio >= 1.4 && trimmed.length >= 8;
        if (!monotonic && !isGravityRainbow) continue;

        let score =
          trimmed.length * 22 +
          (span / procWidth) * 140 -
          meanErr * 6 +
          (sizeRatio >= 1.35 ? 18 : 0) +
          (b0.polarity === 1 ? 10 : 0);

        if (matchedRel) {
          const tDiff = Math.abs(trimmed[0].timestampMs - matchedRel.releaseMs);
          if (tDiff <= 110) score += 45 - (tDiff / 33) * 8;
          if (matchedRel.wristX !== undefined && matchedRel.wristY !== undefined) {
            const wx = matchedRel.wristX * toProcX;
            const wy = matchedRel.wristY * toProcY;
            const wDist = Math.hypot(trimmed[0].blob.x - wx, trimmed[0].blob.y - wy);
            if (wDist <= procWidth * 0.25) score += 30;
            else if (wDist > procWidth * 0.55) score -= 45;
          }
        }

        if (onAlternatives && score >= 75) {
          const duplicate = alternatives.findIndex(({ track }) => sameArrival(track, trimmed));
          if (duplicate < 0 || alternatives[duplicate].score < score) {
            if (duplicate >= 0) alternatives.splice(duplicate, 1);
            alternatives.push({ score, track: trimmed });
            alternatives.sort((a, b) => b.score - a.score);
            if (alternatives.length > 5) alternatives.pop();
          }
        }
        if (score > bestScore && score >= 75) {
          bestScore = score;
          bestTrack = trimmed;
        }
      }
    }
  }

  if (bestTrack.length < 6) return [];

  const toDetections = (track: TrackNode[], recoverDroppedArrival = false): BallDetection[] => {
    // Probe -1..-2 frames BEFORE first blob to recover motion-blurred fingertip release right at the pitcher's hand
    const extTrack = [...track];
    for (let backStep = 0; backStep < 2; backStep++) {
      const firstNode = extTrack[0];
      const secondNode = extTrack[1];
      const fPrev = firstNode.frameIdx - 1;
      if (fPrev - stride < 0 || fPrev + stride >= frames.length) break;
      const dfFirst = Math.max(1, secondNode.frameIdx - firstNode.frameIdx);
      const vx0 = (secondNode.blob.x - firstNode.blob.x) / dfFirst;
      const vy0 = (secondNode.blob.y - firstNode.blob.y) / dfFirst;
      const spd0 = Math.hypot(vx0, vy0);
      // Motion appears slower in earlier frames when the ball flies toward the camera.
      const perspective = approaching ? 0.85 : 1.15;
      const predPx = firstNode.blob.x - vx0 * perspective;
      const predPy = firstNode.blob.y - vy0 * perspective;
      const searchR = Math.round(Math.max(14, Math.min(36, spd0 * 0.75 + 10)));
      const px0 = Math.max(minX, Math.round(predPx - searchR));
      const px1 = Math.min(maxX - 1, Math.round(predPx + searchR));
      const py0 = Math.max(minY, Math.round(predPy - searchR));
      const py1 = Math.min(maxY - 1, Math.round(predPy + searchR));
      const gCurr = frames[fPrev].gray;
      const gPrev = frames[fPrev - stride].gray;
      const gNext = frames[fPrev + stride].gray;
      let cnt = 0, sx = 0, sy = 0, bx0 = px1, bx1 = px0, by0 = py1, by1 = py0;
      for (let y = py0; y <= py1; y++) {
        const row = y * procWidth;
        for (let x = px0; x <= px1; x++) {
          const idx = row + x;
          const c = gCurr[idx], p = gPrev[idx], n = gNext[idx];
          const hit =
            firstNode.blob.polarity === 1
              ? c >= 90 && c - p >= 12 && c - n >= 12
              : p >= 165 && n >= 165 && c - p <= -14 && c - n <= -14;
          if (hit) {
            cnt++;
            sx += x;
            sy += y;
            if (x < bx0) bx0 = x;
            if (x > bx1) bx1 = x;
            if (y < by0) by0 = y;
            if (y > by1) by1 = y;
          }
        }
      }
      if (cnt >= 3 && cnt <= 650) {
        const nx = sx / cnt;
        const ny = sy / cnt;
        const nbw = bx1 - bx0 + 1;
        const nbh = by1 - by0 + 1;
        const dotBack = (firstNode.blob.x - nx) * vx0 + (firstNode.blob.y - ny) * vy0;
        const stepBack = Math.hypot(firstNode.blob.x - nx, firstNode.blob.y - ny);
        const newSpanMs = extTrack[extTrack.length - 1].timestampMs - frames[fPrev].timestampMs;
        const firstSize = equivalentBallDiameter(firstNode.blob.w, firstNode.blob.h);
        const recoveredSize = equivalentBallDiameter(nbw, nbh);
        const sizePlausible = approaching
          ? recoveredSize <= firstSize * 1.15 + 1
          : recoveredSize >= firstSize * 0.7;
        if (
          dotBack > 0 &&
          stepBack >= Math.max(1.5, spd0 * 0.45) &&
          stepBack <= Math.max(42, spd0 * 2.2) &&
          Math.hypot(nx - predPx, ny - predPy) <= searchR * 0.85 &&
          sizePlausible &&
          newSpanMs <= 900
        ) {
          extTrack.unshift({
            frameIdx: fPrev,
            timestampMs: frames[fPrev].timestampMs,
            blob: { x: nx, y: ny, w: nbw, h: nbh, area: cnt, brightness: 200, polarity: firstNode.blob.polarity },
          });
        } else {
          break;
        }
      } else {
        break;
      }
    }

    // Look for the last visible ball near the glove at its recorded frame time.
    const lastNode = extTrack[extTrack.length - 1];
    const prevNode = extTrack[extTrack.length - 2];
    for (let step = 1; step <= (recoverDroppedArrival ? 2 : 1); step++) {
      const fNext = lastNode.frameIdx + step;
      if (fNext - stride < 0 || fNext + stride >= frames.length) break;
      const dfLast = Math.max(1, lastNode.frameIdx - prevNode.frameIdx);
      const elapsedMs = frames[fNext].timestampMs - lastNode.timestampMs;
      const previousMs = lastNode.timestampMs - prevNode.timestampMs;
      if (recoverDroppedArrival && (elapsedMs > 100 || previousMs <= 0)) break;
      const factor = recoverDroppedArrival ? 0.85 * elapsedMs / previousMs : 0.85 / dfLast;
      const predNx = lastNode.blob.x + (lastNode.blob.x - prevNode.blob.x) * factor;
      const predNy = lastNode.blob.y + (lastNode.blob.y - prevNode.blob.y) * factor;
      const px0 = Math.max(minX, Math.round(predNx - 9));
      const px1 = Math.min(maxX - 1, Math.round(predNx + 9));
      const py0 = Math.max(minY, Math.round(predNy - 9));
      const py1 = Math.min(maxY - 1, Math.round(predNy + 9));
      const gCurr = frames[fNext].gray;
      const gPrev = frames[fNext - stride].gray;
      const gNext = frames[fNext + stride].gray;
      const minContrast = recoverDroppedArrival ? 11 : 14;
      let cnt = 0, sx = 0, sy = 0, bx0 = px1, bx1 = px0, by0 = py1, by1 = py0;
      for (let y = py0; y <= py1; y++) {
        const row = y * procWidth;
        for (let x = px0; x <= px1; x++) {
          const idx = row + x;
          const c = gCurr[idx], p = gPrev[idx], n = gNext[idx];
          const hit =
            lastNode.blob.polarity === 1
              ? c >= 100 && c - p >= minContrast && c - n >= minContrast
              : p >= 165 && n >= 165 && c - p <= -minContrast && c - n <= -minContrast;
          if (hit) {
            cnt++;
            sx += x;
            sy += y;
            if (x < bx0) bx0 = x;
            if (x > bx1) bx1 = x;
            if (y < by0) by0 = y;
            if (y > by1) by1 = y;
          }
        }
      }
      if (cnt >= 1 && cnt <= (recoverDroppedArrival ? 24 : 36)) {
        const nx = sx / cnt;
        const ny = sy / cnt;
        const nbw = bx1 - bx0 + 1;
        const nbh = by1 - by0 + 1;
        const stepX = (lastNode.blob.x - prevNode.blob.x) / dfLast;
        const stepY = (lastNode.blob.y - prevNode.blob.y) / dfLast;
        const dotFwd = (nx - lastNode.blob.x) * stepX + (ny - lastNode.blob.y) * stepY;
        const notGloveRecoil =
          equivalentBallDiameter(nbw, nbh) <= equivalentBallDiameter(lastNode.blob.w, lastNode.blob.h) * 1.8 + 2;
        if (dotFwd > 0 && notGloveRecoil &&
            Math.hypot(nx - predNx, ny - predNy) <= (recoverDroppedArrival ? 5.5 : 7.5)) {
          extTrack.push({
            frameIdx: fNext,
            timestampMs: frames[fNext].timestampMs,
            blob: {
              x: nx,
              y: ny,
              w: nbw,
              h: nbh,
              area: cnt,
              brightness: 160,
              polarity: lastNode.blob.polarity,
            },
          });
          break;
        }
      }
    }

    const sx = origWidth / procWidth;
    const sy = origHeight / procHeight;
    return extTrack.map((node) => ({
      x: node.blob.x * sx,
      y: node.blob.y * sy,
      width: Math.max(4, node.blob.w * sx),
      height: Math.max(4, node.blob.h * sy),
      confidence: 0.82,
      timestampMs: node.timestampMs,
    }));
  };
  const primary = toDetections(bestTrack);
  if (onAlternatives) {
    const shortlisted = [bestTrack, ...alternatives.filter(({ track }) => !sameArrival(track, bestTrack))
      .map(({ track }) => track)];
    const additionalTracks: BallDetection[][] = [];
    for (const track of shortlisted) {
      const normal = track === bestTrack ? primary : toDetections(track);
      const recovered = toDetections(track, true);
      const normalEnd = normal[normal.length - 1];
      const recoveredEnd = recovered[recovered.length - 1];
      if (recoveredEnd.timestampMs > normalEnd.timestampMs) additionalTracks.push(recovered);
      if (track !== bestTrack) additionalTracks.push(normal);
    }
    onAlternatives(additionalTracks);
  }
  return primary;
}
