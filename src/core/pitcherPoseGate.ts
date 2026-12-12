/**
 * 投手動作出手閘門（Web 版，與桌面 pitcher_pose_gate.py、iOS PitcherPoseGate.swift 同邏輯）
 *
 * 四階段：IDLE → WINDUP（抬腿 / 拉臂）→ RELEASE（投球手腕甩動峰值）→ FOLLOW_THROUGH
 * 規則：
 *  1. 出手 = 投球手腕速度（軀幹高度 / 秒）× 手腕高度加權 的局部峰值，且 ≥ 門檻。
 *  2. 出手前 1.2 秒內必須看到準備動作（抬腿或手臂移動）至少 3 個樣本，否則視為假出手。
 *  3. 兩次出手至少間隔 1.5 秒。
 *  4. 測速只接受 [出手 − 70ms, 出手 + 1150ms] 內的球點。
 *  5. 最近 2 秒完全看不到投手時，閘門放行（不擋測速）。
 */

// COCO 17 點索引
export const KP = {
  L_SHOULDER: 5,
  R_SHOULDER: 6,
  L_ELBOW: 7,
  R_ELBOW: 8,
  L_WRIST: 9,
  R_WRIST: 10,
  L_HIP: 11,
  R_HIP: 12,
  L_KNEE: 13,
  R_KNEE: 14,
  L_ANKLE: 15,
  R_ANKLE: 16,
} as const;

/** 17 個關鍵點，每點 [x, y, conf]（像素座標，y 向下） */
export type PoseKeypoints = ReadonlyArray<readonly [number, number, number]>;

/** Checks visible joints and limb segments without treating the entire pose bounding box as a person. */
export function isForegroundPitcherEndpoint(
  keypoints: PoseKeypoints | null,
  x: number,
  y: number,
  videoHeight: number,
): boolean {
  const joint = (i: number) => {
    const point = keypoints?.[i];
    return point && point[2] >= 0.25 ? point : undefined;
  };
  const shoulder = joint(5) ?? joint(6);
  const hip = joint(11) ?? joint(12);
  if (!shoulder || !hip) return false;
  const torso = Math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]);
  if (torso < videoHeight * 0.055) return false;
  const near = (a: number, b: number, radius: number) => {
    const p = joint(a), q = joint(b);
    if (!p || !q) return false;
    const dx = q[0] - p[0], dy = q[1] - p[1];
    const u = Math.max(0, Math.min(1, ((x - p[0]) * dx + (y - p[1]) * dy) / Math.max(1, dx * dx + dy * dy)));
    return Math.hypot(x - p[0] - u * dx, y - p[1] - u * dy) <= torso * radius;
  };
  return [0, 3, 4].some((index) => {
    const point = joint(index);
    return point && Math.hypot(x - point[0], y - point[1]) <= torso * 0.24;
  }) || [[5,11],[6,12],[11,13],[12,14],[13,15],[14,16],[15,15],[16,16]]
    .some(([a, b]) => near(a, b, 0.19));
}

export function isNearCatcherGlove(
  keypoints: PoseKeypoints | null,
  x: number,
  y: number,
  videoHeight: number,
  wristRadius = 0.55,
): boolean {
  const visible = (index: number) => {
    const point = keypoints?.[index];
    return point && point[2] >= 0.25 ? point : undefined;
  };
  const shoulder = visible(KP.L_SHOULDER) ?? visible(KP.R_SHOULDER);
  const hip = visible(KP.L_HIP) ?? visible(KP.R_HIP);
  if (!shoulder || !hip) return false;
  const torso = Math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]);
  if (torso < videoHeight * 0.055) return false;

  return [KP.L_WRIST, KP.R_WRIST].some((index) => {
    const wrist = visible(index);
    return wrist && Math.hypot(wrist[0] - x, wrist[1] - y) <= torso * wristRadius;
  });
}

/** The ball separates from the fingertips, which lie beyond the wrist keypoint. */
export function isNearPitcherRelease(
  keypoints: PoseKeypoints | null, x: number, y: number, videoHeight: number,
): boolean {
  if (!keypoints) return false;
  if (isNearCatcherGlove(keypoints, x, y, videoHeight, 0.24)) return true;

  return [[KP.L_ELBOW, KP.L_WRIST], [KP.R_ELBOW, KP.R_WRIST]].some(([elbowIndex, wristIndex]) => {
    const elbow = keypoints[elbowIndex];
    const wrist = keypoints[wristIndex];
    if (!elbow || !wrist || elbow[2] < 0.4 || wrist[2] < 0.4) return false;
    const dx = wrist[0] - elbow[0];
    const dy = wrist[1] - elbow[1];
    const forearm = Math.hypot(dx, dy);
    if (forearm < 4) return false;
    const along = Math.max(0, Math.min(0.7, ((x - wrist[0]) * dx + (y - wrist[1]) * dy) / (forearm * forearm)));
    const tolerance = Math.min(videoHeight * 0.024, Math.max(6, forearm * 0.42));
    return Math.hypot(x - wrist[0] - along * dx, y - wrist[1] - along * dy) <= tolerance;
  });
}

export function isOutsideForegroundPlayer(keypoints: PoseKeypoints | null, x: number, y: number): boolean {
  const visible = keypoints?.filter((point) => point[2] >= 0.25) ?? [];
  if (visible.length < 4) return false;
  const xs = visible.map((point) => point[0]);
  const ys = visible.map((point) => point[1]);
  const left = Math.min(...xs);
  const right = Math.max(...xs);
  const top = Math.min(...ys);
  const bottom = Math.max(...ys);
  // Use the visible full pose even when a bent pitcher has little projected torso height.
  const padding = Math.max(right - left, bottom - top) * 0.13;
  return x < left - padding || x > right + padding || y < top - padding || y > bottom + padding;
}

export function isDistantPitcherPose(
  candidate: PoseKeypoints | null, foreground: PoseKeypoints | null, videoHeight: number,
): candidate is PoseKeypoints {
  const torso = (points: PoseKeypoints | null) => {
    const shoulder = [points?.[5], points?.[6]].find((point) => point && point[2] >= 0.35);
    const hip = [points?.[11], points?.[12]].find((point) => point && point[2] >= 0.35);
    return shoulder && hip ? Math.hypot(shoulder[0] - hip[0], shoulder[1] - hip[1]) : 0;
  };
  const distantSize = torso(candidate);
  const foregroundSize = torso(foreground);
  return distantSize >= videoHeight * 0.015 && distantSize <= videoHeight * 0.14 &&
    (foregroundSize < videoHeight * 0.085 || distantSize <= foregroundSize * 0.68);
}

export interface PoseReleaseEvent {
  releaseMs: number;
  throwingHand: 'R' | 'L';
  score: number;
  wristX?: number;
  wristY?: number;
}

export function matchesDistantPitcherRelease(
  events: readonly PoseReleaseEvent[], timestampMs: number, x: number, y: number, shortSide: number,
): boolean {
  return events.some((event) =>
    timestampMs >= event.releaseMs - 100 && timestampMs <= event.releaseMs + 150 &&
    event.wristX !== undefined && event.wristY !== undefined &&
    Math.hypot(event.wristX - x, event.wristY - y) <= shortSide * 0.11,
  );
}

export interface PitcherExclusionSnapshot {
  ts: number;
  bodyBox?: { x0: number; y0: number; x1: number; y1: number };
  headPoint?: { x: number; y: number; torso: number };
  throwingWrist?: { x: number; y: number; torso: number };
  gloveWrist?: { x: number; y: number; torso: number };
}

interface Sample {
  ts: number;
  personSeen: boolean;
  rSpeed: number;
  lSpeed: number;
  rAbove: number;
  lAbove: number;
  kneeLift: number;
  rightWrist?: PoseKeypoints[number];
  leftWrist?: PoseKeypoints[number];
}

const MIN_CONF = 0.25;

export class PitcherPoseGate {
  static readonly WINDOW_BEFORE_MS = 70;
  static readonly WINDOW_AFTER_MS = 1150;
  static readonly RELEASE_SCORE_THRESHOLD = 2.0;
  static readonly WINDUP_LOOKBACK_MS = 1200;
  static readonly MIN_WINDUP_SAMPLES = 3;
  static readonly MIN_RELEASE_GAP_MS = 1500;
  static readonly POSE_AVAILABLE_MS = 2000;

  private samples: Sample[] = [];
  private lastKp: PoseKeypoints | null = null;
  private lastKpTs = -1;
  private lastPersonSeenTs = -1_000_000;
  private lastPantsBox: { x1: number; y1: number; x2: number; y2: number; torso: number; ts: number } | null = null;
  private lastHand: { wx: number; wy: number; torso: number; speed: number; ts: number } | null = null;
  private lastExclusion: PitcherExclusionSnapshot | null = null;
  releases: PoseReleaseEvent[] = [];

  reset(): void {
    this.samples = [];
    this.releases = [];
    this.lastKp = null;
    this.lastKpTs = -1;
    this.lastPersonSeenTs = -1_000_000;
    this.lastPantsBox = null;
    this.lastHand = null;
    this.lastExclusion = null;
  }

  /** 回傳最新一幀投手軀幹／球褲與手套排除盒（供 3 幀差分軌跡引擎使用） */
  getLatestExclusion(ts: number): PitcherExclusionSnapshot | null {
    if (!this.lastExclusion || Math.abs(ts - this.lastExclusion.ts) > 350) return null;
    return this.lastExclusion;
  }

  /** 過濾在強出手峰值前 3.5 秒內的微弱拉臂假峰 */
  getDominantReleases(): PoseReleaseEvent[] {
    if (this.releases.length <= 1) return [...this.releases];
    const strong = this.releases.filter((r) => r.score >= 3.5);
    const base = strong.length > 0 ? strong : this.releases;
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
  }

  /** Suggest buffered frames to inspect when inference is too sparse for a full windup. */
  findBufferedReleaseHint(afterMs: number, beforeMs: number): number | undefined {
    const score = (sample: Sample) => Math.max(
      sample.rAbove >= -0.25 ? sample.rSpeed : 0,
      sample.lAbove >= -0.25 ? sample.lSpeed : 0,
    );
    return this.samples.find((sample, index) => {
      if (sample.ts <= afterMs || sample.ts > beforeMs || index === 0 || index + 1 >= this.samples.length ||
          !sample.personSeen || score(sample) < 1.65) return false;
      const previous = this.samples[index - 1];
      const next = this.samples[index + 1];
      return sample.ts - previous.ts <= 650 && next.ts - sample.ts <= 650 &&
        score(sample) >= score(previous) && score(sample) > score(next) &&
        (sample.kneeLift >= 0.35 || previous.kneeLift >= 0.35 || score(previous) >= 0.8);
    })?.ts;
  }

  /**
   * 判斷球是否「還握在投手手上尚未投出」：
   * 若偵測點緊貼投球手腕（<= 0.24 軀幹高度）且尚未偵測到出手峰值／手腕高速甩動，
   * 回傳 true，阻止測速器在手把球投出去之前就提早開計或畫線。
   */
  isBallStillInHand(x: number, y: number, ts: number): boolean {
    const h = this.lastHand;
    if (!h || Math.abs(ts - h.ts) > 280) return false;
    const dist = Math.hypot(x - h.wx, y - h.wy);
    if (dist > h.torso * 0.24) return false;
    const recentRelease = this.releases.some((r) => ts >= r.releaseMs - 80 && ts <= r.releaseMs + 450);
    if (recentRelease || h.speed >= 3.2) return false;
    return true;
  }

  /**
   * 判斷偵測點是否落在前景投手的「球褲／腿部區域」（髖部到腳踝），
   * 用來封殺白球褲反光誤判為棒球（僅在未進入飛行軌跡或目標過大時啟用，不影響進壘尾段）。
   */
  isInsidePitcherPants(x: number, y: number, ts: number, boxSizePx = 0, trackLen = 0): boolean {
    const b = this.lastPantsBox;
    if (!b || Math.abs(ts - b.ts) > 400) return false;
    if (x < b.x1 || x > b.x2 || y < b.y1 || y > b.y2) return false;
    // 尚未形成飛行軌跡（前 3 幀內）或偵測框偏大（前景球褲亮斑）一律封殺
    return trackLen < 3 || boxSizePx >= b.torso * 0.14;
  }

  isPoseAvailable(nearMs: number): boolean {
    return Math.abs(nearMs - this.lastPersonSeenTs) <= PitcherPoseGate.POSE_AVAILABLE_MS;
  }

  isMeasurementAllowed(ts: number): boolean {
    if (!this.isPoseAvailable(ts) || this.releases.length === 0) return true;
    return this.releases.some(
      (r) => ts >= r.releaseMs - PitcherPoseGate.WINDOW_BEFORE_MS && ts <= r.releaseMs + PitcherPoseGate.WINDOW_AFTER_MS,
    );
  }

  /**
   * 依出手事件裁切「出手前」準備期雜點：
   * - 若有明確出手事件落在軌跡開頭附近或中段（[firstTs - 150ms, lastTs - 180ms]），
   *   裁掉 releaseMs - 70ms 之前還握在手上的幀，並完整保留出手後的飛行軌跡（絕不切斷進壘尾段）。
   * - 若看不到投手或該球未捕捉到對應出手峰值，交由物理軌跡引擎把關，絕不把真實飛行軌跡清空。
   */
  filter<T extends { timestampMs: number }>(detections: T[]): T[] {
    if (detections.length === 0 || this.releases.length === 0) return detections;
    const firstTs = detections[0].timestampMs;
    const lastTs = detections[detections.length - 1].timestampMs;
    if (!this.isPoseAvailable(firstTs) && !this.isPoseAvailable(lastTs)) {
      return detections;
    }
    const matching = this.releases.filter(
      (r) => r.releaseMs >= firstTs - 150 && r.releaseMs <= lastTs - 180,
    );
    if (matching.length === 0) return detections;
    const rel = matching[matching.length - 1];
    const kept = detections.filter(
      (d) => d.timestampMs >= rel.releaseMs - PitcherPoseGate.WINDOW_BEFORE_MS,
    );
    return kept.length >= 4 ? kept : detections;
  }

  /** 每次骨架推論後呼叫；kp 為 null 表示這幀看不到投手 */
  ingest(kp: PoseKeypoints | null, ts: number): PoseReleaseEvent | null {
    if (!kp || kp.length < 17) {
      this.samples.push({ ts, personSeen: false, rSpeed: 0, lSpeed: 0, rAbove: -1, lAbove: -1, kneeLift: 0 });
      this.lastKp = null;
      return this.trimAndDetect();
    }
    this.lastPersonSeenTs = ts;
    const ok = (i: number) => kp[i][2] > MIN_CONF;
    const midY = (a: number, b: number) => {
      const vals = [a, b].filter(ok).map((i) => kp[i][1]);
      return vals.length ? vals.reduce((s, v) => s + v, 0) / vals.length : null;
    };
    const shY = midY(KP.L_SHOULDER, KP.R_SHOULDER);
    const hpY = midY(KP.L_HIP, KP.R_HIP);
    const torso = shY !== null && hpY !== null ? Math.max(24, Math.abs(hpY - shY)) : 120;

    const rAbove = ok(KP.R_WRIST) && ok(KP.R_SHOULDER) ? (kp[KP.R_SHOULDER][1] - kp[KP.R_WRIST][1]) / torso : -1;
    const lAbove = ok(KP.L_WRIST) && ok(KP.L_SHOULDER) ? (kp[KP.L_SHOULDER][1] - kp[KP.L_WRIST][1]) / torso : -1;

    let kneeLift = 0;
    if (hpY !== null) {
      const knees = [KP.L_KNEE, KP.R_KNEE].filter(ok).map((i) => kp[i][1]);
      if (knees.length) {
        const highest = Math.min(...knees);
        kneeLift = Math.max(0, 1 - (highest - hpY) / Math.max(24, torso * 1.1));
      }
    }

    let rSpeed = 0;
    let lSpeed = 0;
    const prev = this.lastKp;
    if (prev && this.lastKpTs > 0) {
      const dt = Math.max(0.008, (ts - this.lastKpTs) / 1000);
      const sp = (w: number) =>
        kp[w][2] > MIN_CONF && prev[w][2] > MIN_CONF
          ? Math.min(18, Math.hypot(kp[w][0] - prev[w][0], kp[w][1] - prev[w][1]) / torso / dt)
          : 0;
      rSpeed = sp(KP.R_WRIST);
      lSpeed = sp(KP.L_WRIST);
    }
    this.lastKp = kp;
    this.lastKpTs = ts;
    // 更新最新投球手腕位置（供「球還在手上不開計」判斷）
    const useRight = rSpeed >= lSpeed ? ok(KP.R_WRIST) : !ok(KP.L_WRIST);
    const wIdx = useRight ? KP.R_WRIST : KP.L_WRIST;
    if (ok(wIdx) && torso >= 48) {
      this.lastHand = {
        wx: kp[wIdx][0],
        wy: kp[wIdx][1],
        torso,
        speed: useRight ? rSpeed : lSpeed,
        ts,
      };
    }
    // 更新前景投手球褲包圍盒（髖部到膝蓋／腳踝），供封殺白球褲誤報
    const lowerIds = [KP.L_HIP, KP.R_HIP, KP.L_KNEE, KP.R_KNEE, KP.L_ANKLE, KP.R_ANKLE].filter(ok);
    if (lowerIds.length >= 2 && hpY !== null && torso >= 48) {
      const xs = lowerIds.map((i) => kp[i][0]);
      const ys = lowerIds.map((i) => kp[i][1]);
      const padX = torso * 0.22;
      this.lastPantsBox = {
        x1: Math.min(...xs) - padX,
        y1: hpY - torso * 0.05,
        x2: Math.max(...xs) + padX,
        y2: Math.max(...ys) + torso * 0.12,
        torso,
        ts,
      };
    }
    // 更新完整軀幹／下半身／非投球手肘與頭部／雙手腕快照（頭部僅供末幀封殺，避免遮擋耳側出手瞬間）
    const gElbow = useRight ? 7 : 8;
    const bodyIds = [
      KP.L_SHOULDER, KP.R_SHOULDER, gElbow, KP.L_HIP, KP.R_HIP,
      KP.L_KNEE, KP.R_KNEE, KP.L_ANKLE, KP.R_ANKLE,
    ].filter(ok);
    const headIds = [0, 3, 4].filter(ok);
    const headPoint =
      headIds.length > 0
        ? {
            x: headIds.reduce((s, i) => s + kp[i][0], 0) / headIds.length,
            y: headIds.reduce((s, i) => s + kp[i][1], 0) / headIds.length,
            torso,
          }
        : undefined;
    const gIdx = useRight ? KP.L_WRIST : KP.R_WRIST;
    this.lastExclusion = {
      ts,
      bodyBox:
        bodyIds.length >= 3
          ? {
              x0: Math.min(...bodyIds.map((i) => kp[i][0])) - torso * 0.24,
              y0: Math.min(...bodyIds.map((i) => kp[i][1])) - torso * 0.1,
              x1: Math.max(...bodyIds.map((i) => kp[i][0])) + torso * 0.24,
              y1: Math.max(...bodyIds.map((i) => kp[i][1])) + torso * 0.16,
            }
          : undefined,
      headPoint,
      throwingWrist: ok(wIdx) ? { x: kp[wIdx][0], y: kp[wIdx][1], torso } : undefined,
      gloveWrist: ok(gIdx) ? { x: kp[gIdx][0], y: kp[gIdx][1], torso } : undefined,
    };
    this.samples.push({
      ts, personSeen: true, rSpeed, lSpeed, rAbove, lAbove, kneeLift,
      rightWrist: ok(KP.R_WRIST) ? kp[KP.R_WRIST] : undefined,
      leftWrist: ok(KP.L_WRIST) ? kp[KP.L_WRIST] : undefined,
    });
    return this.trimAndDetect();
  }

  private trimAndDetect(): PoseReleaseEvent | null {
    const last = this.samples[this.samples.length - 1];
    if (last) {
      this.samples = this.samples.filter((s) => last.ts - s.ts <= 4000);
      this.releases = this.releases.filter((r) => last.ts - r.releaseMs <= 8000);
    }
    const n = this.samples.length;
    if (n < 5) return null;

    let rE = 0;
    let lE = 0;
    for (const s of this.samples) {
      rE += s.rSpeed * (s.rAbove > 0.05 ? 1.2 : 0.3);
      lE += s.lSpeed * (s.lAbove > 0.05 ? 1.2 : 0.3);
    }
    const useR = rE >= lE;
    const speed = (i: number) => (useR ? this.samples[i].rSpeed : this.samples[i].lSpeed);
    const above = (i: number) => (useR ? this.samples[i].rAbove : this.samples[i].lAbove);
    const smooth = (i: number) => {
      const lo = Math.max(0, i - 1);
      const hi = Math.min(n - 1, i + 1);
      let sum = 0;
      for (let k = lo; k <= hi; k++) sum += speed(k);
      return sum / (hi - lo + 1);
    };
    const score = (i: number) => {
      const a = above(i);
      const s = smooth(i);
      if (a <= -0.25) return s * 0.2;
      return s * (1 + Math.max(-0.4, Math.min(1, a + 0.15)));
    };

    // 倒數第 2 個樣本為局部峰值（下一個樣本確認）
    const c = n - 2;
    const sc = score(c);
    if (sc < PitcherPoseGate.RELEASE_SCORE_THRESHOLD || sc < score(c - 1) || sc <= score(c + 1)) return null;
    const peakTs = this.samples[c].ts;
    // 準備動作守門（需在取代舊峰之前驗證，避免無準備動作假峰蓋掉真出手）
    let windup = 0;
    for (let i = 0; i < c - 1; i++) {
      const s = this.samples[i];
      if (!s.personSeen || peakTs - s.ts > PitcherPoseGate.WINDUP_LOOKBACK_MS) continue;
      if (s.kneeLift > 0.35 || smooth(i) > 0.8) windup++;
    }
    if (windup < PitcherPoseGate.MIN_WINDUP_SAMPLES) return null;

    const wrist = useR ? this.samples[c].rightWrist : this.samples[c].leftWrist;
    const ev: PoseReleaseEvent = {
      releaseMs: peakTs,
      throwingHand: useR ? 'R' : 'L',
      score: sc,
      wristX: wrist?.[0],
      wristY: wrist?.[1],
    };

    const lastRel = this.releases[this.releases.length - 1];
    if (lastRel && peakTs - lastRel.releaseMs < PitcherPoseGate.MIN_RELEASE_GAP_MS) {
      // 若 1.5 秒內出現明顯更強的真正甩臂出手峰值（例如 35.0 vs 先前舉手 2.1），直接取代舊假峰
      if (sc > lastRel.score * 1.25) {
        this.releases[this.releases.length - 1] = ev;
        return ev;
      }
      return null;
    }

    this.releases.push(ev);
    return ev;
  }
}

/**
 * 解析 YOLO11n-pose ONNX 輸出 [1, 56, N]（4 box + 1 conf + 17×3 kps），挑出投手（大、靠中央）。
 * 回傳像素座標（已從 letterbox 映射回原圖）。
 */
export function parsePitcherPose(
  data: Float32Array,
  anchors: number,
  map: { padX: number; padY: number; scale: number; origW: number; origH: number },
  minConf = 0.3,
  distantPitcher = false,
): PoseKeypoints | null {
  const { padX, padY, scale, origW, origH } = map;
  let foregroundHeight = 0;
  if (distantPitcher) {
    for (let i = 0; i < anchors; i++) {
      if (data[4 * anchors + i] >= minConf) {
        foregroundHeight = Math.max(foregroundHeight, data[3 * anchors + i] / scale);
      }
    }
  }
  let bestIdx = -1;
  let bestScore = -1;
  for (let i = 0; i < anchors; i++) {
    const conf = data[4 * anchors + i];
    if (conf < minConf) continue;
    const bw = data[2 * anchors + i] / scale;
    const bh = data[3 * anchors + i] / scale;
    const cx = (data[i] - padX) / scale;
    const cy = (data[anchors + i] - padY) / scale;
    if (bh / origH < (distantPitcher ? 0.065 : 0.16) || cy / origH < 0.15 || cy / origH > 0.9) continue;
    if (distantPitcher && (bh > foregroundHeight * 0.65 || cy / origH > 0.67 ||
        cx / origW < 0.2 || cx / origW > 0.8)) continue;
    const centerBias = Math.max(0.2, 1 - Math.abs(cx / origW - 0.48) * 1.4);
    const s = ((bw * bh) / (origW * origH)) * centerBias * conf;
    if (s > bestScore) {
      bestScore = s;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return null;
  const kps: [number, number, number][] = [];
  for (let k = 0; k < 17; k++) {
    const base = 5 + k * 3;
    kps.push([
      (data[base * anchors + bestIdx] - padX) / scale,
      (data[(base + 1) * anchors + bestIdx] - padY) / scale,
      data[(base + 2) * anchors + bestIdx],
    ]);
  }
  return kps;
}
