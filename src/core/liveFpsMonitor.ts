import { getBloodCore } from './bloodCoreBridge';

export interface FpsTelemetry {
  /** 请求的目标帧率，默认 60（或高速模式 120） */
  targetFps: number;
  /** 基于最近 >= 10 帧真实 timestamp 间隔中位数计算的实测 FPS（样本不足时为 0） */
  measuredFps: number;
  /** 实测帧率是否低于目标的 85%（measuredFps > 0 && measuredFps < targetFps * 0.85） */
  isBelowTarget: boolean;
}

/**
 * 真实相机帧率滑窗监视器。
 * 忽略单帧卡顿/异常跳变，基于最近 >= 10 帧真实 timestamp 间隔的中位数评估实测 FPS。
 */
export class LiveFpsMonitor {
  private targetFps: number;
  private readonly maxIntervals: number;
  private lastTimestampMs: number | null = null;
  private readonly intervalsMs: number[] = [];
  private totalIntervalsRecorded = 0;
  private consecutiveSlowFrames = 0;

  constructor(targetFps = 60, windowSize = 30) {
    this.targetFps = Number.isFinite(targetFps) && targetFps > 0 ? targetFps : 60;
    this.maxIntervals = Math.max(9, Math.round(windowSize));
  }

  /** 更新目标帧率（例如从 60 切换为 120 或硬件上限） */
  setTargetFps(targetFps: number): void {
    if (Number.isFinite(targetFps) && targetFps > 0) {
      this.targetFps = targetFps;
    }
  }

  /** 重置状态（切源或重启相机流时调用） */
  reset(): void {
    this.lastTimestampMs = null;
    this.intervalsMs.length = 0;
    this.totalIntervalsRecorded = 0;
    this.consecutiveSlowFrames = 0;
  }

  /** 记录一帧真实展示/捕获时间戳（毫秒），返回最新 FPS 遥测状态 */
  recordFrame(timestampMs: number): FpsTelemetry {
    if (!Number.isFinite(timestampMs)) {
      return this.getTelemetry();
    }
    if (this.lastTimestampMs !== null) {
      const dt = timestampMs - this.lastTimestampMs;
      // 忽略重复帧 (<= 1ms) 及切后台等超长脉冲 (> 5000ms)
      if (dt > 1 && dt <= 5000) {
        if (dt > 500) {
          this.consecutiveSlowFrames++;
          // 正常纳入 dt <= 2500；若持续低帧率 (> 2 帧连续慢帧)，即使 2500 < dt <= 5000 也纳入并衰减旧高速残留
          if (dt <= 2500 || this.consecutiveSlowFrames >= 2) {
            this.intervalsMs.push(dt);
            this.totalIntervalsRecorded++;
            if (this.consecutiveSlowFrames >= 2 && this.intervalsMs.length > this.consecutiveSlowFrames + 1) {
              // 淘汰早已过时的高速历史样本，避免 60fps 滑窗残影导致 < 2fps 降帧假报 60fps
              this.intervalsMs.splice(0, this.intervalsMs.length - this.consecutiveSlowFrames - 1);
            }
          }
        } else {
          this.consecutiveSlowFrames = 0;
          this.intervalsMs.push(dt);
          this.totalIntervalsRecorded++;
        }
        if (this.intervalsMs.length > this.maxIntervals) {
          this.intervalsMs.shift();
        }
      } else if (dt > 5000) {
        // 单次长暂停/切后台不污染窗口，重置慢帧连续计数
        this.consecutiveSlowFrames = 0;
      }
    }
    this.lastTimestampMs = timestampMs;
    return this.getTelemetry();
  }

  /** 获取当前实测 FPS 遥测状态 */
  getTelemetry(): FpsTelemetry {
    // 启动阶段至少需要 10 帧（即 >= 9 个有效帧间隔）才给出实测值；
    // 进入持续慢帧衰减后只保留最近慢帧样本，允许 >= 2 个样本实时反映低帧率
    if (this.totalIntervalsRecorded < 9 || this.intervalsMs.length === 0) {
      return {
        targetFps: this.targetFps,
        measuredFps: 0,
        isBelowTarget: false,
      };
    }

    const blood = getBloodCore();
    if (blood) {
      const ev = blood.evaluateFpsTelemetry(this.intervalsMs, this.totalIntervalsRecorded, this.targetFps);
      return {
        targetFps: this.targetFps,
        measuredFps: ev.measuredFps,
        isBelowTarget: ev.isBelowTarget,
      };
    }

    const sorted = [...this.intervalsMs].sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    const medianDt =
      sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) * 0.5;
    const rawFps = 1000 / Math.max(1, medianDt);
    const measuredFps = Number(rawFps.toFixed(1));
    const isBelowTarget = measuredFps > 0 && measuredFps < this.targetFps * 0.85;

    return {
      targetFps: this.targetFps,
      measuredFps,
      isBelowTarget,
    };
  }
}
