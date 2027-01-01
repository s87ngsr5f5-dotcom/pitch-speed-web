/**
 * Blood (`pitch-core/`) WebAssembly 核心引擎桥接层。
 *
 * - 编译产物：`public/wasm/pitch_core.wasm`（由 Blood v0.0.30 编译为 freestanding `wasm32-unknown-unknown` `cdylib`，
 *   零 `unsafe`、零 host imports）。
 * - 内存管理：复用固定/按需扩容的 linear memory scratch buffer，避免在 60/120fps 逐帧循环中产生频繁分配与 GC；
 *   每次 `blood_alloc` 扩容后均自动刷新 TypedArray 视图以兼容 `memory.grow`。
 * - 优雅降级：首帧 Wasm 尚未完成异步 fetch 时自动返回 `null`，调用方无缝使用原 TypeScript 逻辑，绝不阻塞 UI。
 */

export const BLOOD_CORE_MAGIC = 0x5043_0001;

export interface BloodDiffBlob {
  x: number;
  y: number;
  w: number;
  h: number;
  area: number;
  brightness: number;
  polarity: 1 | -1;
}

export interface BloodQuadraticFit {
  meanErr: number;
  maxErr: number;
  ayCurv: number;
}

export interface BloodVideoFlight {
  averageKmh: number;
  flightSeconds: number;
}

export interface BloodWorldSpeed {
  speedKmh: number;
  speedMph: number;
  flightTimeMs: number;
  confidenceScore: number;
}

export interface BloodCheckpointFlight {
  averageKmh: number;
  minKmh: number;
  maxKmh: number;
  releaseTimestampMs: number;
  arrivalTimestampMs: number;
}

export interface BloodFpsEval {
  measuredFps: number;
  isBelowTarget: boolean;
}

interface BloodWasmExports {
  memory: WebAssembly.Memory;
  __wasm_call_ctors?: () => void;
  blood_alloc: (len: number, align: number) => number;
  blood_free: (ptr: number, len: number) => void;
  pc_root: (flag: number) => number;
  pc_equivalent_ball_diameter: (width: number, height: number) => number;
  pc_spatial_cell_bin: (x: number, y: number, binSize: number) => number;
  pc_is_flight_corridor_ball: (
    x: number,
    y: number,
    width: number,
    height: number,
    videoWidth: number,
    videoHeight: number,
    hasRegion: number,
    maxAspect: number,
  ) => number;
  pc_measure_video_flight: (
    releaseSec: number,
    arrivalSec: number,
    distanceM: number,
    timeExpansion: number,
    outPtr: number,
    outLen: number,
  ) => number;
  pc_fit_quadratic_residual: (
    xsPtr: number,
    xsLen: number,
    ysPtr: number,
    ysLen: number,
    tsPtr: number,
    tsLen: number,
    outPtr: number,
    outLen: number,
  ) => number;
  pc_compute_world_speed: (
    xsPtr: number,
    xsLen: number,
    ysPtr: number,
    ysLen: number,
    tsPtr: number,
    tsLen: number,
    confsPtr: number,
    confsLen: number,
    minSamples: number,
    gravityMps2: number,
    airDragComp: number,
    minKmh: number,
    maxKmh: number,
    outPtr: number,
    outLen: number,
  ) => number;
  pc_measure_checkpoint_flight: (
    xsPtr: number,
    xsLen: number,
    ysPtr: number,
    ysLen: number,
    tsPtr: number,
    tsLen: number,
    boxPtr: number,
    boxLen: number,
    outPtr: number,
    outLen: number,
  ) => number;
  pc_is_camera_steady: (
    prevPtr: number,
    prevLen: number,
    currPtr: number,
    currLen: number,
    nextPtr: number,
    nextLen: number,
    procW: number,
    procH: number,
    relaxed: number,
  ) => number;
  pc_is_border_steady: (
    prevPtr: number,
    prevLen: number,
    currPtr: number,
    currLen: number,
    w: number,
    h: number,
    maxRatio: number,
  ) => number;
  pc_has_approaching_perspective: (
    xsPtr: number,
    xsLen: number,
    ysPtr: number,
    ysLen: number,
    tsPtr: number,
    tsLen: number,
    sizesPtr: number,
    sizesLen: number,
  ) => number;
  pc_extract_diff_blobs: (
    prevPtr: number,
    prevLen: number,
    currPtr: number,
    currLen: number,
    nextPtr: number,
    nextLen: number,
    cfgPtr: number,
    cfgLen: number,
    outPtr: number,
    outLen: number,
  ) => number;
  pc_validate_yolo_fast_path: (
    xsPtr: number,
    xsLen: number,
    ysPtr: number,
    ysLen: number,
    vw: number,
    vh: number,
    hitGloveStop: number,
  ) => number;
  pc_is_duplicate_pitch_window: (
    catchMs: number,
    releaseMs: number,
    lastCatchMs: number,
    lastReleaseMs: number,
    windowMs: number,
  ) => number;
  pc_evaluate_fps_telemetry: (
    intervalsPtr: number,
    intervalsLen: number,
    totalRecorded: number,
    targetFps: number,
    outPtr: number,
    outLen: number,
  ) => number;
}

interface ScratchSlot {
  ptr: number;
  cap: number;
  align: number;
}

const MAX_BLOBS_PER_FRAME = 512;

export class BloodCoreRuntime {
  private readonly ex: BloodWasmExports;
  private readonly u8Slots: ScratchSlot[] = [
    { ptr: 0, cap: 0, align: 16 },
    { ptr: 0, cap: 0, align: 16 },
    { ptr: 0, cap: 0, align: 16 },
  ];
  private readonly f64Slots: ScratchSlot[] = [
    { ptr: 0, cap: 0, align: 8 },
    { ptr: 0, cap: 0, align: 8 },
    { ptr: 0, cap: 0, align: 8 },
    { ptr: 0, cap: 0, align: 8 },
    { ptr: 0, cap: 0, align: 8 },
  ];
  private readonly u32CfgSlot: ScratchSlot = { ptr: 0, cap: 0, align: 4 };
  private readonly outF64Slot: ScratchSlot = { ptr: 0, cap: 0, align: 8 };

  constructor(instance: WebAssembly.Instance) {
    const ex = instance.exports as unknown as BloodWasmExports;
    if (typeof ex.__wasm_call_ctors === 'function') {
      ex.__wasm_call_ctors();
    }
    const magic = ex.pc_root(0) >>> 0;
    if (magic !== BLOOD_CORE_MAGIC) {
      throw new Error(`Blood core magic mismatch: 0x${magic.toString(16)}`);
    }
    this.ex = ex;
  }

  private ensureSlot(slot: ScratchSlot, neededBytes: number): number {
    const req = Math.max(16, neededBytes);
    if (slot.cap >= req && slot.ptr !== 0) return slot.ptr;
    if (slot.ptr !== 0) {
      this.ex.blood_free(slot.ptr, slot.cap);
      slot.ptr = 0;
      slot.cap = 0;
    }
    const allocBytes = Math.max(req, 64);
    const ptr = this.ex.blood_alloc(allocBytes, slot.align) >>> 0;
    if (ptr === 0) {
      throw new Error(`Blood Wasm blood_alloc(${allocBytes}) failed`);
    }
    slot.ptr = ptr;
    slot.cap = allocBytes;
    return ptr;
  }

  private writeU8(slotIdx: number, src: Uint8Array): number {
    const ptr = this.ensureSlot(this.u8Slots[slotIdx], src.byteLength);
    new Uint8Array(this.ex.memory.buffer, ptr, src.byteLength).set(src);
    return ptr;
  }

  private writeF64(slotIdx: number, src: ArrayLike<number>): number {
    const byteLen = src.length * 8;
    const ptr = this.ensureSlot(this.f64Slots[slotIdx], byteLen);
    const view = new Float64Array(this.ex.memory.buffer, ptr, src.length);
    for (let i = 0; i < src.length; i++) view[i] = src[i];
    return ptr;
  }

  equivalentBallDiameter(width: number, height: number): number {
    return this.ex.pc_equivalent_ball_diameter(width, height);
  }

  spatialCellBin(x: number, y: number, binSize = 14): number {
    return this.ex.pc_spatial_cell_bin(x, y, binSize) | 0;
  }

  isFlightCorridorBall(
    x: number,
    y: number,
    width: number,
    height: number,
    videoWidth: number,
    videoHeight: number,
    hasRegion: boolean,
    maxAspect = 4.5,
  ): boolean {
    return (
      this.ex.pc_is_flight_corridor_ball(
        x,
        y,
        width,
        height,
        videoWidth,
        videoHeight,
        hasRegion ? 1 : 0,
        maxAspect,
      ) !== 0
    );
  }

  measureVideoFlight(
    releaseSeconds: number,
    arrivalSeconds: number,
    distanceMeters: number,
    timeExpansion = 1,
  ): BloodVideoFlight | null {
    const outPtr = this.ensureSlot(this.outF64Slot, 2 * 8);
    const ok = this.ex.pc_measure_video_flight(
      releaseSeconds,
      arrivalSeconds,
      distanceMeters,
      timeExpansion,
      outPtr,
      2,
    );
    if (!ok) return null;
    const out = new Float64Array(this.ex.memory.buffer, outPtr, 2);
    return { averageKmh: out[0], flightSeconds: out[1] };
  }

  fitQuadraticResidual(xs: ArrayLike<number>, ys: ArrayLike<number>, ts: ArrayLike<number>): BloodQuadraticFit {
    const n = xs.length;
    if (n < 4) return { meanErr: 999, maxErr: 999, ayCurv: 0 };
    const px = this.writeF64(0, xs);
    const py = this.writeF64(1, ys);
    const pt = this.writeF64(2, ts);
    const outPtr = this.ensureSlot(this.outF64Slot, 3 * 8);
    const ok = this.ex.pc_fit_quadratic_residual(px, n, py, ys.length, pt, ts.length, outPtr, 3);
    if (!ok) return { meanErr: 999, maxErr: 999, ayCurv: 0 };
    const out = new Float64Array(this.ex.memory.buffer, outPtr, 3);
    return { meanErr: out[0], maxErr: out[1], ayCurv: out[2] };
  }

  computeWorldSpeed(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    ts: ArrayLike<number>,
    confs: ArrayLike<number>,
    minSamples: number,
    gravityMps2: number,
    airDragCompensation: number,
    minPlausibleKmh: number,
    maxPlausibleKmh: number,
  ): BloodWorldSpeed | null {
    const n = xs.length;
    if (n < minSamples) return null;
    const px = this.writeF64(0, xs);
    const py = this.writeF64(1, ys);
    const pt = this.writeF64(2, ts);
    const pc = this.writeF64(3, confs);
    const outPtr = this.ensureSlot(this.outF64Slot, 4 * 8);
    const ok = this.ex.pc_compute_world_speed(
      px,
      n,
      py,
      ys.length,
      pt,
      ts.length,
      pc,
      confs.length,
      minSamples,
      gravityMps2,
      airDragCompensation,
      minPlausibleKmh,
      maxPlausibleKmh,
      outPtr,
      4,
    );
    if (!ok) return null;
    const out = new Float64Array(this.ex.memory.buffer, outPtr, 4);
    return {
      speedKmh: out[0],
      speedMph: out[1],
      flightTimeMs: out[2],
      confidenceScore: out[3],
    };
  }

  measureCheckpointFlight(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    ts: ArrayLike<number>,
    boxParams: readonly [number, number, number, number, number, number, number, number, number, number, number],
  ): BloodCheckpointFlight | null {
    const n = xs.length;
    if (n < 2) return null;
    const px = this.writeF64(0, xs);
    const py = this.writeF64(1, ys);
    const pt = this.writeF64(2, ts);
    const pb = this.writeF64(3, boxParams);
    const outPtr = this.ensureSlot(this.outF64Slot, 5 * 8);
    const ok = this.ex.pc_measure_checkpoint_flight(px, n, py, ys.length, pt, ts.length, pb, 11, outPtr, 5);
    if (!ok) return null;
    const out = new Float64Array(this.ex.memory.buffer, outPtr, 5);
    return {
      averageKmh: out[0],
      minKmh: out[1],
      maxKmh: out[2],
      releaseTimestampMs: out[3],
      arrivalTimestampMs: out[4],
    };
  }

  isCameraSteady(
    prev: Uint8Array,
    curr: Uint8Array,
    next: Uint8Array,
    procWidth: number,
    procHeight: number,
    relaxed = false,
  ): boolean {
    const p0 = this.writeU8(0, prev);
    const p1 = this.writeU8(1, curr);
    const p2 = this.writeU8(2, next);
    return (
      this.ex.pc_is_camera_steady(
        p0,
        prev.byteLength,
        p1,
        curr.byteLength,
        p2,
        next.byteLength,
        procWidth >>> 0,
        procHeight >>> 0,
        relaxed ? 1 : 0,
      ) !== 0
    );
  }

  isBorderSteady(
    prev: Uint8Array,
    curr: Uint8Array,
    width: number,
    height: number,
    maxRatio = 0.1,
  ): boolean {
    const p0 = this.writeU8(0, prev);
    const p1 = this.writeU8(1, curr);
    return (
      this.ex.pc_is_border_steady(p0, prev.byteLength, p1, curr.byteLength, width >>> 0, height >>> 0, maxRatio) !== 0
    );
  }

  hasApproachingPerspective(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    ts: ArrayLike<number>,
    sizes: ArrayLike<number>,
  ): boolean {
    const n = xs.length;
    if (n < 6) return false;
    const px = this.writeF64(0, xs);
    const py = this.writeF64(1, ys);
    const pt = this.writeF64(2, ts);
    const ps = this.writeF64(3, sizes);
    return this.ex.pc_has_approaching_perspective(px, n, py, ys.length, pt, ts.length, ps, sizes.length) !== 0;
  }

  extractDiffBlobs(
    prev: Uint8Array,
    curr: Uint8Array,
    next: Uint8Array,
    procWidth: number,
    procHeight: number,
    scanX0: number,
    scanY0: number,
    scanX1: number,
    scanY1: number,
    maxDim: number,
    maxRoundDim: number,
    maxStreakShortDim: number,
    maxArea: number,
    relaxed: boolean,
  ): BloodDiffBlob[] {
    const p0 = this.writeU8(0, prev);
    const p1 = this.writeU8(1, curr);
    const p2 = this.writeU8(2, next);
    const cfgPtr = this.ensureSlot(this.u32CfgSlot, 11 * 4);
    new Uint32Array(this.ex.memory.buffer, cfgPtr, 11).set([
      procWidth >>> 0,
      procHeight >>> 0,
      Math.max(0, scanX0) >>> 0,
      Math.max(0, scanY0) >>> 0,
      Math.max(0, scanX1) >>> 0,
      Math.max(0, scanY1) >>> 0,
      maxDim >>> 0,
      maxRoundDim >>> 0,
      maxStreakShortDim >>> 0,
      maxArea >>> 0,
      relaxed ? 1 : 0,
    ]);
    const outFloats = MAX_BLOBS_PER_FRAME * 7;
    const outPtr = this.ensureSlot(this.outF64Slot, outFloats * 8);
    const count =
      this.ex.pc_extract_diff_blobs(
        p0,
        prev.byteLength,
        p1,
        curr.byteLength,
        p2,
        next.byteLength,
        cfgPtr,
        11,
        outPtr,
        outFloats,
      ) >>> 0;
    const out = new Float64Array(this.ex.memory.buffer, outPtr, count * 7);
    const blobs: BloodDiffBlob[] = new Array(count);
    for (let i = 0; i < count; i++) {
      const base = i * 7;
      blobs[i] = {
        x: out[base],
        y: out[base + 1],
        w: out[base + 2],
        h: out[base + 3],
        area: out[base + 4],
        brightness: out[base + 5],
        polarity: out[base + 6] >= 0 ? 1 : -1,
      };
    }
    return blobs;
  }

  validateYoloFastPath(
    xs: ArrayLike<number>,
    ys: ArrayLike<number>,
    videoWidth: number,
    videoHeight: number,
    hitGloveStop: boolean,
  ): number {
    const n = xs.length;
    if (n === 0) return 1;
    const px = this.writeF64(0, xs);
    const py = this.writeF64(1, ys);
    return (
      this.ex.pc_validate_yolo_fast_path(px, n, py, ys.length, videoWidth, videoHeight, hitGloveStop ? 1 : 0) >>> 0
    );
  }

  isDuplicatePitchWindow(
    catchMs: number,
    releaseMs: number,
    lastCatchMs: number,
    lastReleaseMs: number,
    windowMs: number,
  ): boolean {
    return this.ex.pc_is_duplicate_pitch_window(catchMs, releaseMs, lastCatchMs, lastReleaseMs, windowMs) !== 0;
  }

  evaluateFpsTelemetry(intervalsMs: ArrayLike<number>, totalRecorded: number, targetFps: number): BloodFpsEval {
    if (intervalsMs.length === 0) return { measuredFps: 0, isBelowTarget: false };
    const pi = this.writeF64(0, intervalsMs);
    const outPtr = this.ensureSlot(this.outF64Slot, 2 * 8);
    this.ex.pc_evaluate_fps_telemetry(pi, intervalsMs.length, totalRecorded >>> 0, targetFps, outPtr, 2);
    const out = new Float64Array(this.ex.memory.buffer, outPtr, 2);
    return { measuredFps: out[0], isBelowTarget: out[1] !== 0 };
  }
}

let activeRuntime: BloodCoreRuntime | null = null;
let initPromise: Promise<boolean> | null = null;

/** 返回当前已就绪的 Blood Wasm 核心运行时实例（未完成初始化时返回 null）。 */
export function getBloodCore(): BloodCoreRuntime | null {
  return activeRuntime;
}

/** 同步从已知字节加载 Blood Wasm（适用于单元测试与服务端环境）。 */
export function initBloodCoreFromBytes(bytes: ArrayBuffer | Uint8Array): BloodCoreRuntime {
  const buf = bytes instanceof Uint8Array ? new Uint8Array(bytes) : new Uint8Array(bytes.slice(0));
  const mod = new WebAssembly.Module(buf);
  const inst = new WebAssembly.Instance(mod, {});
  activeRuntime = new BloodCoreRuntime(inst);
  return activeRuntime;
}

/** 异步加载并激活 Blood Wasm 核心引擎（浏览器 PWA 自动解析 BASE_URL/wasm/pitch_core.wasm）。 */
export function initBloodCore(wasmUrl?: string): Promise<boolean> {
  if (activeRuntime) return Promise.resolve(true);
  if (initPromise) return initPromise;

  initPromise = (async () => {
    try {
      const base = (typeof import.meta !== 'undefined' && import.meta.env?.BASE_URL) || './';
      const url = wasmUrl ?? `${base.endsWith('/') ? base : `${base}/`}wasm/pitch_core.wasm`;
      if (typeof fetch !== 'function') return false;
      const resp = await fetch(url);
      if (!resp.ok) return false;
      const bytes = await resp.arrayBuffer();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      activeRuntime = new BloodCoreRuntime(instance);
      return true;
    } catch {
      return false;
    } finally {
      if (!activeRuntime) initPromise = null;
    }
  })();

  return initPromise;
}

/** 仅用于测试重置单例状态。 */
export function resetBloodCoreForTesting(): void {
  activeRuntime = null;
  initPromise = null;
}
