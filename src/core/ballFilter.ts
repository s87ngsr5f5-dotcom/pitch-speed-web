import { BallDetection } from '../types';
import { getBloodCore } from './bloodCoreBridge';

export interface BallFilterOptions {
  /** 允许的最大长宽比，默认 4.5 以覆盖高速运动模糊拖影 */
  maxAspect?: number;
  /** 已知静态背景格集合（由 spatialCellBin 生成），高长宽比模糊球必须通过静态背景抑制 */
  staticBins?: ReadonlySet<number>;
  /** 空间分箱边长（像素），默认 14 */
  binSize?: number;
}

/**
 * 计算棒球的等效直径（几何平均直径）。
 * 对无模糊球（width ≈ height）与原直径一致；对运动模糊拉长球可避免单轴拖影拉大假透视比例，
 * 也能避免仅用短边 min(w, h) 导致近端拉长球被低估而误杀深度轨迹。
 */
export function equivalentBallDiameter(width: number, height: number): number {
  const blood = getBloodCore();
  if (blood) return blood.equivalentBallDiameter(width, height);
  const w = Math.max(1, width);
  const h = Math.max(1, height);
  return Math.sqrt(w * h);
}

/**
 * 将检测框中心映射为 14px（默认）空间网格整数编码，用于静态背景抑制。
 */
export function spatialCellBin(det: Pick<BallDetection, 'x' | 'y'>, binSize = 14): number {
  const blood = getBloodCore();
  if (blood) return blood.spatialCellBin(det.x, det.y, binSize);
  return (Math.floor(det.x / binSize) << 16) | (Math.floor(det.y / binSize) & 0xffff);
}

/**
 * 统一的飞行走廊球体候选过滤（覆盖正常球与高速运动模糊拉长球）。
 * - 允许长宽比放宽至 maxAspect（默认 4.5）
 * - 当 2.4 < aspect <= maxAspect 时，额外要求短边 <= vw * 0.045 且非静态背景格，防止灯管/白线误入
 * - 无自定义 ROI 时，限制球体纵向位于飞行走廊 0.08 <= y / vh <= 0.78
 */
export function isFlightCorridorBall(
  det: Pick<BallDetection, 'x' | 'y' | 'width' | 'height'>,
  videoWidth: number,
  videoHeight: number,
  hasRegion: boolean,
  options?: BallFilterOptions,
): boolean {
  if (videoWidth <= 0 || videoHeight <= 0) return false;
  if (!(det.width > 0 && det.height > 0)) return false;
  if (!(det.x >= 0 && det.x < videoWidth && det.y >= 0 && det.y < videoHeight)) return false;

  if (options?.staticBins) {
    const bin = spatialCellBin(det, options.binSize ?? 14);
    if (options.staticBins.has(bin)) return false;
  }

  const blood = getBloodCore();
  if (blood) {
    return blood.isFlightCorridorBall(
      det.x,
      det.y,
      det.width,
      det.height,
      videoWidth,
      videoHeight,
      hasRegion,
      options?.maxAspect ?? 4.5,
    );
  }

  const bw = Math.max(1, det.width);
  const bh = Math.max(1, det.height);
  const maxAspect = options?.maxAspect ?? 4.5;
  const aspect = Math.max(bw / bh, bh / bw);

  if (aspect > maxAspect) return false;
  if (det.width > videoWidth * 0.16 || det.height > videoHeight * 0.12) return false;

  if (aspect > 2.4) {
    const shortEdge = Math.min(bw, bh);
    const maxShortEdge = Math.min(Math.min(videoWidth, videoHeight) * 0.045, 32);
    if (shortEdge > maxShortEdge) return false;
  }

  if (hasRegion) return true;
  const ny = det.y / videoHeight;
  return ny >= 0.08 && ny <= 0.78;
}
