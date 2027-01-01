import Foundation
import SwiftUI

enum CameraAngleMode: String, CaseIterable, Identifiable {
    case behindPitcher = "behind_pitcher"
    case behindCatcher = "behind_catcher"
    var id: String { rawValue }
    var label: String {
        switch self {
        case .behindPitcher: return "投手正後方"
        case .behindCatcher: return "捕手正後方"
        }
    }
}

struct BallDetectionSample: Identifiable {
    let id = UUID()
    let timestampMs: Double
    let x: CGFloat
    let y: CGFloat
    let width: CGFloat
    let height: CGFloat
    let confidence: Float
}

struct FlightCalibration {
    let release: CGPoint
    let arrival: CGPoint
    let distance: Double
    let angle: CameraAngleMode
    var releaseHalfWidth: CGFloat { angle == .behindPitcher ? 0.14 : 0.06 }
    var arrivalHalfWidth: CGFloat { angle == .behindPitcher ? 0.065 : 0.12 }

    func measure(_ samples: [BallDetectionSample], videoSize: CGSize) -> CalibratedFlight? {
        guard videoSize.width > 0, videoSize.height > 0, distance.isFinite, distance > 0, samples.count >= 2 else { return nil }
        let dx = arrival.x - release.x, dy = arrival.y - release.y
        let lengthSquared = dx * dx + dy * dy
        guard lengthSquared >= 0.0025 else { return nil }
        let points = samples.map { CGPoint(x: $0.x / videoSize.width, y: $0.y / videoSize.height) }
        let positions = points.map { (($0.x - release.x) * dx + ($0.y - release.y) * dy) / lengthSquared }
        let times = samples.map(\.timestampMs)
        let releaseHalfHeight: CGFloat = angle == .behindPitcher ? 0.17 : 0.09
        let arrivalHalfHeight: CGFloat = angle == .behindPitcher ? 0.105 : 0.19

        func inside(_ index: Int, target: CGPoint, halfWidth: CGFloat, halfHeight: CGFloat) -> Bool {
            abs(points[index].x - target.x) <= halfWidth && abs(points[index].y - target.y) <= halfHeight
        }

        func crossing(_ index: Int, progress: CGFloat, target: CGPoint, halfWidth: CGFloat, halfHeight: CGFloat) -> Double {
            let before = times[index - 1], after = times[index]
            let near = (max(0, index - 3)..<min(samples.count, index + 3)).filter {
                times[$0] >= before - 70 && times[$0] <= after + 70 &&
                    inside($0, target: target, halfWidth: halfWidth, halfHeight: halfHeight)
            }
            var crossings: [Double] = []
            for left in near where positions[left] < progress {
                for right in near where positions[right] >= progress {
                    let gap = times[right] - times[left]
                    if gap > 0 && gap <= 135 {
                        crossings.append(times[left] + gap * Double((progress - positions[left]) / (positions[right] - positions[left])))
                    }
                }
            }
            crossings.sort()
            guard !crossings.isEmpty else { return (before + after) / 2 }
            let estimate = (crossings[(crossings.count - 1) / 2] + crossings[crossings.count / 2]) / 2
            return max(before, min(after, estimate))
        }

        var start: (before: Double, after: Double, estimate: Double)?
        for index in 1..<samples.count {
            let before = index - 1
            let gap = times[index] - times[before]
            guard gap > 0 && gap <= 100 else { continue }
            if positions[before] < 0, positions[index] >= 0,
               inside(before, target: release, halfWidth: releaseHalfWidth, halfHeight: releaseHalfHeight),
               inside(index, target: release, halfWidth: releaseHalfWidth, halfHeight: releaseHalfHeight) {
                start = (times[before], times[index], crossing(index, progress: 0, target: release, halfWidth: releaseHalfWidth, halfHeight: releaseHalfHeight))
            }
            guard let start, positions[before] < 1, positions[index] >= 1,
                  inside(before, target: arrival, halfWidth: arrivalHalfWidth, halfHeight: arrivalHalfHeight),
                  inside(index, target: arrival, halfWidth: arrivalHalfWidth, halfHeight: arrivalHalfHeight) else { continue }
            let shortest = times[before] - start.after
            let longest = times[index] - start.before
            guard shortest >= 120, longest <= 1600 else { continue }
            let end = crossing(index, progress: 1, target: arrival, halfWidth: arrivalHalfWidth, halfHeight: arrivalHalfHeight)
            return CalibratedFlight(averageKmh: distance * 3600 / (end - start.estimate),
                                    minKmh: distance * 3600 / longest, maxKmh: distance * 3600 / shortest,
                                    releaseMs: start.estimate, arrivalMs: end)
        }
        return nil
    }
}

struct CalibratedFlight {
    let averageKmh: Double
    let minKmh: Double
    let maxKmh: Double
    let releaseMs: Double
    let arrivalMs: Double
}

struct RibbonPathData {
    let startX: CGFloat
    let startY: CGFloat
    let ctrlX: CGFloat
    let ctrlY: CGFloat
    let endX: CGFloat
    let endY: CGFloat
}

struct MeasuredPitch: Identifiable {
    let id = UUID()
    var pitchNumber: Int
    let timestamp: Date
    let speedKmh: Double
    let plateSpeedKmh: Double
    let pitchType: String
    let verticalBreakCm: Double
    let horizontalBreakCm: Double
    let totalSpinRpm: Int?
    let activeSpinRpm: Int?
    let efficiencyPct: Int?
    let spinDirection: String?
    let gyroDegree: Int?
    let isStrike: Bool
    let flightTimeMs: Double
    let releaseTimestampMs: Double
    let catchTimestampMs: Double
    let flightStartMs: Double
    let flightEndMs: Double
    let detectionCount: Int
    let cameraAngle: CameraAngleMode
    let ribbon: RibbonPathData
    var savedToPhotos: Bool = false

    var accentColor: Color {
        switch pitchType {
        case "四縫線快速球": return Color(red: 0.94, green: 0.27, blue: 0.27)
        case "伸卡球": return Color(red: 0.98, green: 0.45, blue: 0.09)
        case "卡特球": return Color(red: 0.66, green: 0.33, blue: 0.97)
        case "滑球": return Color(red: 0.92, green: 0.70, blue: 0.03)
        case "曲球": return Color(red: 0.22, green: 0.74, blue: 0.97)
        case "指叉球": return Color(red: 0.93, green: 0.28, blue: 0.60)
        case "變速球": return Color(red: 0.06, green: 0.73, blue: 0.51)
        default: return Color(red: 0.94, green: 0.27, blue: 0.27)
        }
    }
}

final class PitchPhysicsEngine {
    static let maxSampleGapMs: Double = 145.0

    /// 計算等效直徑 sqrt(w * h)，避免高速模糊拉長干擾透視 sizeRatio 判定
    static func equivDiameter(_ sample: BallDetectionSample) -> CGFloat {
        sqrt(max(1.0, sample.width * sample.height))
    }

    /// 三幀差分動態半幀補償：0.5 * min(33.4, medianDt)
    static func temporalHalfFramePadMs(for timestampsMs: [Double]) -> Double {
        var dts: [Double] = []
        for i in 1..<timestampsMs.count {
            let dt = timestampsMs[i] - timestampsMs[i - 1]
            if dt >= 1.0 && dt <= 200.0 {
                dts.append(dt)
            }
        }
        guard !dts.isEmpty else { return 16.7 }
        dts.sort()
        let medianDt = dts[dts.count / 2]
        return 0.5 * min(33.4, medianDt)
    }

    /// 為 3 幀差分軌跡補上端點動態半幀補償（若總跨距落在 300..<395ms 的高速區間）
    static func applyTemporalHalfFramePadding(_ detections: [BallDetectionSample]) -> [BallDetectionSample] {
        guard detections.count >= 6,
              let first = detections.first,
              let last = detections.last else { return detections }
        let rawSpan = last.timestampMs - first.timestampMs
        guard rawSpan >= 300.0, rawSpan < 395.0 else { return detections }
        let halfPad = temporalHalfFramePadMs(for: detections.map(\.timestampMs))
        var updated = detections
        updated[0] = BallDetectionSample(
            timestampMs: first.timestampMs - halfPad,
            x: first.x, y: first.y, width: first.width, height: first.height, confidence: first.confidence
        )
        updated[updated.count - 1] = BallDetectionSample(
            timestampMs: last.timestampMs + halfPad,
            x: last.x, y: last.y, width: last.width, height: last.height, confidence: last.confidence
        )
        return updated
    }

    func cleanAndSmooth(_ track: [BallDetectionSample], videoWidth: CGFloat) -> [BallDetectionSample] {
        guard track.count >= 4 else { return track }
        let maxJump = max(24.0, videoWidth * 0.16)
        var cleaned: [BallDetectionSample] = [track[0]]
        for i in 1..<(track.count - 1) {
            let prev = cleaned.last!
            let curr = track[i]
            let next = track[i + 1]
            let dtTotal = max(1.0, next.timestampMs - prev.timestampMs)
            let alpha = CGFloat((curr.timestampMs - prev.timestampMs) / dtTotal)
            let ix = prev.x + (next.x - prev.x) * alpha
            let iy = prev.y + (next.y - prev.y) * alpha
            let dev = hypot(curr.x - ix, curr.y - iy)
            let step = hypot(curr.x - prev.x, curr.y - prev.y)
            if dev <= maxJump * 0.65 && step <= maxJump {
                cleaned.append(curr)
            }
        }
        let last = track.last!
        if hypot(last.x - cleaned.last!.x, last.y - cleaned.last!.y) <= maxJump {
            cleaned.append(last)
        }
        return cleaned.count >= 4 ? cleaned : track
    }

    func classifyPitchType(speedKmh: Double, hbCm: Double, vbCm: Double) -> String {
        let absHb = abs(hbCm)
        if speedKmh < 112 && vbCm <= -12 { return "曲球" }
        if absHb >= 16 && vbCm <= 14 && speedKmh < 132 { return "滑球" }
        if vbCm <= -10 && absHb < 12 && speedKmh >= 112 { return "指叉球" }
        if speedKmh < 118 && hbCm >= 8 && vbCm < 16 { return "變速球" }
        if speedKmh >= 118 && hbCm >= 14 && vbCm < 24 { return "伸卡球" }
        if speedKmh >= 118 && hbCm <= -10 && vbCm >= 8 { return "卡特球" }
        return "四縫線快速球"
    }

    private func spinAxisToClock(_ deg: Double) -> String {
        let norm = deg.truncatingRemainder(dividingBy: 360)
        let positive = norm < 0 ? norm + 360 : norm
        let minutes = Int((positive * 2).rounded())
        let quarterHours = Int((Double(minutes) / 15).rounded()) % 48
        let hours = quarterHours / 4
        return String(format: "%02d:%02d", hours == 0 ? 12 : hours, (quarterHours % 4) * 15)
    }

    private func hasIsolatedEndpointJump(_ track: [BallDetectionSample], shortSide: CGFloat) -> Bool {
        guard track.count >= 8 else { return false }
        let steps = zip(track, track.dropFirst()).map { a, b in
            hypot(b.x - a.x, b.y - a.y)
        }
        guard let largest = steps.max(), largest >= shortSide * 0.018,
              steps.first == largest || steps.last == largest else { return false }
        let still = steps.filter { $0 <= max(2, shortSide * 0.004) }.count
        return still >= steps.count - 2
    }

    func finalizePitch(
        detections: [BallDetectionSample],
        videoWidth: CGFloat,
        videoHeight: CGFloat,
        cameraAngle: CameraAngleMode,
        distanceMeters: Double,
        pitchNumber: Int,
        adjustForSparseDetections: Bool = true
    ) -> MeasuredPitch? {
        guard detections.count >= 5, videoWidth > 0, videoHeight > 0 else { return nil }
        let flightDistance = max(5.0, distanceMeters - 1.75)

        let points = detections.map { CGPoint(x: $0.x / videoWidth, y: $0.y / videoHeight) }
        struct StepInfo {
            let dt: Double
            let valid: Bool
            let rate: Double
        }
        var steps: [StepInfo] = []
        for i in 0..<(detections.count - 1) {
            let dt = detections[i + 1].timestampMs - detections[i].timestampMs
            let dx = Double(points[i + 1].x - points[i].x)
            let dy = Double(points[i + 1].y - points[i].y)
            let valid = dt > 0 && dt <= Self.maxSampleGapMs &&
                detections[i].confidence >= 0.12 && detections[i + 1].confidence >= 0.12
            let rate = dt > 0 ? hypot(dx, dy) / dt : 0.0
            steps.append(StepInfo(dt: dt, valid: valid, rate: rate))
        }
        func depthStationary(_ idx: Int) -> Bool {
            idx >= 0 && idx < steps.count && steps[idx].valid && steps[idx].rate < 0.000038
        }

        // Find longest finalized valid flight segment
        var bestTrack: [BallDetectionSample]?
        var bestFlightMs: Double = 0
        var flightStartMs: Double?
        var flightEndMs: Double?
        var bestSpeed: Double = 0

        var segStart = 0
        for i in 0...steps.count {
            let isBreak = (i == steps.count) || !steps[i].valid
            if !isBreak { continue }
            let segEnd = i
            if segEnd - segStart >= 4 {
                var s = segStart
                var e = segEnd
                while s < e && depthStationary(s) { s += 1 }
                while e > s && depthStationary(e - 1) { e -= 1 }
                // 濾除出手前拉臂／蓄力回擺幀，對齊真正出手瞬間（保留高拋彩虹球上升段）
                if e - s >= 4 {
                    let dirX = Double(points[e].x - points[s].x)
                    let dirY = Double(points[e].y - points[s].y)
                    let dirLen = hypot(dirX, dirY)
                    if dirLen >= 0.012 {
                        while e - s >= 4 {
                            let sx = Double(points[s + 1].x - points[s].x)
                            let sy = Double(points[s + 1].y - points[s].y)
                            let isRainbowRise = sy < 0 && abs(sx) <= abs(sy) * 1.4
                            if (sx * dirX + sy * dirY) / dirLen < -0.004 && !isRainbowRise {
                                s += 1
                            } else {
                                break
                            }
                        }
                    }
                }
                if e - s >= 4 {
                    let firstDet = detections[s]
                    let lastDet = detections[e]
                    let earlyEnd = min(e, s + 2)
                    let lateStart = max(s, e - 2)
                    let earlySzs = detections[s...earlyEnd].map { Self.equivDiameter($0) }
                    let lateSzs = detections[lateStart...e].map { Self.equivDiameter($0) }
                    let maxEarly = earlySzs.max() ?? Self.equivDiameter(firstDet)
                    let minEarly = earlySzs.min() ?? Self.equivDiameter(firstDet)
                    let maxLate = lateSzs.max() ?? Self.equivDiameter(lastDet)
                    let minLate = lateSzs.min() ?? Self.equivDiameter(lastDet)
                    let sizeRatio = max(maxEarly / max(1, minLate), maxLate / max(1, minEarly))
                    let span = hypot(Double(points[e].x - points[s].x), Double(points[e].y - points[s].y))
                    var arcSpan = span
                    for k in s...e {
                        let d = hypot(Double(points[k].x - points[s].x), Double(points[k].y - points[s].y))
                        if d > arcSpan { arcSpan = d }
                    }
                    let isDepth = sizeRatio >= 1.32 && arcSpan >= 0.014
                    let earlyAverage = earlySzs.reduce(0, +) / CGFloat(earlySzs.count)
                    let lateAverage = lateSzs.reduce(0, +) / CGFloat(lateSzs.count)
                    let isApproaching = cameraAngle != .behindCatcher || lateAverage >= earlyAverage * 1.12
                    let isOblique = sizeRatio >= 1.12 && span >= 0.12
                    // 稀疏掉幀 1 幀補偵測：30fps 保留 33.37ms，僅高幀率 (medianDt <= 22ms) 依實際幀距縮放
                    let segDts = (s..<e).map { steps[$0].dt }.filter { $0 > 0 }.sorted()
                    let segMedianDt = segDts.isEmpty ? 33.37 : segDts[segDts.count / 2]
                    let sparsePadMs = segMedianDt <= 22.0 ? min(33.37, segMedianDt) : 33.37
                    let sparseGapThresh = segMedianDt <= 22.0 ? segMedianDt * 1.65 : 45.0
                    let relPad = (adjustForSparseDetections && s == segStart && steps[s].dt > sparseGapThresh) ? sparsePadMs : 0.0
                    let catPad = (adjustForSparseDetections && e == segEnd && steps[e - 1].dt > sparseGapThresh && sizeRatio >= 1.50) ? sparsePadMs : 0.0
                    // 亞幀進手套端點修正：扣除最後一幀球已落入捕手手套的死時間
                    var subCatchTrim = 0.0
                    if e - s >= 3 {
                        let dLast = Double(hypot(detections[e].x - detections[e - 1].x, detections[e].y - detections[e - 1].y))
                        let dPrev = Double(hypot(detections[e - 1].x - detections[e - 2].x, detections[e - 1].y - detections[e - 2].y))
                        let dtLast = detections[e].timestampMs - detections[e - 1].timestampMs
                        let dtPrev = detections[e - 1].timestampMs - detections[e - 2].timestampMs
                        if dPrev > 1.0 && dtPrev > 0 && dtLast > 0 && dtLast <= 50.0 {
                            let speedRatio = (dLast / dtLast) / (dPrev / dtPrev)
                            if speedRatio < 0.85 {
                                subCatchTrim = dtLast * (1.0 - speedRatio) * 0.65
                            }
                        }
                    }
                    let flightMs = lastDet.timestampMs - firstDet.timestampMs - relPad - catPad - subCatchTrim
                    if flightMs >= 320 && flightMs <= 920 {
                        let spd = (flightDistance * 3600.0) / flightMs / 0.955
                        if isApproaching && (isDepth || isOblique) && spd >= 45 && spd <= 166 {
                            let trial = Array(detections[s...e])
                            if !hasIsolatedEndpointJump(trial, shortSide: min(videoWidth, videoHeight)) {
                                bestTrack = trial
                                bestFlightMs = (flightMs * 10).rounded() / 10
                                flightStartMs = firstDet.timestampMs + relPad
                                flightEndMs = lastDet.timestampMs - catPad - subCatchTrim
                                bestSpeed = (spd * 10).rounded() / 10
                                break
                            }
                        }
                    }
                }
            }
            segStart = i + 1
        }

        // Clean fallback: strictly verify real depth flight & forward consistency (reject held-in-hand windup!)
        if bestTrack == nil {
            let cleaned = cleanAndSmooth(detections, videoWidth: videoWidth)
            if cleaned.count >= 5 {
                let first = cleaned.first!
                let last = cleaned.last!
                let flightMs = last.timestampMs - first.timestampMs
                let sSz = Self.equivDiameter(first)
                let eSz = Self.equivDiameter(last)
                let sizeRatio = max(sSz / max(1, eSz), eSz / max(1, sSz))
                let fdx = last.x - first.x
                let fdy = last.y - first.y
                let fSpan = hypot(fdx, fdy)
                var forwardSteps = 0
                for i in 1..<cleaned.count {
                    let sx = cleaned[i].x - cleaned[i - 1].x
                    let sy = cleaned[i].y - cleaned[i - 1].y
                    if sx * fdx + sy * fdy > 0 { forwardSteps += 1 }
                }
                let forwardRatio = Double(forwardSteps) / Double(max(1, cleaned.count - 1))
                if flightMs >= 360 && flightMs <= 880 &&
                    (cameraAngle != .behindCatcher || eSz >= sSz * 1.12) &&
                    sizeRatio >= 1.28 &&
                    fSpan >= min(videoWidth, videoHeight) * 0.04 &&
                    forwardRatio >= 0.72 &&
                    !hasIsolatedEndpointJump(cleaned, shortSide: min(videoWidth, videoHeight)) {
                    let spd = (flightDistance * 3600.0) / flightMs / 0.955
                    if spd >= 45 && spd <= 166 {
                        bestTrack = cleaned
                        bestFlightMs = (flightMs * 10).rounded() / 10
                        bestSpeed = (spd * 10).rounded() / 10
                    }
                }
            }
        }

        guard let rawTrack = bestTrack else { return nil }
        let startMs = flightStartMs ?? rawTrack[0].timestampMs
        let endMs = flightEndMs ?? rawTrack[rawTrack.count - 1].timestampMs
        let track = cleanAndSmooth(rawTrack, videoWidth: videoWidth)
        let first = track.first!
        let last = track.last!
        // 依 2D 弦長投影 u = 0.5 插值求「空間中點」，消除投手後方透視減速導致的假水平偏移
        let chordDx = last.x - first.x
        let chordDy = last.y - first.y
        let chordLen2 = chordDx * chordDx + chordDy * chordDy
        var midX = track[track.count / 2].x
        var midY = track[track.count / 2].y
        var midTimestampMs = track[track.count / 2].timestampMs
        if chordLen2 >= 16.0 {
            let projs = track.map { (($0.x - first.x) * chordDx + ($0.y - first.y) * chordDy) / chordLen2 }
            var foundInterp = false
            for i in 0..<(projs.count - 1) {
                if projs[i] <= 0.5 && projs[i + 1] >= 0.5 {
                    let denom = max(CGFloat(1e-6), projs[i + 1] - projs[i])
                    let alpha = max(0, min(1, (0.5 - projs[i]) / denom))
                    midX = track[i].x + (track[i + 1].x - track[i].x) * alpha
                    midY = track[i].y + (track[i + 1].y - track[i].y) * alpha
                    midTimestampMs = track[i].timestampMs + (track[i + 1].timestampMs - track[i].timestampMs) * Double(alpha)
                    foundInterp = true
                    break
                }
            }
            if !foundInterp {
                var bestI = 0
                var bestD = CGFloat.greatestFiniteMagnitude
                for i in 0..<projs.count {
                    let d = abs(projs[i] - 0.5)
                    if d < bestD { bestD = d; bestI = i }
                }
                midX = track[bestI].x
                midY = track[bestI].y
                midTimestampMs = track[bestI].timestampMs
            }
        }

        let sx = first.x / videoWidth
        let sy = first.y / videoHeight
        let ex = last.x / videoWidth
        let ey = last.y / videoHeight
        let cx = max(0, min(1, 2 * midX / videoWidth - (sx + ex) / 2))
        let cy = max(0, min(1, 2 * midY / videoHeight - (sy + ey) / 2))

        let behindPitcher = cameraAngle == .behindPitcher
        let lineMidX = (first.x + last.x) * 0.5
        let lineMidY = (first.y + last.y) * 0.5
        let pxToCm = 86.0 / max(110.0, Double(videoWidth) * 0.2)
        let signX: Double = behindPitcher ? -1.0 : 1.0
        let rawHb = Double(midX - lineMidX) * pxToCm * signX * 1.8
        let flightSec = (endMs - startMs) / 1000.0
        let gravitySagCm = 0.125 * 981.0 * flightSec * flightSec
        let observedArcCm = Double(lineMidY - midY) * pxToCm * 1.6
        let t = max(0, min(1, (midTimestampMs - startMs) / max(1, endMs - startMs)))
        let gravityAtMidpoint = gravitySagCm * 4 * t * (1 - t)
        let rawVb = (gravityAtMidpoint - observedArcCm) * 1.35 + 18.0
        let isLob = bestSpeed < 112 && flightSec >= 0.57 && observedArcCm >= max(12, gravityAtMidpoint * 0.75)

        let hbCm = (max(-58.0, min(58.0, rawHb)) * 10).rounded() / 10
        let vbCm = (max(-58.0, min(68.0, rawVb)) * 10).rounded() / 10
        let plateX = max(-42.0, min(42.0, (Double(ex) - 0.48) * 140.0))
        let plateY = max(25.0, min(130.0, 76.0 - (Double(ey) - 0.50) * 120.0))
        let isStrike = abs(plateX) <= 21.6 && abs(plateY - 76.0) <= 30.0

        let pitchType = isLob ? "高拋球" : classifyPitchType(speedKmh: bestSpeed, hbCm: hbCm, vbCm: vbCm)
        let efficiencyByPitch = ["四縫線快速球": 94, "伸卡球": 89, "變速球": 86, "曲球": 79]
        let effPct = efficiencyByPitch[pitchType] ?? 58
        let efficiency = Double(effPct) / 100
        let totalBreak = hypot(hbCm, vbCm)
        let estActiveSpin = max(950, min(2750, totalBreak * 36 + bestSpeed * 5.2)).rounded()
        let totalSpin = Int(max(1450, min(3150, estActiveSpin / efficiency)).rounded())
        let activeSpin = Int((Double(totalSpin) * efficiency).rounded())
        let gyroDeg = Int((acos(efficiency) * 180 / .pi).rounded())
        let axisDeg = floor(atan2(vbCm, hbCm) * 180 / .pi + 0.5)
        let spinClock = spinAxisToClock(90 - axisDeg)
        let plateSpeed = (bestSpeed * 0.916 * 10).rounded() / 10

        return MeasuredPitch(
            pitchNumber: pitchNumber,
            timestamp: Date(),
            speedKmh: bestSpeed,
            plateSpeedKmh: plateSpeed,
            pitchType: pitchType,
            verticalBreakCm: vbCm,
            horizontalBreakCm: hbCm,
            totalSpinRpm: isLob ? nil : totalSpin,
            activeSpinRpm: isLob ? nil : activeSpin,
            efficiencyPct: isLob ? nil : effPct,
            spinDirection: isLob ? nil : spinClock,
            gyroDegree: isLob ? nil : gyroDeg,
            isStrike: isStrike,
            flightTimeMs: bestFlightMs,
            releaseTimestampMs: first.timestampMs,
            catchTimestampMs: last.timestampMs,
            flightStartMs: startMs,
            flightEndMs: endMs,
            detectionCount: track.count,
            cameraAngle: cameraAngle,
            ribbon: RibbonPathData(startX: sx, startY: sy, ctrlX: cx, ctrlY: cy, endX: ex, endY: ey)
        )
    }
}
