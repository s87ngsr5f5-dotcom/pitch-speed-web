import CoreImage
import CoreGraphics
import CoreVideo
import Foundation
import Vision

/// 投手動作出手閘門（Apple Vision 17 點人體骨架，與桌面版 pitcher_pose_gate.py 同邏輯）
///
/// 四階段：IDLE → WINDUP（抬腿 / 拉臂）→ RELEASE（投球手腕甩動峰值）→ FOLLOW_THROUGH
/// 規則：
///  1. 出手 = 投球手腕速度（以軀幹高度 / 秒正規化）× 手腕高度加權 的局部峰值，且 ≥ 門檻。
///  2. 出手前 1.2 秒內必須看到準備動作（抬腿或手臂明顯移動）至少 3 個樣本，否則視為假出手。
///  3. 兩次出手至少間隔 1.5 秒。
///  4. 測速只接受 [出手 − 70ms, 出手 + 1150ms] 內的球點。
///  5. 若最近 2 秒完全看不到投手（例如捕手後方遠距離），閘門自動放行，不擋測速。
struct PoseReleaseEvent {
    let wrist: CGPoint?
    let releaseMs: Double
    let throwingHand: String  // "R" / "L"
    let score: Double
}

final class PitcherPoseGate {
    static let windowBeforeMs: Double = 70
    static let windowAfterMs: Double = 1150
    static let releaseScoreThreshold: Double = 2.0
    static let windupLookbackMs: Double = 1200
    static let minWindupSamples = 3
    static let minReleaseGapMs: Double = 1500
    static let poseIntervalMs: Double = 30  // ~33Hz 骨架推論，60fps 相機下每 2 幀做一次

    private struct Sample {
        let ts: Double
        let personSeen: Bool
        let rSpeed: Double
        let lSpeed: Double
        let rAbove: Double
        let lAbove: Double
        let kneeLift: Double
        let rightWrist: CGPoint?
        let leftWrist: CGPoint?
    }

    private struct Joints {
        var nose: CGPoint?
        var rElbow: CGPoint?
        var lElbow: CGPoint?
        var rReleaseWrist: CGPoint?
        var lReleaseWrist: CGPoint?
        var rWrist: CGPoint?
        var lWrist: CGPoint?
        var rShoulder: CGPoint?
        var lShoulder: CGPoint?
        var rHip: CGPoint?
        var lHip: CGPoint?
        var rKnee: CGPoint?
        var lKnee: CGPoint?
        var rAnkle: CGPoint?
        var lAnkle: CGPoint?
    }

    private struct PantsBox {
        let x1: CGFloat
        let y1: CGFloat
        let x2: CGFloat
        let y2: CGFloat
        let torso: CGFloat
        let ts: Double
    }

    private struct HandState {
        let wx: CGFloat
        let wy: CGFloat
        let torso: CGFloat
        let speed: Double
        let ts: Double
    }

    private var samples: [Sample] = []
    private var lastJoints: Joints?
    private var lastJointsTs: Double = -1
    private var lastPoseTs: Double = -1_000_000
    private var moundColumns: [CGFloat] = [0.37, 0.57, 0.17]
    private var lastPersonSeenTs: Double = -1_000_000
    private var lastPantsBox: PantsBox?
    private var lastHand: HandState?
    private(set) var releases: [PoseReleaseEvent] = []

    func isBallStillInHand(x: CGFloat, y: CGFloat, atMs ts: Double) -> Bool {
        guard let h = lastHand, abs(ts - h.ts) <= 280 else { return false }
        guard hypot(x - h.wx, y - h.wy) <= h.torso * 0.24 else { return false }
        let recentRelease = releases.contains { ts >= $0.releaseMs - 80 && ts <= $0.releaseMs + 450 }
        if recentRelease || h.speed >= 3.2 { return false }
        return true
    }

    func isInsidePitcherPants(x: CGFloat, y: CGFloat, atMs ts: Double, boxSize: CGFloat, trackCount: Int) -> Bool {
        guard let b = lastPantsBox, abs(ts - b.ts) <= 400 else { return false }
        guard x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2 else { return false }
        return trackCount < 3 || boxSize >= b.torso * 0.14
    }
    struct CatcherGlove {
        let wrists: [CGPoint]
        let radius: CGFloat

        func contains(_ point: CGPoint, wristRadius: CGFloat = 0.55) -> Bool {
            wrists.contains { hypot($0.x - point.x, $0.y - point.y) <= radius * (wristRadius / 0.55) }
        }
    }

    func catcherGlove(atMs ts: Double, frameHeight: CGFloat) -> CatcherGlove? {
        guard abs(ts - lastJointsTs) <= 50, let joints = lastJoints else { return nil }
        return makeCatcherGlove(joints: joints, frameHeight: frameHeight)
    }

    func catcherGlove(in image: CGImage, videoBounds: CGRect) -> CatcherGlove? {
        let handler = VNImageRequestHandler(cgImage: image, options: [:])
        guard (try? handler.perform([request])) != nil,
              let person = pickPitcher(request.results ?? [], distantPitcher: false) else { return nil }
        let joints = extractJoints(person, imgW: videoBounds.width, imgH: videoBounds.height, origin: videoBounds.origin)
        return makeCatcherGlove(joints: joints, frameHeight: videoBounds.height)
    }

    private func makeCatcherGlove(joints: Joints, frameHeight: CGFloat) -> CatcherGlove? {
        guard let shoulder = joints.lShoulder ?? joints.rShoulder,
              let hip = joints.lHip ?? joints.rHip else { return nil }
        let torso = hypot(shoulder.x - hip.x, shoulder.y - hip.y)
        let wrists = [joints.lWrist, joints.rWrist].compactMap { $0 }
        guard torso >= frameHeight * 0.055, !wrists.isEmpty else { return nil }
        return CatcherGlove(wrists: wrists, radius: torso * 0.55)
    }

    func temporalExclusion(atMs ts: Double) -> TemporalBallTracker.Exclusion? {
        guard abs(ts - lastJointsTs) <= 350, let joints = lastJoints else { return nil }
        let points = [joints.nose, joints.rShoulder, joints.lShoulder, joints.rHip, joints.lHip,
                      joints.rKnee, joints.lKnee, joints.rAnkle, joints.lAnkle].compactMap { $0 }
        let body: CGRect?
        if points.count >= 4, let left = points.map({ $0.x }).min(), let right = points.map({ $0.x }).max(),
           let top = points.map({ $0.y }).min(), let bottom = points.map({ $0.y }).max() {
            let pad = max(12, (bottom - top) * 0.055)
            body = CGRect(x: left - pad, y: top - pad, width: right - left + 2 * pad,
                          height: bottom - top + 2 * pad)
        } else { body = nil }
        var held: CGRect?
        if let hand = lastHand, isBallStillInHand(x: hand.wx, y: hand.wy, atMs: ts) {
            let radius = hand.torso * 0.24
            held = CGRect(x: hand.wx - radius, y: hand.wy - radius, width: 2 * radius, height: 2 * radius)
        }
        let visible = points + [joints.rWrist, joints.lWrist].compactMap { $0 }
        let foreground: CGRect?
        if visible.count >= 4, let left = visible.map({ $0.x }).min(), let right = visible.map({ $0.x }).max(),
           let top = visible.map({ $0.y }).min(), let bottom = visible.map({ $0.y }).max() {
            let pad = max(right - left, bottom - top) * 0.13
            foreground = CGRect(x: left - pad, y: top - pad, width: right - left + 2 * pad,
                                height: bottom - top + 2 * pad)
        } else { foreground = nil }
        let releaseArms: [TemporalBallTracker.ReleaseArm] = abs(ts - lastJointsTs) <= 45
            ? [(joints.rElbow, joints.rReleaseWrist), (joints.lElbow, joints.lReleaseWrist)].compactMap { pair in
                guard let elbow = pair.0, let wrist = pair.1 else { return nil }
                return TemporalBallTracker.ReleaseArm(elbow: elbow, wrist: wrist)
            }
            : []
        let shouldersY = Self.midY(joints.lShoulder, joints.rShoulder)
        let hipsY = Self.midY(joints.lHip, joints.rHip)
        let headRadius = shouldersY.flatMap { shoulder in hipsY.map { abs($0 - shoulder) * 0.3 } } ?? 0
        return TemporalBallTracker.Exclusion(body: body, heldBall: held, foreground: foreground,
                                             releaseArms: releaseArms, head: joints.nose, headRadius: headRadius)
    }

    private let request = VNDetectHumanBodyPoseRequest()

    func reset() {
        samples.removeAll()
        releases.removeAll()
        lastJoints = nil
        lastJointsTs = -1
        lastPoseTs = -1_000_000
        moundColumns = [0.37, 0.57, 0.17]
        lastPersonSeenTs = -1_000_000
        lastPantsBox = nil
        lastHand = nil
    }

    /// 每一幀呼叫；內部自動節流到 ~33Hz。
    func process(pixelBuffer: CVPixelBuffer, timestampMs: Double, orientation: CGImagePropertyOrientation = .up, distantPitcher: Bool = false) {
        if timestampMs - lastPoseTs < Self.poseIntervalMs { return }
        lastPoseTs = timestampMs

        let bufW = CGFloat(CVPixelBufferGetWidth(pixelBuffer))
        let bufH = CGFloat(CVPixelBufferGetHeight(pixelBuffer))
        let rotatedSet: [CGImagePropertyOrientation] = [.left, .right, .leftMirrored, .rightMirrored]
        let rotated = rotatedSet.contains(orientation)
        let imgW = rotated ? bufH : bufW
        let imgH = rotated ? bufW : bufH
        let handler = VNImageRequestHandler(cvPixelBuffer: pixelBuffer, orientation: orientation, options: [:])
        var joints: Joints?
        if distantPitcher && orientation == .up {
            let top = (imgH * 0.12).rounded()
            let width = (imgW * 0.268).rounded()
            let height = (imgH * 0.43).rounded()
            let source = CIImage(cvPixelBuffer: pixelBuffer)
            for (index, column) in moundColumns.enumerated() {
                let left = (imgW * column).rounded()
                let bounds = CGRect(x: left, y: imgH - top - height, width: width, height: height)
                let image = source.cropped(to: bounds)
                    .transformed(by: CGAffineTransform(translationX: -bounds.minX, y: -bounds.minY))
                let focusedHandler = VNImageRequestHandler(ciImage: image, options: [:])
                guard (try? focusedHandler.perform([request])) != nil,
                      let observation = pickPitcher(request.results ?? [], distantPitcher: false) else { continue }
                let candidate = extractJoints(observation, imgW: width, imgH: height,
                                              origin: CGPoint(x: left, y: top))
                if isDistantPitcher(candidate, imageHeight: imgH) {
                    joints = candidate
                    moundColumns.remove(at: index)
                    moundColumns.insert(column, at: 0)
                    break
                }
            }
        }
        if joints == nil {
            do {
                try handler.perform([request])
                if let observation = pickPitcher(request.results ?? [], distantPitcher: distantPitcher) {
                    joints = extractJoints(observation, imgW: imgW, imgH: imgH)
                }
            } catch {
                joints = nil
            }
        }
        if distantPitcher && !isDistantPitcher(joints, imageHeight: imgH) { joints = nil }
        ingest(joints: joints, timestampMs: timestampMs)
    }

    /// 這個時間點是否允許開始 / 繼續測速
    func isMeasurementAllowed(atMs ts: Double) -> Bool {
        if !isPoseAvailable(nearMs: ts) || releases.isEmpty { return true }
        return releases.contains { ts >= $0.releaseMs - Self.windowBeforeMs && ts <= $0.releaseMs + Self.windowAfterMs }
    }

    /// 投手是否在畫面中（最近 2 秒內有骨架）；看不到投手時閘門放行
    func isPoseAvailable(nearMs ts: Double) -> Bool {
        return abs(ts - lastPersonSeenTs) <= 2000
    }

    /// 依出手事件裁切「出手前」準備期雜點，完整保留出手後進壘尾段；未捕捉到對應出手峰值時交由物理引擎把關
    func filter(_ detections: [BallDetectionSample]) -> [BallDetectionSample] {
        guard let first = detections.first, let last = detections.last, !releases.isEmpty else { return detections }
        if !isPoseAvailable(nearMs: first.timestampMs) && !isPoseAvailable(nearMs: last.timestampMs) {
            return detections
        }
        let matching = releases.filter {
            $0.releaseMs >= first.timestampMs - 150 && $0.releaseMs <= last.timestampMs - 180
        }
        guard let rel = matching.last else { return detections }
        let kept = detections.filter { $0.timestampMs >= rel.releaseMs - Self.windowBeforeMs }
        return kept.count >= 4 ? kept : detections
    }

    // MARK: - Internals

    private func pickPitcher(_ observations: [VNHumanBodyPoseObservation], distantPitcher: Bool) -> VNHumanBodyPoseObservation? {
        let foregroundHeight = distantPitcher ? observations.compactMap { observation -> CGFloat? in
            guard let points = try? observation.recognizedPoints(.all) else { return nil }
            let ys = points.values.filter { $0.confidence > 0.25 }.map { $0.location.y }
            guard let top = ys.max(), let bottom = ys.min() else { return nil }
            return top - bottom
        }.max() ?? 0 : 0
        var best: VNHumanBodyPoseObservation?
        var bestScore: CGFloat = -1
        for obs in observations {
            guard let pts = try? obs.recognizedPoints(.all) else { continue }
            let valid = pts.values.filter { $0.confidence > 0.25 }
            guard valid.count >= 6 else { continue }
            let xs = valid.map { $0.location.x }
            let ys = valid.map { $0.location.y }
            let bw = (xs.max() ?? 0) - (xs.min() ?? 0)
            let bh = (ys.max() ?? 0) - (ys.min() ?? 0)
            guard bh >= (distantPitcher ? 0.065 : 0.16) else { continue }
            let cx = ((xs.max() ?? 0) + (xs.min() ?? 0)) * 0.5
            let cy = 1 - ((ys.max() ?? 0) + (ys.min() ?? 0)) * 0.5
            if distantPitcher && (bh > foregroundHeight * 0.65 || cy > 0.67 || cx < 0.2 || cx > 0.8) { continue }
            let centerBias = max(0.2, 1.0 - abs(cx - 0.48) * 1.4)
            let score = bw * bh * centerBias
            if score > bestScore {
                bestScore = score
                best = obs
            }
        }
        return best
    }

    private func isDistantPitcher(_ joints: Joints?, imageHeight: CGFloat) -> Bool {
        guard let joints, let shoulder = joints.lShoulder ?? joints.rShoulder,
              let hip = joints.lHip ?? joints.rHip else { return false }
        let torso = hypot(shoulder.x - hip.x, shoulder.y - hip.y)
        return torso >= imageHeight * 0.015 && torso <= imageHeight * 0.14
    }

    private func extractJoints(_ obs: VNHumanBodyPoseObservation, imgW: CGFloat, imgH: CGFloat, origin: CGPoint = .zero) -> Joints {
        // Vision 座標：正規化、左下為原點；轉成像素且 y 向下（與桌面版一致）
        func p(_ name: VNHumanBodyPoseObservation.JointName, confidence: Float = 0.25) -> CGPoint? {
            guard let pt = try? obs.recognizedPoint(name), pt.confidence >= confidence else { return nil }
            return CGPoint(x: origin.x + pt.location.x * imgW, y: origin.y + (1 - pt.location.y) * imgH)
        }
        return Joints(
            nose: p(.nose),
            rElbow: p(.rightElbow, confidence: 0.4), lElbow: p(.leftElbow, confidence: 0.4),
            rReleaseWrist: p(.rightWrist, confidence: 0.4), lReleaseWrist: p(.leftWrist, confidence: 0.4),
            rWrist: p(.rightWrist), lWrist: p(.leftWrist),
            rShoulder: p(.rightShoulder), lShoulder: p(.leftShoulder),
            rHip: p(.rightHip), lHip: p(.leftHip),
            rKnee: p(.rightKnee), lKnee: p(.leftKnee),
            rAnkle: p(.rightAnkle), lAnkle: p(.leftAnkle)
        )
    }

    private static func midY(_ a: CGPoint?, _ b: CGPoint?) -> CGFloat? {
        let vals = [a, b].compactMap { $0?.y }
        guard !vals.isEmpty else { return nil }
        return vals.reduce(0, +) / CGFloat(vals.count)
    }

    private func ingest(joints: Joints?, timestampMs ts: Double) {
        guard let j = joints else {
            samples.append(Sample(ts: ts, personSeen: false, rSpeed: 0, lSpeed: 0, rAbove: -1, lAbove: -1, kneeLift: 0, rightWrist: nil, leftWrist: nil))
            lastJoints = nil
            trimAndDetect()
            return
        }
        lastPersonSeenTs = ts
        let shY = Self.midY(j.lShoulder, j.rShoulder)
        let hpY = Self.midY(j.lHip, j.rHip)
        let torso: CGFloat = {
            if let s = shY, let h = hpY { return max(24, abs(h - s)) }
            return 120
        }()

        let rAbove: Double = {
            guard let w = j.rWrist, let s = j.rShoulder else { return -1 }
            return Double((s.y - w.y) / torso)
        }()
        let lAbove: Double = {
            guard let w = j.lWrist, let s = j.lShoulder else { return -1 }
            return Double((s.y - w.y) / torso)
        }()

        var knee: Double = 0
        if let h = hpY {
            let knees = [j.lKnee, j.rKnee].compactMap { $0?.y }
            if let highest = knees.min() {
                knee = max(0, 1.0 - Double((highest - h) / max(24, torso * 1.1)))
            }
        }

        var rs = 0.0, ls = 0.0
        if let prev = lastJoints, lastJointsTs > 0 {
            let dt = max(0.008, (ts - lastJointsTs) / 1000.0)
            if let a = j.rWrist, let b = prev.rWrist {
                rs = min(18, Double(hypot(a.x - b.x, a.y - b.y) / torso) / dt)
            }
            if let a = j.lWrist, let b = prev.lWrist {
                ls = min(18, Double(hypot(a.x - b.x, a.y - b.y) / torso) / dt)
            }
        }
        lastJoints = j
        lastJointsTs = ts
        if torso >= 48 {
            if rs >= ls, let rw = j.rWrist {
                lastHand = HandState(wx: rw.x, wy: rw.y, torso: torso, speed: rs, ts: ts)
            } else if let lw = j.lWrist {
                lastHand = HandState(wx: lw.x, wy: lw.y, torso: torso, speed: ls, ts: ts)
            } else if let rw = j.rWrist {
                lastHand = HandState(wx: rw.x, wy: rw.y, torso: torso, speed: rs, ts: ts)
            }
        }
        let lowerPts = [j.lHip, j.rHip, j.lKnee, j.rKnee, j.lAnkle, j.rAnkle].compactMap { $0 }
        if lowerPts.count >= 2, let h = hpY, torso >= 48 {
            let xs = lowerPts.map { $0.x }
            let ys = lowerPts.map { $0.y }
            let padX = torso * 0.22
            lastPantsBox = PantsBox(
                x1: (xs.min() ?? 0) - padX,
                y1: h - torso * 0.05,
                x2: (xs.max() ?? 0) + padX,
                y2: (ys.max() ?? h) + torso * 0.12,
                torso: torso,
                ts: ts
            )
        }
        samples.append(Sample(ts: ts, personSeen: true, rSpeed: rs, lSpeed: ls, rAbove: rAbove, lAbove: lAbove, kneeLift: knee, rightWrist: j.rWrist, leftWrist: j.lWrist))
        trimAndDetect()
    }

    private func trimAndDetect() {
        if let last = samples.last {
            samples.removeAll { last.ts - $0.ts > 4000 }
            releases.removeAll { last.ts - $0.releaseMs > 8000 }
        }
        guard samples.count >= 5 else { return }

        // 投球手 = 高位甩臂能量較大者
        var rE = 0.0, lE = 0.0
        for s in samples {
            rE += s.rSpeed * (s.rAbove > 0.05 ? 1.2 : 0.3)
            lE += s.lSpeed * (s.lAbove > 0.05 ? 1.2 : 0.3)
        }
        let useR = rE >= lE
        let n = samples.count
        func speed(_ i: Int) -> Double { useR ? samples[i].rSpeed : samples[i].lSpeed }
        func above(_ i: Int) -> Double { useR ? samples[i].rAbove : samples[i].lAbove }
        func smooth(_ i: Int) -> Double {
            let lo = max(0, i - 1), hi = min(n - 1, i + 1)
            var sum = 0.0
            for k in lo...hi { sum += speed(k) }
            return sum / Double(hi - lo + 1)
        }
        func score(_ i: Int) -> Double {
            let a = above(i)
            let s = smooth(i)
            if a <= -0.25 { return s * 0.2 }
            return s * (1.0 + max(-0.4, min(1.0, a + 0.15)))
        }

        // 檢查倒數第 2 個樣本是否為局部峰值（需要下一個樣本確認）
        let c = n - 2
        let sc = score(c)
        guard sc >= Self.releaseScoreThreshold, sc >= score(c - 1), sc > score(c + 1) else { return }
        let peakTs = samples[c].ts
        // 準備動作守門：出手前必須看到抬腿或手臂移動
        var windup = 0
        for i in 0..<max(0, c - 1) {
            let s = samples[i]
            guard s.personSeen, peakTs - s.ts <= Self.windupLookbackMs else { continue }
            if s.kneeLift > 0.35 || smooth(i) > 0.8 { windup += 1 }
        }
        guard windup >= Self.minWindupSamples else { return }

        let wrist = useR ? samples[c].rightWrist : samples[c].leftWrist
        let ev = PoseReleaseEvent(wrist: wrist, releaseMs: peakTs, throwingHand: useR ? "R" : "L", score: sc)
        if let lastRel = releases.last, peakTs - lastRel.releaseMs < Self.minReleaseGapMs {
            // 若 1.5 秒內出現明顯更強的真正甩臂出手峰值，立即取代先前的拉臂小峰
            if sc > lastRel.score * 1.25 {
                releases[releases.count - 1] = ev
            }
            return
        }
        releases.append(ev)
    }
}
