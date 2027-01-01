import CoreGraphics
import CoreVideo
import Foundation

/// 540px short-side, signed three-frame differences and bounded trajectory linking.
enum TemporalBallTracker {
    struct ReleaseArm {
        let elbow: CGPoint
        let wrist: CGPoint

        func containsRelease(_ point: CGPoint, imageHeight: CGFloat) -> Bool {
            let dx = wrist.x - elbow.x
            let dy = wrist.y - elbow.y
            let forearm = hypot(dx, dy)
            guard forearm >= 4 else { return false }
            let along = max(0, min(0.7, ((point.x - wrist.x) * dx + (point.y - wrist.y) * dy) / (forearm * forearm)))
            let tolerance = min(imageHeight * 0.024, max(6, forearm * 0.42))
            return hypot(point.x - wrist.x - along * dx, point.y - wrist.y - along * dy) <= tolerance
        }
    }

    struct Exclusion {
        let body: CGRect?
        let heldBall: CGRect?
        let foreground: CGRect?
        let releaseArms: [ReleaseArm]
        let head: CGPoint?
        let headRadius: CGFloat
    }

    struct Frame {
        let timestampMs: Double
        let width: Int
        let height: Int
        let gray: [UInt8]
        var exclusion: Exclusion?

        init?(pixelBuffer: CVPixelBuffer, timestampMs: Double, exclusion: Exclusion?) {
            guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_32BGRA,
                  CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly) == kCVReturnSuccess else { return nil }
            defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
            guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
            let sourceWidth = CVPixelBufferGetWidth(pixelBuffer)
            let sourceHeight = CVPixelBufferGetHeight(pixelBuffer)
            let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
            let scale = min(1, 540.0 / Double(min(sourceWidth, sourceHeight)))
            let w = Int((Double(sourceWidth) * scale).rounded())
            let h = Int((Double(sourceHeight) * scale).rounded())
            guard w >= 32, h >= 32 else { return nil }
            let raw = base.assumingMemoryBound(to: UInt8.self)
            var pixels = [UInt8](repeating: 0, count: w * h)
            for y in 0..<h {
                let row = (y * sourceHeight / h) * rowBytes
                for x in 0..<w {
                    let offset = row + (x * sourceWidth / w) * 4
                    let value = 29 * Int(raw[offset]) + 150 * Int(raw[offset + 1]) + 77 * Int(raw[offset + 2])
                    pixels[y * w + x] = UInt8(value >> 8)
                }
            }
            self.timestampMs = timestampMs
            width = w
            height = h
            gray = pixels
            self.exclusion = exclusion
        }
        func catcherImage(around point: CGPoint?, videoSize: CGSize) -> (CGImage, CGRect)? {
            guard videoSize.width > 0, videoSize.height > 0 else { return nil }
            let sx = videoSize.width / CGFloat(width)
            let sy = videoSize.height / CGFloat(height)
            let side = max(1, Int((CGFloat(min(width, height)) * 0.24).rounded()))
            let cropWidth = point == nil ? width : side
            let cropHeight = point == nil ? height : side
            let left: Int
            let top: Int
            let pixels: Data
            if let point {
                left = max(0, min(width - side, Int((point.x / sx).rounded()) - side / 2))
                top = max(0, min(height - side, Int((point.y / sy).rounded()) - side / 2))
                var crop = Data()
                crop.reserveCapacity(side * side)
                for row in top..<(top + side) {
                    let start = row * width + left
                    crop.append(contentsOf: gray[start..<(start + side)])
                }
                pixels = crop
            } else {
                left = 0
                top = 0
                pixels = Data(gray)
            }
            guard let provider = CGDataProvider(data: pixels as CFData),
                  let image = CGImage(width: cropWidth, height: cropHeight, bitsPerComponent: 8, bitsPerPixel: 8,
                                      bytesPerRow: cropWidth, space: CGColorSpaceCreateDeviceGray(),
                                      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                      provider: provider, decode: nil, shouldInterpolate: false,
                                      intent: .defaultIntent) else { return nil }
            let bounds = CGRect(x: CGFloat(left) * sx, y: CGFloat(top) * sy,
                                width: CGFloat(cropWidth) * sx, height: CGFloat(cropHeight) * sy)
            return (image, bounds)
        }

    }

    static func bracketGloveContact(
        in track: [BallDetectionSample], catchMs: Double, glove: PitcherPoseGate.CatcherGlove
    ) -> [BallDetectionSample]? {
        guard track.count >= 9 else { return nil }
        func area(_ sample: BallDetectionSample) -> CGFloat { sample.width * sample.height }
        for index in 7..<(track.count - 1) {
            let previous = track[index - 1]
            let lastBall = track[index]
            let firstGlove = track[index + 1]
            let gap = firstGlove.timestampMs - lastBall.timestampMs
            guard lastBall.timestampMs >= catchMs - 160, firstGlove.timestampMs <= catchMs + 1,
                  gap > 0, gap <= 85, area(lastBall) <= area(previous) * 1.15,
                  area(firstGlove) >= max(area(lastBall), area(previous)) * 1.6,
                  glove.contains(CGPoint(x: lastBall.x, y: lastBall.y), wristRadius: 0.8),
                  glove.contains(CGPoint(x: firstGlove.x, y: firstGlove.y), wristRadius: 0.7) else { continue }
            let contact = BallDetectionSample(timestampMs: lastBall.timestampMs + gap / 2,
                                              x: lastBall.x, y: lastBall.y, width: lastBall.width,
                                              height: lastBall.height, confidence: lastBall.confidence)
            return Array(track.prefix(index)) + [contact]
        }
        return nil
    }

    static func clipAtGloveEntry(
        in track: [BallDetectionSample], catchMs: Double, frameTimesMs: [Double], glove: PitcherPoseGate.CatcherGlove
    ) -> [BallDetectionSample]? {
        guard track.count >= 9 else { return nil }
        func direction(_ a: BallDetectionSample, _ b: BallDetectionSample, _ c: BallDetectionSample) -> CGFloat {
            let x = b.x - a.x, y = b.y - a.y
            let dx = c.x - b.x, dy = c.y - b.y
            let length = hypot(x, y) * hypot(dx, dy)
            return length >= 1 ? (x * dx + y * dy) / length : 1
        }
        for i in 7..<(track.count - 1) {
            let previous = track[i - 1], point = track[i], next = track[i + 1]
            let end = track[track.count - 1]
            let gap = next.timestampMs - point.timestampMs
            let priorMs = point.timestampMs - previous.timestampMs
            guard point.timestampMs >= catchMs - 100, point.timestampMs < catchMs,
                  gap > 0, gap <= 85, priorMs > 0, point.timestampMs - track[i - 2].timestampMs <= 105,
                  hypot(end.x - point.x, end.y - point.y) <= 2.5 * max(point.width, point.height),
                  glove.contains(CGPoint(x: next.x, y: next.y), wristRadius: 0.85) else { continue }
            let incomingSpeed = Double(hypot(point.x - previous.x, point.y - previous.y)) / priorMs
            let nextSpeed = Double(hypot(next.x - point.x, next.y - point.y)) / gap
            let turned = gap <= 50 && direction(previous, point, next) < 0.80
            let slowedAcrossMissingSample = gap >= 1.65 * priorMs && nextSpeed < incomingSpeed * 0.68
            if direction(track[i - 2], previous, point) >= 0.90 && (turned || slowedAcrossMissingSample) {
                return Array(track.prefix(i + 1))
            }
        }
        for index in 7..<(track.count - 1) {
            let point = track[index]
            let next = track[index + 1]
            let gap = next.timestampMs - point.timestampMs
            guard point.timestampMs >= catchMs - 130, point.timestampMs < catchMs, gap > 0, gap <= 140,
                  glove.contains(CGPoint(x: point.x, y: point.y), wristRadius: 0.28),
                  glove.contains(CGPoint(x: next.x, y: next.y)) else { continue }
            if gap > 65, let nextFrame = frameTimesMs.first(where: { $0 > point.timestampMs }) {
                let bracket = nextFrame - point.timestampMs
                if bracket <= 55 && bracket < gap {
                    let contact = BallDetectionSample(timestampMs: point.timestampMs + bracket / 2,
                                                      x: point.x, y: point.y, width: point.width,
                                                      height: point.height, confidence: point.confidence)
                    return Array(track.prefix(index)) + [contact]
                }
            }
            return Array(track.prefix(index + 1))
        }
        return nil
    }

    private struct Node {
        let sample: BallDetectionSample
        let polarity: Int8
    }

    private static func candidates(_ previous: Frame, _ current: Frame, _ next: Frame,
                                   videoSize: CGSize, horizontalBounds: ClosedRange<Double>?,
                                   applyForegroundExclusion: Bool,
                                   relaxedCameraMotion: Bool = false) -> [Node] {
        let w = current.width
        let h = current.height
        let sx = videoSize.width / CGFloat(w)
        let sy = videoSize.height / CGFloat(h)
        let xMin = Int(Double(w) * (horizontalBounds?.lowerBound ?? 0.02))
        let xMax = Int(Double(w) * (horizontalBounds?.upperBound ?? 0.98))
        let yMin = Int(Double(h) * 0.06)
        let yMax = Int(Double(h) * 0.80)
        var moved = 0
        var checked = 0
        for i in stride(from: 0, to: w * h, by: 97) {
            if abs(Int(current.gray[i]) - Int(previous.gray[i])) >= 14 ||
                abs(Int(current.gray[i]) - Int(next.gray[i])) >= 14 { moved += 1 }
            checked += 1
        }
        let maxMovedPct = relaxedCameraMotion ? 30 : 22
        guard moved * 100 <= checked * maxMovedPct else { return [] }

        let brightMin = relaxedCameraMotion ? 100 : 92
        let brightDiff = relaxedCameraMotion ? 18 : 14
        let darkBg = relaxedCameraMotion ? 175 : 170
        let darkDiff = relaxedCameraMotion ? 20 : 18
        var mask = [Int8](repeating: 0, count: w * h)
        for y in yMin..<yMax {
            for x in xMin..<xMax {
                let idx = y * w + x
                let c = Int(current.gray[idx])
                let p = Int(previous.gray[idx])
                let n = Int(next.gray[idx])
                if c >= brightMin, c - p >= brightDiff, c - n >= brightDiff { mask[idx] = 1 }
                else if p >= darkBg, n >= darkBg, p - c >= darkDiff, n - c >= darkDiff { mask[idx] = -1 }
            }
        }

        let scale = Double(min(w, h)) / 540
        let maxArea = max(160, Int((560 * scale * scale).rounded()))
        let maxDimension = max(20, Int((48 * scale).rounded()))
        let maxShortAxis = max(10, Int((18 * scale).rounded()))
        var output: [(Node, Int)] = []
        for y in yMin..<yMax {
            for x in xMin..<xMax {
                let idx = y * w + x
                let polarity = mask[idx]
                guard polarity != 0 else { continue }
                mask[idx] = 0
                var queue = [idx]
                var head = 0
                var sumX = 0, sumY = 0
                var left = x, right = x, top = y, bottom = y
                while head < queue.count {
                    let i = queue[head]
                    head += 1
                    let a = i % w, b = i / w
                    sumX += a
                    sumY += b
                    left = min(left, a); right = max(right, a)
                    top = min(top, b); bottom = max(bottom, b)
                    if a > xMin, mask[i - 1] == polarity { mask[i - 1] = 0; queue.append(i - 1) }
                    if a + 1 < xMax, mask[i + 1] == polarity { mask[i + 1] = 0; queue.append(i + 1) }
                    if b > yMin, mask[i - w] == polarity { mask[i - w] = 0; queue.append(i - w) }
                    if b + 1 < yMax, mask[i + w] == polarity { mask[i + w] = 0; queue.append(i + w) }
                }

                let area = queue.count
                let bw = right - left + 1
                let bh = bottom - top + 1
                guard area >= 2, area <= maxArea,
                      max(bw, bh) <= maxDimension,
                      min(bw, bh) <= maxShortAxis,
                      Double(max(bw, bh)) / Double(max(1, min(bw, bh))) <= 5.5 else { continue }
                let point = CGPoint(x: sx * CGFloat(sumX) / CGFloat(area), y: sy * CGFloat(sumY) / CGFloat(area))
                if applyForegroundExclusion {
                    guard horizontalBounds != nil || current.exclusion?.body?.contains(point) != true,
                          current.exclusion?.heldBall?.contains(point) != true else { continue }
                }
                let sample = BallDetectionSample(timestampMs: current.timestampMs, x: point.x, y: point.y,
                                                 width: CGFloat(bw) * sx, height: CGFloat(bh) * sy, confidence: 0.55)
                output.append((Node(sample: sample, polarity: polarity), area))
            }
        }
        return output.sorted { lhs, rhs in
            let a = abs(lhs.1 - 10), b = abs(rhs.1 - 10)
            return a == b ? lhs.0.sample.x < rhs.0.sample.x : a < b
        }.prefix(horizontalBounds == nil ? 36 : 72).map { $0.0 }
    }

    private static func hasApproachingPerspective(_ track: [BallDetectionSample]) -> Bool {
        let third = track.count / 3
        guard third >= 2 else { return false }
        let early = track.prefix(third)
        let middle = track.dropFirst(third).dropLast(third)
        let late = track.suffix(third)
        func medianSize(_ part: ArraySlice<BallDetectionSample>) -> CGFloat {
            let sizes = part.map { sqrt(max(1.0, $0.width * $0.height)) }.sorted()
            return sizes[sizes.count / 2]
        }
        func rate(_ part: ArraySlice<BallDetectionSample>) -> CGFloat {
            guard let a = part.first, let b = part.last else { return 0 }
            return hypot(b.x - a.x, b.y - a.y) / CGFloat(max(1, b.timestampMs - a.timestampMs))
        }
        let established = max(medianSize(early), medianSize(middle))
        let ending = medianSize(late)
        return ending >= established * 1.55 || (ending >= established * 1.1 && rate(late) >= 1.38 * rate(early))
    }

    /// 沿運動方向合併同極性斷裂拖影碎塊（間距 <= max(8, spd*0.5) 且垂直切線偏差 <= 4px，換算為影片像素尺度）
    private static func mergeCollinearFragments(
        _ nodes: [Node],
        ux: CGFloat,
        uy: CGFloat,
        predStepPx: CGFloat,
        scaleToVideo: CGFloat,
        maxLongPx: CGFloat,
        maxShortPx: CGFloat
    ) -> [Node] {
        guard nodes.count > 1 else { return nodes }
        let alongLimit = max(8.0 * scaleToVideo, predStepPx * 0.5)
        let perpLimit = 4.0 * scaleToVideo
        var used = [Bool](repeating: false, count: nodes.count)
        var merged: [Node] = []
        for i in 0..<nodes.count {
            if used[i] { continue }
            used[i] = true
            var group = [nodes[i]]
            var changed = true
            while changed {
                changed = false
                let gx0 = group.map { $0.sample.x - $0.sample.width * 0.5 }.min() ?? 0
                let gx1 = group.map { $0.sample.x + $0.sample.width * 0.5 }.max() ?? 0
                let gy0 = group.map { $0.sample.y - $0.sample.height * 0.5 }.min() ?? 0
                let gy1 = group.map { $0.sample.y + $0.sample.height * 0.5 }.max() ?? 0
                let gcx = (gx0 + gx1) * 0.5
                let gcy = (gy0 + gy1) * 0.5
                for j in 0..<nodes.count where !used[j] && nodes[j].polarity == nodes[i].polarity {
                    let cand = nodes[j].sample
                    let dx = cand.x - gcx
                    let dy = cand.y - gcy
                    let alongProj = dx * ux + dy * uy
                    let perpDist = abs(-dx * uy + dy * ux)
                    let gapAlong = max(0, abs(alongProj) - (max(gx1 - gx0, gy1 - gy0) + max(cand.width, cand.height)) * 0.5)
                    if gapAlong <= alongLimit && perpDist <= perpLimit {
                        let nx0 = min(gx0, cand.x - cand.width * 0.5)
                        let nx1 = max(gx1, cand.x + cand.width * 0.5)
                        let ny0 = min(gy0, cand.y - cand.height * 0.5)
                        let ny1 = max(gy1, cand.y + cand.height * 0.5)
                        let nw = nx1 - nx0
                        let nh = ny1 - ny0
                        let aspect = max(nw, nh) / max(1.0, min(nw, nh))
                        if max(nw, nh) <= maxLongPx && min(nw, nh) <= maxShortPx && aspect <= 5.5 {
                            group.append(nodes[j])
                            used[j] = true
                            changed = true
                        }
                    }
                }
            }
            if group.count == 1 {
                merged.append(group[0])
            } else {
                let x0 = group.map { $0.sample.x - $0.sample.width * 0.5 }.min() ?? 0
                let x1 = group.map { $0.sample.x + $0.sample.width * 0.5 }.max() ?? 0
                let y0 = group.map { $0.sample.y - $0.sample.height * 0.5 }.min() ?? 0
                let y1 = group.map { $0.sample.y + $0.sample.height * 0.5 }.max() ?? 0
                let sample = BallDetectionSample(
                    timestampMs: group[0].sample.timestampMs,
                    x: (x0 + x1) * 0.5,
                    y: (y0 + y1) * 0.5,
                    width: max(1.0, x1 - x0),
                    height: max(1.0, y1 - y0),
                    confidence: group.map(\.sample.confidence).max() ?? 0.55
                )
                merged.append(Node(sample: sample, polarity: group[0].polarity))
            }
        }
        return merged
    }

    /// 針對中間模糊幀在預測窗內執行低對比度局部補采（亮球 c>=78, d1>=9, d2>=9；暗球 d1<=-12, d2<=-12）
    private static func recoverLowContrastNode(
        previous: Frame,
        current: Frame,
        next: Frame,
        predXVideo: CGFloat,
        predYVideo: CGFloat,
        ux: CGFloat,
        uy: CGFloat,
        predStepPx: CGFloat,
        polarityTarget: Int8,
        videoSize: CGSize,
        applyForegroundExclusion: Bool
    ) -> Node? {
        let w = current.width
        let h = current.height
        guard previous.gray.count == w * h, next.gray.count == w * h else { return nil }
        let sx = videoSize.width / CGFloat(w)
        let sy = videoSize.height / CGFloat(h)
        let scaleToVideo = max(sx, sy)
        let scaleProc = Double(min(w, h)) / 540.0
        let maxDimProc = max(20, Int((48.0 * scaleProc).rounded()))
        let maxShortProc = max(10, Int((18.0 * scaleProc).rounded()))
        let maxAreaProc = max(160, Int((560.0 * scaleProc * scaleProc).rounded()))

        let predPx = predXVideo / sx
        let predPy = predYVideo / sy
        let searchProc = Int(max(12.0, min(40.0, Double(predStepPx / scaleToVideo) * 0.6)).rounded())
        let x0 = max(Int(Double(w) * 0.02), Int(predPx.rounded()) - searchProc)
        let x1 = min(Int(Double(w) * 0.98), Int(predPx.rounded()) + searchProc + 1)
        let y0 = max(Int(Double(h) * 0.06), Int(predPy.rounded()) - searchProc)
        let y1 = min(Int(Double(h) * 0.80), Int(predPy.rounded()) + searchProc + 1)
        guard x1 > x0 + 2, y1 > y0 + 2 else { return nil }

        let patchW = x1 - x0
        let patchH = y1 - y0
        var mask = [Bool](repeating: false, count: patchW * patchH)
        var hitCount = 0
        for py in y0..<y1 {
            for px in x0..<x1 {
                let idx = py * w + px
                let c = Int(current.gray[idx])
                let p = Int(previous.gray[idx])
                let n = Int(next.gray[idx])
                let ok: Bool
                if polarityTarget == 1 {
                    ok = c >= 78 && (c - p) >= 9 && (c - n) >= 9
                } else {
                    ok = p >= 150 && n >= 150 && (p - c) >= 12 && (n - c) >= 12
                }
                if ok {
                    mask[(py - y0) * patchW + (px - x0)] = true
                    hitCount += 1
                }
            }
        }
        guard hitCount >= 2 else { return nil }

        var nodes: [Node] = []
        for py in 0..<patchH {
            for px in 0..<patchW {
                let startIdx = py * patchW + px
                guard mask[startIdx] else { continue }
                mask[startIdx] = false
                var queue = [startIdx]
                var head = 0
                var sumX = 0, sumY = 0
                var minPx = px, maxPx = px, minPy = py, maxPy = py
                while head < queue.count {
                    let cur = queue[head]
                    head += 1
                    let cx = cur % patchW
                    let cy = cur / patchW
                    sumX += cx + x0
                    sumY += cy + y0
                    minPx = min(minPx, cx); maxPx = max(maxPx, cx)
                    minPy = min(minPy, cy); maxPy = max(maxPy, cy)
                    if cx > 0, mask[cur - 1] { mask[cur - 1] = false; queue.append(cur - 1) }
                    if cx + 1 < patchW, mask[cur + 1] { mask[cur + 1] = false; queue.append(cur + 1) }
                    if cy > 0, mask[cur - patchW] { mask[cur - patchW] = false; queue.append(cur - patchW) }
                    if cy + 1 < patchH, mask[cur + patchW] { mask[cur + patchW] = false; queue.append(cur + patchW) }
                }
                let area = queue.count
                let bw = maxPx - minPx + 1
                let bh = maxPy - minPy + 1
                guard area >= 2, area <= maxAreaProc,
                      max(bw, bh) <= maxDimProc,
                      min(bw, bh) <= maxShortProc,
                      Double(max(bw, bh)) / Double(max(1, min(bw, bh))) <= 5.5 else { continue }
                let point = CGPoint(x: sx * CGFloat(sumX) / CGFloat(area), y: sy * CGFloat(sumY) / CGFloat(area))
                if applyForegroundExclusion {
                    guard current.exclusion?.body?.contains(point) != true,
                          current.exclusion?.heldBall?.contains(point) != true else { continue }
                }
                let sample = BallDetectionSample(
                    timestampMs: current.timestampMs,
                    x: point.x,
                    y: point.y,
                    width: CGFloat(bw) * sx,
                    height: CGFloat(bh) * sy,
                    confidence: 0.48
                )
                nodes.append(Node(sample: sample, polarity: polarityTarget))
            }
        }
        guard !nodes.isEmpty else { return nil }
        let merged = mergeCollinearFragments(
            nodes, ux: ux, uy: uy, predStepPx: predStepPx, scaleToVideo: scaleToVideo,
            maxLongPx: CGFloat(maxDimProc) * scaleToVideo, maxShortPx: CGFloat(maxShortProc) * scaleToVideo
        )
        let maxTol = max(12.0 * scaleToVideo, predStepPx * 0.6)
        return merged.min(by: {
            hypot($0.sample.x - predXVideo, $0.sample.y - predYVideo) < hypot($1.sample.x - predXVideo, $1.sample.y - predYVideo)
        }).flatMap { best in
            hypot(best.sample.x - predXVideo, best.sample.y - predYVideo) <= maxTol ? best : nil
        }
    }

    static func tracks(in frames: [Frame], videoSize: CGSize, releaseMs: Double?,
                       horizontalBounds: ClosedRange<Double>? = nil,
                       differenceIntervalMs: Double = 33,
                       cameraAngle: CameraAngleMode = .behindPitcher) -> [[BallDetectionSample]] {
        let primary = runTracksPass(
            in: frames, videoSize: videoSize, releaseMs: releaseMs,
            horizontalBounds: horizontalBounds, differenceIntervalMs: differenceIntervalMs,
            cameraAngle: cameraAngle, relaxedCameraMotion: false
        )
        if !primary.isEmpty || horizontalBounds != nil || differenceIntervalMs >= 50.0 {
            return primary
        }
        let multiScale = runTracksPass(
            in: frames, videoSize: videoSize, releaseMs: releaseMs,
            horizontalBounds: horizontalBounds, differenceIntervalMs: 58.0,
            cameraAngle: cameraAngle, relaxedCameraMotion: false
        )
        if !multiScale.isEmpty {
            return multiScale
        }
        // 輕度手持微晃高對比度兜底：僅在嚴格模式無檢出時啟用
        return runTracksPass(
            in: frames, videoSize: videoSize, releaseMs: releaseMs,
            horizontalBounds: horizontalBounds, differenceIntervalMs: differenceIntervalMs,
            cameraAngle: cameraAngle, relaxedCameraMotion: true
        )
    }

    private static func runTracksPass(in frames: [Frame], videoSize: CGSize, releaseMs: Double?,
                                      horizontalBounds: ClosedRange<Double>? = nil,
                                      differenceIntervalMs: Double = 33,
                                      cameraAngle: CameraAngleMode = .behindPitcher,
                                      relaxedCameraMotion: Bool = false) -> [[BallDetectionSample]] {
        guard frames.count >= 7, let first = frames.first else { return [] }
        let stride = max(1, Int((differenceIntervalMs * Double(frames.count - 1) /
                                 max(1, (frames.last?.timestampMs ?? first.timestampMs) - first.timestampMs)).rounded()))
        guard frames.count > 2 * stride + 4 else { return [] }
        var active: [[Node]] = []
        var completed: [[Node]] = []
        let width = videoSize.width
        let firstProcScale = Double(min(first.width, first.height)) / 540.0
        let scaleToVideo = max(width / CGFloat(max(1, first.width)), videoSize.height / CGFloat(max(1, first.height)))
        let maxLongVideo = CGFloat(max(20, Int((48.0 * firstProcScale).rounded()))) * scaleToVideo
        let maxShortVideo = CGFloat(max(10, Int((18.0 * firstProcScale).rounded()))) * scaleToVideo
        for i in stride..<(frames.count - stride) {
            let frame = frames[i]
            let timestamp = frame.timestampMs
            if let anchor = releaseMs, timestamp < anchor - 100 || timestamp > anchor + 1200 { continue }
            guard frames[i - stride].gray.count == frame.gray.count,
                  frames[i + stride].gray.count == frame.gray.count else { continue }
            let points = candidates(frames[i - stride], frame, frames[i + stride],
                                    videoSize: videoSize, horizontalBounds: horizontalBounds,
                                    applyForegroundExclusion: cameraAngle == .behindPitcher,
                                    relaxedCameraMotion: relaxedCameraMotion)
            var nextActive: [[Node]] = []
            for track in active {
                guard let lastNode = track.last else { continue }
                let last = lastNode.sample
                let duration = timestamp - track[0].sample.timestampMs
                let gap = timestamp - last.timestampMs
                if gap > 100 || duration > 950 {
                    if track.count >= 6 { completed.append(track) }
                    continue
                }
                nextActive.append(track)
                let previous = track.count > 1 ? track[track.count - 2].sample : nil
                let perspective: CGFloat = cameraAngle == .behindCatcher ? 1.08 : 1
                let factor = previous.map { CGFloat(gap / max(1, last.timestampMs - $0.timestampMs)) * perspective } ?? 0
                let stepVecX = (last.x - (previous?.x ?? last.x)) * factor
                let stepVecY = (last.y - (previous?.y ?? last.y)) * factor
                let px = last.x + stepVecX
                let py = last.y + stepVecY
                let startRadius: CGFloat = horizontalBounds == nil ? 0.10 : 0.16
                let searchRadius = max(12, width * (previous == nil ? startRadius : 0.038))
                let predStepPx = hypot(stepVecX, stepVecY)
                let dirNorm = max(1e-4, predStepPx)
                let ux = previous == nil ? CGFloat(1.0) : stepVecX / dirNorm
                let uy = previous == nil ? CGFloat(0.0) : stepVecY / dirNorm
                let samePolPoints = points.filter { $0.polarity == lastNode.polarity }
                let candidatePool = previous == nil ? samePolPoints : mergeCollinearFragments(
                    samePolPoints, ux: ux, uy: uy, predStepPx: predStepPx, scaleToVideo: scaleToVideo,
                    maxLongPx: maxLongVideo, maxShortPx: maxShortVideo
                )
                let ranked = candidatePool.compactMap { node -> (Node, CGFloat)? in
                    let sample = node.sample
                    let error = hypot(sample.x - px, sample.y - py)
                    guard error <= searchRadius, hypot(sample.x - last.x, sample.y - last.y) >= 1.5 else { return nil }
                    return (node, error)
                }.sorted { $0.1 < $1.1 }
                if !ranked.isEmpty {
                    for (node, _) in ranked.prefix(2) { nextActive.append(track + [node]) }
                } else if track.count >= 2, predStepPx >= 1.5,
                          let recovered = recoverLowContrastNode(
                            previous: frames[i - stride], current: frame, next: frames[i + stride],
                            predXVideo: px, predYVideo: py, ux: ux, uy: uy, predStepPx: predStepPx,
                            polarityTarget: lastNode.polarity, videoSize: videoSize,
                            applyForegroundExclusion: cameraAngle == .behindPitcher
                          ),
                          hypot(recovered.sample.x - last.x, recovered.sample.y - last.y) >= 1.5 {
                    nextActive.append(track + [recovered])
                }
            }
            if releaseMs == nil || timestamp <= (releaseMs ?? timestamp) + (horizontalBounds == nil ? 250 : 460) {
                let seeds = points.filter { node in
                    guard cameraAngle == .behindCatcher else { return true }
                    let sample = node.sample
                    guard max(sample.width, sample.height) <= max(5, min(videoSize.width, videoSize.height) * 0.024)
                    else { return false }
                    guard let exclusion = frame.exclusion, let head = exclusion.head else { return true }
                    return hypot(sample.x - head.x, sample.y - head.y) > exclusion.headRadius
                }
                nextActive.append(contentsOf: seeds.map { [$0] })
            }
            active = Array(nextActive.sorted {
                if $0.count != $1.count { return $0.count > $1.count }
                return ($0.last?.sample.timestampMs ?? 0) > ($1.last?.sample.timestampMs ?? 0)
            }.prefix(96))
        }
        completed += active
        return completed.compactMap { track -> [BallDetectionSample]? in
            guard track.count >= 6, let a = track.first?.sample, let b = track.last?.sample,
                  (320.0...920.0).contains(b.timestampMs - a.timestampMs) else { return nil }
            let span = hypot(b.x - a.x, b.y - a.y)
            let length = zip(track, track.dropFirst()).reduce(CGFloat.zero) {
                $0 + hypot($1.1.sample.x - $1.0.sample.x, $1.1.sample.y - $1.0.sample.y)
            }
            guard span >= width * 0.018, span >= length * 0.52 else { return nil }
            let samples = track.map { $0.sample }
            if cameraAngle == .behindCatcher && !hasApproachingPerspective(samples) { return nil }
            return samples
        }.sorted { $0.count > $1.count }
    }
}
