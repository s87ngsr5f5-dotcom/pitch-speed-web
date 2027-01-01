import AVFoundation
import CoreImage
import Foundation
import Photos
import QuartzCore
import SwiftUI
import UIKit
import Vision

/// 相機目標幀率與實測幀率遙測狀態
struct FpsTelemetry: Equatable {
    let targetFps: Int
    let measuredFps: Double
    let isBelowTarget: Bool
}

/// Continuous 60fps rear camera + CoreML Apple Neural Engine 640px/320px ball tracker +
/// static background noise suppression + seamless hardware H.264 auto-recording into iPhone Photos.
final class CameraManager: NSObject, ObservableObject {
    let session = AVCaptureSession()

    @Published var isRunning = false
    @Published var activeFps: Int = 60
    @Published var fpsTelemetry = FpsTelemetry(targetFps: 60, measuredFps: 60, isBelowTarget: false)
    @Published var isModelReady = false
    @Published var statusText = "準備中..."
    @Published var reviewFrame: UIImage?
    @Published var isReviewingImport = false
    private var importedTimelines: [UUID: (url: URL, timestampMs: Double)] = [:]
    private var reviewToken = UUID()
    private var liveSuspended = false
    @Published var liveDots: [CGPoint] = []
    @Published private(set) var liveEstimate: MeasuredPitch?
    @Published var currentPitch: MeasuredPitch?
    @Published var pitchHistory: [MeasuredPitch] = []
    @Published var videoSize: CGSize = CGSize(width: 720, height: 1280)

    // User settings
    @Published var modelMode: DetectorModelMode = .highRes640
    @Published var cameraAngle: CameraAngleMode = .behindPitcher
    @Published var distanceMeters: Double = 18.44
    @Published var preferredFps: Int = 60
    @Published var autoSaveToPhotos: Bool = true

    private let videoQueue = DispatchQueue(label: "com.smartscout.camera.video", qos: .userInteractive)
    private let inferenceQueue = DispatchQueue(label: "com.smartscout.camera.inference", qos: .userInitiated)
    private let modelLoad = DispatchGroup()
    private var detector: CoreMLBallDetector?
    private var availableModes: Set<DetectorModelMode> = []
    private var inferencePending = false
    private var startRequest: UUID?
    private let physics = PitchPhysicsEngine()
    /// 投手骨架出手閘門：球還在手上（準備期 / 抬腿期）一律不測速
    private var poseGate = PitcherPoseGate()
    private var liveReleases: [PoseReleaseEvent] = []

    private let temporalQueue = DispatchQueue(label: "com.smartscout.camera.temporal", qos: .userInitiated)
    private var liveMotionFrames: [TemporalBallTracker.Frame] = []
    private var recentFramePtsMs: [Double] = []
    private var lastTelemetryUpdateMs = -Double.infinity
    private var flightCalibration: FlightCalibration?
    private var calibrationToken = UUID()
    private var calibratedScanPending = false
    private var lastCalibrationScanMs = -Double.infinity
    private var lastCalibratedArrivalMs = -Double.infinity
    private var lastPreviewSize = CGSize.zero
    private var livePoseAngle: CameraAngleMode = .behindPitcher
    private var liveDistance: Double = 18.44
    private var pendingLiveRefinements = 0
    private var lastPoseRefinementMs = -Double.infinity
    private var lastQuickReleaseMs = -Double.infinity
    private var lastLivePitchReleaseMs = -Double.infinity
    private var activeTrack: [BallDetectionSample] = []
    private var ballReleaseHint: MeasuredPitch?
    private var nextPitchNumber: Int = 1

    func setFlightCalibration(_ calibration: FlightCalibration?) {
        currentPitch = nil
        liveEstimate = nil
        liveDots = []
        statusText = calibration == nil ? "等待投球" : "校準完成，等待投球"
        videoQueue.async {
            self.resetCaptureWindow()
            self.flightCalibration = calibration
        }
    }

    // Only the capture queue mutates the buffer. Old inference jobs retain their own gate.
    private func resetCaptureWindow() {
        calibrationToken = UUID()
        calibratedScanPending = false
        lastCalibrationScanMs = -.infinity
        lastCalibratedArrivalMs = -.infinity
        lastPoseRefinementMs = -.infinity
        lastQuickReleaseMs = -.infinity
        lastLivePitchReleaseMs = -.infinity
        recentFramePtsMs.removeAll()
        lastTelemetryUpdateMs = -.infinity
        liveMotionFrames.removeAll()
        activeTrack.removeAll()
        recentBallFrames.removeAll()
        staticBallBins.removeAll()
        ballReleaseHint = nil
        liveReleases.removeAll()
        poseGate = PitcherPoseGate()
        DispatchQueue.main.async {
            self.liveEstimate = nil
            self.liveDots = []
        }
    }

    private func scanCalibratedFlight(_ calibration: FlightCalibration, at time: Double, size: CGSize) {
        guard !calibratedScanPending, time - lastCalibrationScanMs >= 300,
              let first = liveMotionFrames.first, time - first.timestampMs >= 420 else { return }
        calibratedScanPending = true
        lastCalibrationScanMs = time
        let token = calibrationToken
        let frames = liveMotionFrames.filter { time - $0.timestampMs <= 3000 }
        let left = max(0, min(calibration.release.x - calibration.releaseHalfWidth,
                              calibration.arrival.x - calibration.arrivalHalfWidth) - 0.04)
        let right = min(1, max(calibration.release.x + calibration.releaseHalfWidth,
                               calibration.arrival.x + calibration.arrivalHalfWidth) + 0.04)
        let releaseMs = calibration.angle == .behindPitcher ? liveReleases.reversed().first {
            time - $0.releaseMs >= 750 && time - $0.releaseMs <= 2450
        }?.releaseMs : nil
        temporalQueue.async {
            func measureTracks(near release: Double?) -> [CalibratedFlight] {
                TemporalBallTracker.tracks(in: frames, videoSize: size, releaseMs: release,
                                           horizontalBounds: Double(left)...Double(right), cameraAngle: calibration.angle)
                    .filter { $0.count >= 8 }.compactMap { calibration.measure($0, videoSize: size) }
            }
            let guided = measureTracks(near: releaseMs)
            let measurements = guided.isEmpty && releaseMs != nil ? measureTracks(near: nil) : guided
            self.videoQueue.async {
                guard self.calibrationToken == token else { return }
                self.calibratedScanPending = false
                guard !self.liveSuspended,
                      let result = measurements.filter({ $0.arrivalMs > self.lastCalibratedArrivalMs + 1050 })
                    .min(by: { $0.arrivalMs < $1.arrivalMs }) else { return }
                self.lastCalibratedArrivalMs = result.arrivalMs
                DispatchQueue.main.async {
                    self.statusText = String(format: "平均球速 %.1f km/h（影格範圍 %.1f–%.1f）",
                                             result.averageKmh, result.minKmh, result.maxKmh)
                }
            }
        }
    }

    // Rolling 90-frame static background pixel-bin suppressor (prevents lights/logos stealing the ball)
    private var recentBallFrames: [[BallDetectionSample]] = []
    private var staticBallBins: Set<Int> = []

    // Rolling hardware H.264 AVAssetWriter segment recorder (never interrupts camera!)
    private var assetWriter: AVAssetWriter?
    private var writerInput: AVAssetWriterInput?
    private var currentSegmentUrl: URL?
    private var segmentStartedAt: Date = Date()
    private var isRotatingWriter = false

    override init() {
        super.init()
        modelLoad.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            let detector = CoreMLBallDetector()
            self.videoQueue.async {
                self.detector = detector
                self.modelLoad.leave()
                DispatchQueue.main.async {
                    self.availableModes = Set(DetectorModelMode.allCases.filter { detector.hasModel($0) })
                    self.isModelReady = detector.isReady
                    if !detector.hasModel(.highRes640) && detector.hasModel(.fast320) {
                        self.modelMode = .fast320
                    }
                    if self.isRunning && !self.isReviewingImport {
                        self.statusText = detector.isReady
                            ? "\(self.activeFps)fps \(self.modelMode.label) 等待投球" : "正在使用影格差分測速"
                    }
                }
            }
        }
    }

    func toggleModelMode() {
        let target: DetectorModelMode = (modelMode == .highRes640) ? .fast320 : .highRes640
        guard availableModes.contains(target) else { return }
        modelMode = target
        videoQueue.async { [weak self] in
            self?.recentBallFrames.removeAll()
            self?.staticBallBins.removeAll()
            self?.activeTrack.removeAll()
        }
        statusText = "\(activeFps)fps \(target.label) 連續測速中"
    }

    /// 切換 60fps / 120fps 高速錄影（若裝置支援 120fps，時間誤差可減半）
    func toggleHighSpeedFps() {
        guard isRunning else { return }
        preferredFps = (preferredFps == 60) ? 120 : 60
        videoQueue.async { [weak self] in
            guard let self else { return }
            self.finishCurrentSegment(saveToPhotos: false)
            if self.session.isRunning { self.session.stopRunning() }
            self.configureSession()
        }
    }

    func start() {
        videoQueue.async { [weak self] in
            guard let self, !self.session.isRunning, self.startRequest == nil else { return }
            let request = UUID()
            self.startRequest = request
            AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                self?.videoQueue.async { [weak self] in
                    guard let self, self.startRequest == request else { return }
                    self.startRequest = nil
                    guard granted else {
                        DispatchQueue.main.async { self.statusText = "請在設定中開啟相機權限" }
                        return
                    }
                    self.configureSession()
                }
            }
        }
    }

    func stop() {
        videoQueue.async { [weak self] in
            guard let self else { return }
            self.startRequest = nil
            self.resetCaptureWindow()
            self.finishCurrentSegment(saveToPhotos: false)
            if self.session.isRunning {
                self.session.stopRunning()
            }
            DispatchQueue.main.async { self.isRunning = false }
        }
    }

    private func configureSession() {
        resetCaptureWindow()
        DispatchQueue.main.async { self.isRunning = false }
        session.beginConfiguration()
        for input in session.inputs { session.removeInput(input) }
        for output in session.outputs { session.removeOutput(output) }
        session.sessionPreset = .inputPriority

        guard let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let input = try? AVCaptureDeviceInput(device: device),
              session.canAddInput(input) else {
            session.commitConfiguration()
            DispatchQueue.main.async { self.statusText = "無法啟動後置鏡頭" }
            return
        }
        session.addInput(input)

        let targetFps = Double(preferredFps)
        var chosenFormat: AVCaptureDevice.Format?
        var chosenFps: Double = 0
        for format in device.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            guard dims.width >= 1280, dims.width <= 1920 else { continue }
            for range in format.videoSupportedFrameRateRanges {
                let fps = min(targetFps, floor(range.maxFrameRate))
                guard fps >= range.minFrameRate, fps >= 24 else { continue }
                if fps > chosenFps || (fps == chosenFps && dims.width == 1280) {
                    chosenFormat = format
                    chosenFps = fps
                }
            }
        }

        if let fmt = chosenFormat {
            do {
                try device.lockForConfiguration()
                device.activeFormat = fmt
                let dur = CMTime(value: 1, timescale: CMTimeScale(chosenFps))
                device.activeVideoMinFrameDuration = dur
                device.activeVideoMaxFrameDuration = dur
                if device.isFocusModeSupported(.continuousAutoFocus) {
                    device.focusMode = .continuousAutoFocus
                }
                device.unlockForConfiguration()
            } catch {
                // fallback
            }
        }

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
        ]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: videoQueue)

        guard session.canAddOutput(output) else {
            session.commitConfiguration()
            DispatchQueue.main.async { self.statusText = "無法讀取相機影格，請重新開啟相機" }
            return
        }
        session.addOutput(output)
        if let conn = output.connection(with: .video), conn.isVideoOrientationSupported {
            conn.videoOrientation = .portrait
        }

        session.commitConfiguration()
        session.startRunning()
        let running = session.isRunning
        let period = CMTimeGetSeconds(device.activeVideoMinFrameDuration)
        let fps = period.isFinite && period > 0 ? Int((1 / period).rounded()) : max(30, Int(chosenFps))
        let target = Int(targetFps.rounded())
        DispatchQueue.main.async {
            self.activeFps = fps
            self.fpsTelemetry = FpsTelemetry(
                targetFps: target,
                measuredFps: Double(fps),
                isBelowTarget: fps > 0 && Double(fps) < Double(target) * 0.85
            )
            self.isRunning = running
            self.statusText = running ? "\(fps)fps 等待投球" : "相機啟動失敗，請重試"
        }
    }

    // MARK: - Rolling AVAssetWriter (Zero Camera Interruption)

    private func ensureWriterReady(for sampleBuffer: CMSampleBuffer, width: Int, height: Int) {
        if assetWriter != nil || isRotatingWriter { return }
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("pitch_\(UUID().uuidString).mp4")
        guard let writer = try? AVAssetWriter(outputURL: url, fileType: .mp4) else { return }

        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 6_000_000,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
            ],
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        input.expectsMediaDataInRealTime = true
        guard writer.canAdd(input) else { return }
        writer.add(input)

        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        writer.startWriting()
        writer.startSession(atSourceTime: pts)

        self.assetWriter = writer
        self.writerInput = input
        self.currentSegmentUrl = url
        self.segmentStartedAt = Date()
    }

    private func appendToWriter(_ sampleBuffer: CMSampleBuffer, width: Int, height: Int) {
        guard autoSaveToPhotos else { return }
        ensureWriterReady(for: sampleBuffer, width: width, height: height)
        if let input = writerInput, input.isReadyForMoreMediaData, assetWriter?.status == .writing {
            input.append(sampleBuffer)
        }
        if activeTrack.isEmpty && pendingLiveRefinements == 0 && Date().timeIntervalSince(segmentStartedAt) >= 6.0 {
            finishCurrentSegment(saveToPhotos: false)
        }
    }

    private func finishCurrentSegment(
        saveToPhotos: Bool,
        pitchForBurnIn: MeasuredPitch? = nil,
        completion: ((Bool) -> Void)? = nil
    ) {
        guard let writer = assetWriter, let url = currentSegmentUrl else {
            completion?(false)
            return
        }
        isRotatingWriter = true
        assetWriter = nil
        writerInput = nil
        currentSegmentUrl = nil

        if writer.status == .writing {
            writer.finishWriting { [weak self] in
                self?.videoQueue.async {
                    self?.isRotatingWriter = false
                }
                if saveToPhotos {
                    if let pitch = pitchForBurnIn {
                        self?.burnOverlayAndSaveToPhotos(inputUrl: url, pitch: pitch, completion: completion)
                    } else {
                        self?.saveVideoToPhotosLibrary(url: url, completion: completion)
                    }
                } else {
                    try? FileManager.default.removeItem(at: url)
                    completion?(false)
                }
            }
        } else {
            isRotatingWriter = false
            try? FileManager.default.removeItem(at: url)
            completion?(false)
        }
    }

    /// 背景硬體 H.264 燒錄「3D 漸細紅軌跡＋數據卡」後直接存入 iPhone 相簿（完全不中斷相機）
    private func burnOverlayAndSaveToPhotos(
        inputUrl: URL,
        pitch: MeasuredPitch,
        completion: ((Bool) -> Void)?
    ) {
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let asset = AVURLAsset(url: inputUrl)
            guard let videoTrack = asset.tracks(withMediaType: .video).first else {
                self?.saveVideoToPhotosLibrary(url: inputUrl, completion: completion)
                return
            }
            let composition = AVMutableComposition()
            guard let compTrack = composition.addMutableTrack(
                withMediaType: .video,
                preferredTrackID: kCMPersistentTrackID_Invalid
            ) else {
                self?.saveVideoToPhotosLibrary(url: inputUrl, completion: completion)
                return
            }
            let duration = asset.duration
            do {
                try compTrack.insertTimeRange(CMTimeRange(start: .zero, duration: duration), of: videoTrack, at: .zero)
            } catch {
                self?.saveVideoToPhotosLibrary(url: inputUrl, completion: completion)
                return
            }

            let renderSize = videoTrack.naturalSize
            let w = renderSize.width
            let h = renderSize.height
            guard w > 0, h > 0 else {
                self?.saveVideoToPhotosLibrary(url: inputUrl, completion: completion)
                return
            }

            // 建立 CoreAnimation 疊層（原點在左下角，需把 top-down 正規化 y 轉成 1 - y）
            let parentLayer = CALayer()
            parentLayer.frame = CGRect(x: 0, y: 0, width: w, height: h)
            let videoLayer = CALayer()
            videoLayer.frame = parentLayer.frame
            let overlayLayer = CALayer()
            overlayLayer.frame = parentLayer.frame

            // 1. 繪製 3D 漸細紅色彩帶軌跡
            let p0 = CGPoint(x: pitch.ribbon.startX * w, y: (1 - pitch.ribbon.startY) * h)
            let p1 = CGPoint(x: pitch.ribbon.ctrlX * w, y: (1 - pitch.ribbon.ctrlY) * h)
            let p2 = CGPoint(x: pitch.ribbon.endX * w, y: (1 - pitch.ribbon.endY) * h)
            let behindPitcher = pitch.cameraAngle == .behindPitcher
            let startR: CGFloat = behindPitcher ? w * 0.030 : w * 0.008
            let endR: CGFloat = behindPitcher ? w * 0.008 : w * 0.030
            let steps = 28
            var pts: [CGPoint] = []
            var radii: [CGFloat] = []
            for i in 0...steps {
                let t = CGFloat(i) / CGFloat(steps)
                let inv = 1 - t
                pts.append(CGPoint(
                    x: inv * inv * p0.x + 2 * inv * t * p1.x + t * t * p2.x,
                    y: inv * inv * p0.y + 2 * inv * t * p1.y + t * t * p2.y
                ))
                radii.append(startR + (endR - startR) * t)
            }
            var leftPts: [CGPoint] = []
            var rightPts: [CGPoint] = []
            for idx in 0..<pts.count {
                let prev = pts[max(0, idx - 1)]
                let next = pts[min(pts.count - 1, idx + 1)]
                let tx = next.x - prev.x
                let ty = next.y - prev.y
                let len = max(0.001, hypot(tx, ty))
                let nx = -ty / len
                let ny = tx / len
                let r = radii[idx]
                leftPts.append(CGPoint(x: pts[idx].x + nx * r, y: pts[idx].y + ny * r))
                rightPts.append(CGPoint(x: pts[idx].x - nx * r, y: pts[idx].y - ny * r))
            }
            let ribbonCG = CGMutablePath()
            if let first = leftPts.first {
                ribbonCG.move(to: first)
                for p in leftPts.dropFirst() { ribbonCG.addLine(to: p) }
                for p in rightPts.reversed() { ribbonCG.addLine(to: p) }
                ribbonCG.closeSubpath()
            }
            let ribbonLayer = CAShapeLayer()
            ribbonLayer.path = ribbonCG
            ribbonLayer.fillColor = UIColor(red: 0.94, green: 0.22, blue: 0.24, alpha: 0.86).cgColor
            overlayLayer.addSublayer(ribbonLayer)

            // 2. 繪製底部深色半透明 SmartScout 數據卡
            let cardH = max(120, h * 0.145)
            let cardMargin = w * 0.04
            let cardLayer = CALayer()
            cardLayer.frame = CGRect(x: cardMargin, y: cardMargin, width: w - cardMargin * 2, height: cardH)
            cardLayer.backgroundColor = UIColor(white: 0.06, alpha: 0.78).cgColor
            cardLayer.cornerRadius = 18
            cardLayer.borderWidth = 1.5
            cardLayer.borderColor = UIColor(white: 1.0, alpha: 0.16).cgColor

            let titleText = CATextLayer()
            titleText.string = String(format: "%.1f km/h   ·   %@", pitch.speedKmh, pitch.pitchType)
            titleText.fontSize = max(24, w * 0.048)
            titleText.foregroundColor = UIColor.white.cgColor
            titleText.alignmentMode = .left
            titleText.contentsScale = 2.0
            titleText.frame = CGRect(x: 20, y: cardH * 0.48, width: cardLayer.bounds.width - 40, height: cardH * 0.42)
            cardLayer.addSublayer(titleText)

            let subText = CATextLayer()
            subText.string = String(
                format: "VB %+.1f cm    HB %+.1f cm", pitch.verticalBreakCm, pitch.horizontalBreakCm
            )
            if let spin = pitch.totalSpinRpm, let efficiency = pitch.efficiencyPct, let direction = pitch.spinDirection {
                subText.string = (subText.string as? String ?? "") + "    \(spin) rpm   \(efficiency)%   \(direction)"
            }
            subText.fontSize = max(14, w * 0.025)
            subText.foregroundColor = UIColor(white: 0.85, alpha: 0.95).cgColor
            subText.alignmentMode = .left
            subText.contentsScale = 2.0
            subText.frame = CGRect(x: 20, y: cardH * 0.12, width: cardLayer.bounds.width - 40, height: cardH * 0.34)
            cardLayer.addSublayer(subText)

            overlayLayer.addSublayer(cardLayer)
            parentLayer.addSublayer(videoLayer)
            parentLayer.addSublayer(overlayLayer)

            let videoComp = AVMutableVideoComposition()
            videoComp.renderSize = renderSize
            let nominal = Double(videoTrack.nominalFrameRate)
            let fallbackFps = Double(self?.preferredFps ?? 60)
            let actualFps = (nominal.isFinite && nominal >= 20 && nominal <= 240) ? nominal : max(24, min(240, fallbackFps))
            videoComp.frameDuration = CMTime(value: 1, timescale: CMTimeScale(actualFps.rounded()))
            videoComp.animationTool = AVVideoCompositionCoreAnimationTool(
                postProcessingAsVideoLayer: videoLayer,
                in: parentLayer
            )
            let instruction = AVMutableVideoCompositionInstruction()
            instruction.timeRange = CMTimeRange(start: .zero, duration: duration)
            let layerInstruction = AVMutableVideoCompositionLayerInstruction(assetTrack: compTrack)
            instruction.layerInstructions = [layerInstruction]
            videoComp.instructions = [instruction]

            let outUrl = FileManager.default.temporaryDirectory
                .appendingPathComponent("smartscout_burn_\(UUID().uuidString).mp4")
            guard let exporter = AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetHighestQuality) else {
                self?.saveVideoToPhotosLibrary(url: inputUrl, completion: completion)
                return
            }
            exporter.outputURL = outUrl
            exporter.outputFileType = .mp4
            exporter.videoComposition = videoComp
            exporter.exportAsynchronously { [weak self] in
                try? FileManager.default.removeItem(at: inputUrl)
                if exporter.status == .completed {
                    self?.saveVideoToPhotosLibrary(url: outUrl, completion: completion)
                } else {
                    try? FileManager.default.removeItem(at: outUrl)
                    completion?(false)
                }
            }
        }
    }

    private func saveVideoToPhotosLibrary(url: URL, completion: ((Bool) -> Void)?) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                try? FileManager.default.removeItem(at: url)
                completion?(false)
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAssetFromVideo(atFileURL: url)
            }) { success, _ in
                try? FileManager.default.removeItem(at: url)
                completion?(success)
            }
        }
    }

    // MARK: - Static-Background Bin Suppressor & Trajectory Selector

    /// 依影片 preferredTransform 推算 Vision 需要的方向
    static func orientation(for t: CGAffineTransform) -> CGImagePropertyOrientation {
        if t.a == 0 && t.b == 1 && t.c == -1 && t.d == 0 { return .right }
        if t.a == 0 && t.b == -1 && t.c == 1 && t.d == 0 { return .left }
        if t.a == -1 && t.b == 0 && t.c == 0 && t.d == -1 { return .down }
        if t.a == -1 && t.b == 0 && t.c == 0 && t.d == 1 { return .upMirrored }
        if t.a == 1 && t.b == 0 && t.c == 0 && t.d == -1 { return .downMirrored }
        if t.a == 0 && t.b == 1 && t.c == 1 && t.d == 0 { return .leftMirrored }
        if t.a == 0 && t.b == -1 && t.c == -1 && t.d == 0 { return .rightMirrored }
        return .up
    }

    private static func binKey(x: CGFloat, y: CGFloat) -> Int {
        let bx = Int(x / 14.0)
        let by = Int(y / 14.0)
        return (bx & 0xFFFF) << 16 | (by & 0xFFFF)
    }

    private static func persistentBackgroundBins(_ frames: [[BallDetectionSample]]) -> Set<Int> {
        var byBin: [Int: [BallDetectionSample]] = [:]
        for frame in frames {
            var seen = Set<Int>()
            for ball in frame {
                let key = binKey(x: ball.x, y: ball.y)
                if seen.insert(key).inserted { byBin[key, default: []].append(ball) }
            }
        }
        return Set(byBin.compactMap { entry in
            let samples = entry.value
            guard samples.count >= 6, let first = samples.first, let last = samples.last,
                  last.timestampMs - first.timestampMs >= 450 else { return nil }
            let trim = samples.count / 10
            func spread(_ sorted: [CGFloat]) -> CGFloat {
                sorted[sorted.count - 1 - trim] - sorted[trim]
            }
            let sizes = samples.map { max($0.width, $0.height) }.sorted()
            let centerSpread = hypot(spread(samples.map { $0.x }.sorted()), spread(samples.map { $0.y }.sorted()))
            return centerSpread <= 4 && spread(sizes) <= max(2, sizes[sizes.count / 2] * 0.24) ? entry.key : nil
        })
    }

    private func updateLiveStaticBins(candidates: [BallDetectionSample]) {
        recentBallFrames.append(candidates)
        if recentBallFrames.count > 90 { recentBallFrames.removeFirst() }
        staticBallBins = Self.persistentBackgroundBins(recentBallFrames)
    }

    private func selectBestDynamicCandidate(
        candidates: [BallDetectionSample],
        staticBins: Set<Int>,
        track: [BallDetectionSample],
        frameWidth: CGFloat,
        primaryConf: Float
    ) -> BallDetectionSample? {
        let dynamic = candidates.filter { !staticBins.contains(Self.binKey(x: $0.x, y: $0.y)) }
        guard !dynamic.isEmpty else { return nil }
        let ts = dynamic[0].timestampMs
        let inFlight = track.count >= 2 && (ts - track.last!.timestampMs) <= PitchPhysicsEngine.maxSampleGapMs
        if inFlight {
            let p1 = track[track.count - 2]
            let p2 = track[track.count - 1]
            let dtPrev = max(1.0, p2.timestampMs - p1.timestampMs)
            let dtNow = ts - p2.timestampMs
            let vx = (p2.x - p1.x) / CGFloat(dtPrev)
            let vy = (p2.y - p1.y) / CGFloat(dtPrev)
            let predX = p2.x + vx * CGFloat(dtNow)
            let predY = p2.y + vy * CGFloat(dtNow)
            let radius = max(46.0, frameWidth * 0.14)
            let near = dynamic.filter { hypot($0.x - predX, $0.y - predY) <= radius }
            if let closest = near.min(by: { hypot($0.x - predX, $0.y - predY) < hypot($1.x - predX, $1.y - predY) }) {
                return closest
            }
        }
        if !(track.count >= 4 && inFlight) {
            return dynamic.first(where: { $0.confidence >= primaryConf })
        }
        return nil
    }

    // MARK: - Offline Video Import Analysis (Auto 640px -> 320px Fallback on Neural Engine)

    func showPitch(_ pitch: MeasuredPitch) {
        liveEstimate = nil
        currentPitch = pitch
        guard let location = importedTimelines[pitch.id] else {
            returnToCamera()
            return
        }
        let token = UUID()
        reviewToken = token
        isReviewingImport = true
        reviewFrame = nil
        liveDots = []
        videoQueue.async { [weak self] in self?.liveSuspended = true }
        temporalQueue.async { [weak self] in
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: location.url))
            generator.appliesPreferredTrackTransform = true
            let tolerance = CMTime(value: 1, timescale: 120)
            generator.requestedTimeToleranceBefore = tolerance
            generator.requestedTimeToleranceAfter = tolerance
            let time = CMTime(seconds: location.timestampMs / 1000, preferredTimescale: 60000)
            let frame = (try? generator.copyCGImage(at: time, actualTime: nil)).map { UIImage(cgImage: $0) }
            DispatchQueue.main.async {
                guard let self, self.reviewToken == token else { return }
                self.reviewFrame = frame
            }
        }
    }

    func returnToCamera() {
        reviewToken = UUID()
        reviewFrame = nil
        isReviewingImport = false
        videoQueue.async { [weak self] in
            self?.resetCaptureWindow()
            self?.liveSuspended = false
        }
    }

    func analyzeImportedVideo(url: URL) {
        let preferred = self.modelMode
        let angle = cameraAngle
        let distance = distanceMeters
        DispatchQueue.main.async {
            self.statusText = "正在用 Apple Neural Engine (\(preferred.label)) 高速掃描影片..."
            self.liveDots = []
        }
        modelLoad.notify(queue: videoQueue) { [weak self] in
            guard let self, let detector = self.detector else { return }
            self.resetCaptureWindow()
            let modesToTry: [DetectorModelMode] = preferred == .highRes640 ? [.highRes640, .fast320] : [.fast320, .highRes640]
            let importGate = PitcherPoseGate()
            let distantGate = PitcherPoseGate()
            var distantReleases: [Double: PoseReleaseEvent] = [:]
            var poseScanned = false
            var temporalTracks: [[BallDetectionSample]] = []
            var exclusions: [Double: TemporalBallTracker.Exclusion] = [:]
            var catcherGloves: [Double: PitcherPoseGate.CatcherGlove] = [:]
            var distantArms: [Double: [TemporalBallTracker.ReleaseArm]] = [:]

            for mode in modesToTry where detector.hasModel(mode) {
                let asset = AVURLAsset(url: url)
                guard let track = asset.tracks(withMediaType: .video).first,
                      let reader = try? AVAssetReader(asset: asset) else {
                    continue
                }
                let orientation = Self.orientation(for: track.preferredTransform)
                let imageContext = orientation == .up ? nil : CIContext(options: [.cacheIntermediates: false])
                var orientedBuffer: CVPixelBuffer?
                func upright(_ raw: CVPixelBuffer) -> CVPixelBuffer? {
                    guard let imageContext else { return raw }
                    let image = CIImage(cvPixelBuffer: raw).oriented(orientation)
                    let extent = image.extent.integral
                    let width = Int(extent.width)
                    let height = Int(extent.height)
                    if orientedBuffer == nil {
                        let attributes: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [:]]
                        let status = CVPixelBufferCreate(
                            kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
                            attributes as CFDictionary, &orientedBuffer
                        )
                        guard status == kCVReturnSuccess else { return nil }
                    }
                    guard let orientedBuffer else { return nil }
                    let transform = CGAffineTransform(translationX: -extent.minX, y: -extent.minY)
                    imageContext.render(image.transformed(by: transform), to: orientedBuffer)
                    return orientedBuffer
                }
                let output = AVAssetReaderTrackOutput(
                    track: track,
                    outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
                )
                guard reader.canAdd(output) else { continue }
                reader.add(output)
                guard reader.startReading() else { continue }

                var perFrame: [[BallDetectionSample]] = []
                var frameTs: [Double] = []
                var temporalFrames: [TemporalBallTracker.Frame] = []
                var w: CGFloat = 720
                var h: CGFloat = 1280
                func hasDistantRelease(at timestampMs: Double, point: CGPoint) -> Bool {
                    let nearRelease = distantReleases.values.contains { event in
                        let delta = timestampMs - event.releaseMs
                        guard delta >= -100, delta <= 150, let wrist = event.wrist else { return false }
                        return hypot(point.x - wrist.x, point.y - wrist.y) <= min(w, h) * 0.11
                    }
                    return nearRelease && distantArms.contains { entry in
                        entry.key >= timestampMs - 70 && entry.key <= timestampMs + 35 &&
                            entry.value.contains { $0.containsRelease(point, imageHeight: h) }
                    }
                }
                func scanTemporalWindow() {
                    guard let first = temporalFrames.first, let last = temporalFrames.last else { return }
                    let anchor = angle == .behindPitcher ? importGate.releases.last { release in
                        release.releaseMs >= first.timestampMs && release.releaseMs <= last.timestampMs - 300
                    } : nil
                    let candidates = TemporalBallTracker.tracks(
                        in: temporalFrames, videoSize: CGSize(width: w, height: h), releaseMs: anchor?.releaseMs, cameraAngle: angle)
                    func hasVerifiedEndpoints(_ candidate: [BallDetectionSample]) -> Bool {
                        guard let first = candidate.first, let last = candidate.last else { return false }
                        let point = CGPoint(x: last.x, y: last.y)
                        if angle == .behindCatcher {
                            guard hasDistantRelease(at: first.timestampMs, point: CGPoint(x: first.x, y: first.y))
                            else { return false }
                            return temporalFrames.contains { frame in
                                abs(frame.timestampMs - last.timestampMs) <= 50 &&
                                    catcherGloves[frame.timestampMs]?.contains(point) == true
                            }
                        }
                        let arrivalFrames = temporalFrames.filter { frame in
                            frame.timestampMs >= last.timestampMs - 145 && frame.timestampMs <= last.timestampMs + 30
                        }.prefix(6)
                        return arrivalFrames.contains { frame in
                            guard let foreground = frame.exclusion?.foreground, !foreground.contains(point),
                                  let (image, bounds) = frame.catcherImage(around: angle == .behindCatcher ? nil : point, videoSize: CGSize(width: w, height: h))
                            else { return false }
                            return importGate.catcherGlove(in: image, videoBounds: bounds)?.contains(point) == true
                        }
                    }
                    let best = angle == .behindCatcher ? candidates.first(where: hasVerifiedEndpoints)
                        : candidates.prefix(5).first(where: hasVerifiedEndpoints)
                    if let best {
                        temporalTracks.append(best)
                        if angle == .behindCatcher || self.physics.finalizePitch(
                            detections: best, videoWidth: w, videoHeight: h, cameraAngle: angle,
                            distanceMeters: distance, pitchNumber: self.nextPitchNumber, adjustForSparseDetections: false
                        ) != nil { return }
                    }
                    guard angle == .behindPitcher, let anchor else { return }
                    for left in [0.02, 0.2, 0.38, 0.56, 0.78] {
                        let corridor = left...min(left + 0.22, 0.98)
                        let focused = TemporalBallTracker.tracks(
                            in: temporalFrames, videoSize: CGSize(width: w, height: h), releaseMs: anchor.releaseMs,
                            horizontalBounds: corridor, differenceIntervalMs: 66.7
                        )
                        if let rising = focused.first(where: { track in
                            guard track.count >= 10, let first = track.first, let last = track.last else { return false }
                            let rise = first.y - last.y
                            return rise >= h * 0.09 && abs(last.x - first.x) <= rise * 0.65 &&
                                max(first.width, first.height) >= max(last.width, last.height) * 1.45 &&
                                hasVerifiedEndpoints(track)
                        }) {
                            temporalTracks.append(rising)
                        }
                    }
                }

                while let sb = output.copyNextSampleBuffer() {
                    guard let raw = CMSampleBufferGetImageBuffer(sb), let pb = upright(raw) else { continue }
                    w = CGFloat(CVPixelBufferGetWidth(pb))
                    h = CGFloat(CVPixelBufferGetHeight(pb))
                    let tsMs = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sb)) * 1000.0
                    if !poseScanned {
                        importGate.process(pixelBuffer: pb, timestampMs: tsMs)
                        if angle == .behindPitcher {
                            exclusions[tsMs] = importGate.temporalExclusion(atMs: tsMs)
                        } else {
                            catcherGloves[tsMs] = importGate.catcherGlove(atMs: tsMs, frameHeight: h)
                            distantGate.process(pixelBuffer: pb, timestampMs: tsMs, distantPitcher: true)
                            if let arms = distantGate.temporalExclusion(atMs: tsMs)?.releaseArms, !arms.isEmpty {
                                distantArms[tsMs] = arms
                            }
                            for event in distantGate.releases { distantReleases[event.releaseMs] = event }
                        }
                        if tsMs - (temporalFrames.last?.timestampMs ?? -.infinity) > 0,
                           let frame = TemporalBallTracker.Frame(
                            pixelBuffer: pb, timestampMs: tsMs,
                            exclusion: angle == .behindPitcher
                              ? importGate.temporalExclusion(atMs: tsMs) : distantGate.temporalExclusion(atMs: tsMs)
                           ) {
                            temporalFrames.append(frame)
                            if let first = temporalFrames.first, tsMs - first.timestampMs >= 3200 {
                                scanTemporalWindow()
                                temporalFrames.removeAll { tsMs - $0.timestampMs > 1400 }
                            }
                        }
                    }
                    let cands = detector.detectTopK(pixelBuffer: pb, timestampMs: tsMs, mode: mode)
                    perFrame.append(cands)
                    frameTs.append(tsMs)
                }
                if !poseScanned { scanTemporalWindow() }
                poseScanned = true

                // Observe recurring background before the release gate removes idle frames.
                let staticBins = Self.persistentBackgroundBins(perFrame)
                // 出手閘門：只在投手真正出手後的窗口內接受球點
                let poseSeen = frameTs.contains { importGate.isPoseAvailable(nearMs: $0) }
                if angle == .behindPitcher && poseSeen && !importGate.releases.isEmpty {
                    for i in perFrame.indices where !importGate.isMeasurementAllowed(atMs: frameTs[i]) {
                        perFrame[i] = []
                    }
                }

                var selected: [BallDetectionSample] = []
                for cands in perFrame {
                    if let hit = self.selectBestDynamicCandidate(
                        candidates: cands,
                        staticBins: staticBins,
                        track: selected,
                        frameWidth: w,
                        primaryConf: mode.defaultConfidence
                    ) {
                        selected.append(hit)
                    }
                }

                let start = frameTs.first ?? 0
                let end = frameTs.last ?? start
                var results: [(MeasuredPitch, Double)] = []
                for window in stride(from: start, through: end, by: 1800.0) {
                    let range = window...(window + 3200)
                    let yoloTrack = selected.filter { range.contains($0.timestampMs) }
                    let temporalCandidates = temporalTracks.filter { track in
                        guard let first = track.first, let last = track.last else { return false }
                        return range.contains(first.timestampMs) && range.contains(last.timestampMs)
                    }
                    let trials = [(yoloTrack, true)] + temporalCandidates.map {
                        (PitchPhysicsEngine.applyTemporalHalfFramePadding($0), false)
                    }
                    for (trial, sparse) in trials {
                        guard let pitch = self.physics.finalizePitch(
                                detections: trial, videoWidth: w, videoHeight: h, cameraAngle: angle,
                                distanceMeters: distance, pitchNumber: self.nextPitchNumber,
                                adjustForSparseDetections: sparse
                              ) else { continue }
                        let endpointTime = pitch.catchTimestampMs
                        if results.contains(where: { abs($0.1 - endpointTime) < 1050 }) { continue }
                        let endpoint = CGPoint(x: pitch.ribbon.endX * w, y: pitch.ribbon.endY * h)
                        if angle == .behindPitcher && exclusions[endpointTime]?.body?.contains(endpoint) == true {
                            continue
                        }
                        if angle == .behindCatcher {
                            let reachedGlove = catcherGloves.contains { entry in
                                abs(entry.key - endpointTime) <= 40 && entry.value.contains(endpoint)
                            }
                            let start = CGPoint(x: pitch.ribbon.startX * w, y: pitch.ribbon.startY * h)
                            if !reachedGlove || !hasDistantRelease(at: pitch.releaseTimestampMs, point: start) { continue }
                        }
                        self.nextPitchNumber += 1
                        results.append((pitch, endpointTime))
                        break
                    }
                }

                if !results.isEmpty {
                    let ordered = results.sorted { $0.1 < $1.1 }
                    let pitches = ordered.map { $0.0 }
                    self.liveSuspended = true
                    DispatchQueue.main.async {
                        self.videoSize = CGSize(width: w, height: h)
                        for (pitch, timestamp) in ordered {
                            self.importedTimelines[pitch.id] = (url, timestamp)
                        }
                        if let first = pitches.first { self.showPitch(first) }
                        self.pitchHistory.insert(contentsOf: pitches, at: 0)
                        self.statusText = "完成 (\(mode.label))：\(pitches.count) 球"
                    }
                    return
                }
            }

            DispatchQueue.main.async {
                self.statusText = "影片掃描完成，未偵測到完整出手至接球軌跡"
            }
        }
    }

    // MARK: - Live Pitch Finalization

    private func scanUnmeasuredRelease(at time: Double, size: CGSize) {
        guard pendingLiveRefinements == 0, let oldest = liveMotionFrames.first else { return }
        let previous = max(lastPoseRefinementMs, lastLivePitchReleaseMs + 600)
        let event = liveReleases.first {
            $0.releaseMs > previous && $0.releaseMs >= oldest.timestampMs &&
                time - $0.releaseMs >= 680 && time - $0.releaseMs <= 2300
        }
        let hint = ballReleaseHint.flatMap { pitch -> MeasuredPitch? in
            guard pitch.releaseTimestampMs > previous, pitch.releaseTimestampMs >= oldest.timestampMs,
                  time - pitch.catchTimestampMs >= 200 else { return nil }
            return pitch
        }
        guard let release = event?.releaseMs ?? hint?.releaseTimestampMs else { return }
        let quick = time - release < 1500
        if quick {
            guard release > lastQuickReleaseMs else { return }
            lastQuickReleaseMs = release
        } else {
            lastPoseRefinementMs = release
        }
        pendingLiveRefinements += 1
        let frames = liveMotionFrames.filter { abs($0.timestampMs - release) <= 1500 }
        refineLiveWindow(frames, release: release, measured: event == nil ? hint : nil, angle: cameraAngle,
                         releaseWrist: event?.wrist, quick: quick,
                         distance: distanceMeters, size: size, pitchNumber: nextPitchNumber,
                         saveToPhotos: autoSaveToPhotos)
    }

    private func refineLiveWindow(
        _ frames: [TemporalBallTracker.Frame], release: Double, measured: MeasuredPitch?,
        angle: CameraAngleMode, releaseWrist: CGPoint?, quick: Bool,
        distance: Double, size: CGSize, pitchNumber: Int, saveToPhotos: Bool
    ) {
        let token = calibrationToken
        temporalQueue.async { [weak self] in
            guard let self else { return }
            let pitch = self.findLivePitch(in: frames, near: release, measured: measured, angle: angle,
                                           releaseWrist: releaseWrist, distance: distance, videoSize: size,
                                           pitchNumber: pitchNumber)
            self.videoQueue.async {
                self.pendingLiveRefinements -= 1
                guard self.calibrationToken == token, self.flightCalibration == nil, !self.liveSuspended,
                      self.session.isRunning, self.cameraAngle == angle, self.distanceMeters == distance else { return }
                if quick {
                    if let pitch, pitch.releaseTimestampMs > self.lastLivePitchReleaseMs + 600 {
                        DispatchQueue.main.async {
                            guard !self.isReviewingImport else { return }
                            self.liveEstimate = pitch
                        }
                    }
                    return
                }
                guard var pitch, pitch.releaseTimestampMs > self.lastLivePitchReleaseMs + 600 else {
                    DispatchQueue.main.async { self.liveEstimate = nil }
                    return
                }
                self.lastLivePitchReleaseMs = pitch.releaseTimestampMs
                pitch.pitchNumber = self.nextPitchNumber
                self.nextPitchNumber += 1
                let publishedPitch = pitch
                DispatchQueue.main.async {
                    self.liveEstimate = nil
                    self.pitchHistory.insert(publishedPitch, at: 0)
                    guard !self.isReviewingImport else { return }
                    self.currentPitch = publishedPitch
                    self.statusText = "\(self.activeFps)fps 等待投球"
                }
                self.finishCurrentSegment(saveToPhotos: saveToPhotos, pitchForBurnIn: publishedPitch) { saved in
                    guard saved else { return }
                    DispatchQueue.main.async {
                        if let index = self.pitchHistory.firstIndex(where: { $0.id == publishedPitch.id }) {
                            self.pitchHistory[index].savedToPhotos = true
                        }
                        if self.currentPitch?.id == publishedPitch.id {
                            self.currentPitch?.savedToPhotos = true
                        }
                    }
                }
            }
        }
    }

    private func findLivePitch(
        in frames: [TemporalBallTracker.Frame], near release: Double, measured: MeasuredPitch?,
        angle: CameraAngleMode, releaseWrist: CGPoint?, distance: Double, videoSize: CGSize, pitchNumber: Int
    ) -> MeasuredPitch? {
        guard let first = frames.first, let last = frames.last, first.timestampMs <= release else { return nil }
        let videoWidth = videoSize.width
        let videoHeight = videoSize.height
        let candidates = TemporalBallTracker.tracks(
            in: frames, videoSize: videoSize, releaseMs: release, cameraAngle: angle)
        let maxEndpointDistance = min(videoWidth, videoHeight) * 0.08
        let catcherPose = PitcherPoseGate()
        let frameTimesMs = frames.map { $0.timestampMs }
        var checkedArrivals = 0
        for track in candidates {
            guard let first = track.first, let end = track.last,
                  abs(first.timestampMs - release) <= 150, track.count >= 6,
                  last.timestampMs - end.timestampMs >= 200 else { continue }
            if let measured {
                guard abs(end.timestampMs - measured.catchTimestampMs) <= 150,
                      hypot(first.x - measured.ribbon.startX * videoWidth,
                            first.y - measured.ribbon.startY * videoHeight) <= maxEndpointDistance,
                      hypot(end.x - measured.ribbon.endX * videoWidth,
                            end.y - measured.ribbon.endY * videoHeight) <= maxEndpointDistance,
                      track.count >= measured.detectionCount else { continue }
            }
            if angle == .behindPitcher,
               let arrivalFrame = frames.first(where: { $0.timestampMs == end.timestampMs }),
               let foreground = arrivalFrame.exclusion?.foreground,
               foreground.contains(CGPoint(x: end.x, y: end.y)) {
                continue
            }
            let releasePoint = CGPoint(x: first.x, y: first.y)
            let arms = frames.filter {
                $0.timestampMs >= first.timestampMs - (angle == .behindCatcher ? 70 : 45) &&
                    $0.timestampMs <= first.timestampMs + (angle == .behindCatcher ? 35 : 15)
            }.flatMap { $0.exclusion?.releaseArms ?? [] }
            if angle == .behindCatcher {
                guard let releaseWrist,
                      first.timestampMs >= release - 100,
                      hypot(first.x - releaseWrist.x, first.y - releaseWrist.y) <= min(videoWidth, videoHeight) * 0.11
                else { continue }
            }
            if !arms.isEmpty &&
                !arms.contains(where: { $0.containsRelease(releasePoint, imageHeight: videoHeight) }) {
                continue
            }
            guard checkedArrivals < 5 else { break }
            checkedArrivals += 1
            let arrival = CGPoint(x: end.x, y: end.y)
            let arrivalFrames = frames.filter {
                $0.timestampMs >= end.timestampMs - 145 && $0.timestampMs <= end.timestampMs + 30
            }.sorted {
                abs($0.timestampMs - (end.timestampMs - 35)) < abs($1.timestampMs - (end.timestampMs - 35))
            }.prefix(6)
            for frame in arrivalFrames {
                if angle == .behindPitcher && frame.exclusion?.foreground?.contains(arrival) == true { continue }
                guard let (image, bounds) = frame.catcherImage(around: angle == .behindCatcher ? nil : arrival, videoSize: videoSize),
                      let glove = catcherPose.catcherGlove(in: image, videoBounds: bounds),
                      glove.contains(arrival) else { continue }
                let contact = TemporalBallTracker.bracketGloveContact(in: track, catchMs: end.timestampMs, glove: glove) ??
                    TemporalBallTracker.clipAtGloveEntry(in: track, catchMs: end.timestampMs,
                                                        frameTimesMs: frameTimesMs, glove: glove)
                let padded = PitchPhysicsEngine.applyTemporalHalfFramePadding(contact ?? track)
                guard let refined = self.physics.finalizePitch(
                    detections: padded, videoWidth: videoWidth, videoHeight: videoHeight, cameraAngle: angle,
                    distanceMeters: distance, pitchNumber: pitchNumber, adjustForSparseDetections: false),
                    refined.detectionCount >= (contact == nil ? (measured?.detectionCount ?? 6) : 6) else { continue }
                return refined
            }
            // 無捕手 / 遠距投球網安全放行：若畫面中找不到捕手手套，仍放行通過物理走廊檢驗的投手正後方球路
            if angle == .behindPitcher {
                let paddedFallback = PitchPhysicsEngine.applyTemporalHalfFramePadding(track)
                if let refined = self.physics.finalizePitch(
                    detections: paddedFallback, videoWidth: videoWidth, videoHeight: videoHeight, cameraAngle: angle,
                    distanceMeters: distance, pitchNumber: pitchNumber, adjustForSparseDetections: false),
                   refined.detectionCount >= (measured?.detectionCount ?? 6) {
                    return refined
                }
            }
        }
        return nil
    }

    // A sparse CoreML track only schedules verification. The camera PTS clock
    // also drives the missing-ball interval, even when inference runs slowly.
    private func flushInactiveTrack(at time: Double, size: CGSize) {
        guard let last = activeTrack.last, time - last.timestampMs >= 200 else { return }
        let track = activeTrack
        activeTrack.removeAll()
        DispatchQueue.main.async { self.liveDots = [] }
        guard cameraAngle == .behindPitcher, track.count >= 4,
              let hint = physics.finalizePitch(
                detections: track, videoWidth: size.width, videoHeight: size.height,
                cameraAngle: cameraAngle, distanceMeters: distanceMeters, pitchNumber: nextPitchNumber
              ), hint.releaseTimestampMs > lastLivePitchReleaseMs + 600 else { return }
        ballReleaseHint = hint
    }

}

extension CameraManager: AVCaptureVideoDataOutputSampleBufferDelegate {
    func captureOutput(
        _ output: AVCaptureOutput,
        didOutput sampleBuffer: CMSampleBuffer,
        from connection: AVCaptureConnection
    ) {
        guard !liveSuspended, let pb = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let w = CVPixelBufferGetWidth(pb)
        let h = CVPixelBufferGetHeight(pb)
        let pts = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        let tsMs = CMTimeGetSeconds(pts) * 1000.0
        let previewSize = CGSize(width: w, height: h)
        if lastPreviewSize != previewSize {
            lastPreviewSize = previewSize
            DispatchQueue.main.async { self.videoSize = previewSize }
        }

        guard tsMs.isFinite else { return }
        let angle = cameraAngle
        if livePoseAngle != angle || liveDistance != distanceMeters {
            livePoseAngle = angle
            liveDistance = distanceMeters
            resetCaptureWindow()
        }
        if let last = liveMotionFrames.last, tsMs < last.timestampMs || tsMs - last.timestampMs > 500 {
            resetCaptureWindow()
        }
        appendToWriter(sampleBuffer, width: w, height: h)
        // 由真實 CMSampleBuffer PTS 滑動視窗計算實測 FPS（低光降頻或熱節流皆如實反映並維持追蹤）
        recentFramePtsMs.append(tsMs)
        if recentFramePtsMs.count > 30 {
            recentFramePtsMs.removeFirst(recentFramePtsMs.count - 30)
        }
        var currentMeasuredFps = Double(preferredFps)
        if recentFramePtsMs.count >= 11 {
            var dts: [Double] = []
            for idx in 1..<recentFramePtsMs.count {
                let dt = recentFramePtsMs[idx] - recentFramePtsMs[idx - 1]
                if dt >= 1.0 && dt <= 500.0 { dts.append(dt) }
            }
            if dts.count >= 10 {
                dts.sort()
                let medianDt = dts[dts.count / 2]
                currentMeasuredFps = min(240.0, max(1.0, 1000.0 / medianDt))
                if tsMs - lastTelemetryUpdateMs >= 400.0 {
                    lastTelemetryUpdateMs = tsMs
                    let target = preferredFps
                    let telemetry = FpsTelemetry(
                        targetFps: target,
                        measuredFps: (currentMeasuredFps * 10).rounded() / 10,
                        isBelowTarget: currentMeasuredFps > 0 && currentMeasuredFps < Double(target) * 0.85
                    )
                    let roundedFps = max(1, Int(currentMeasuredFps.rounded()))
                    DispatchQueue.main.async {
                        self.fpsTelemetry = telemetry
                        self.activeFps = roundedFps
                    }
                }
            }
        }
        // 移除 27ms 降採樣截斷，保留原生 60fps；若高於 75fps (如 120fps) 採 ~75Hz 寫入並嚴格限制 <=180 幀防 OOM
        let minStepMs = currentMeasuredFps > 75.0 ? 13.0 : 0.0
        if tsMs - (liveMotionFrames.last?.timestampMs ?? -.infinity) >= minStepMs,
           let frame = TemporalBallTracker.Frame(pixelBuffer: pb, timestampMs: tsMs, exclusion: nil) {
            if let last = liveMotionFrames.last, last.width != frame.width || last.height != frame.height {
                resetCaptureWindow()
            }
            liveMotionFrames.append(frame)
            liveMotionFrames.removeAll { tsMs - $0.timestampMs > 3000 }
            if liveMotionFrames.count > 180 {
                liveMotionFrames.removeFirst(liveMotionFrames.count - 180)
            }
            if let calibration = flightCalibration {
                scanCalibratedFlight(calibration, at: tsMs, size: previewSize)
            } else {
                flushInactiveTrack(at: tsMs, size: previewSize)
                scanUnmeasuredRelease(at: tsMs, size: previewSize)
            }
        }

        // Keep only one camera pixel buffer in inference. A slow prediction must
        // not block recording or remove intermediate frames from the motion ring.
        guard !inferencePending, flightCalibration?.angle != .behindCatcher else { return }
        inferencePending = true
        let token = calibrationToken
        let gate = poseGate
        let model = flightCalibration == nil && angle == .behindPitcher ? detector : nil
        let mode = modelMode
        let track = activeTrack
        let bins = staticBallBins
        inferenceQueue.async {
            gate.process(pixelBuffer: pb, timestampMs: tsMs, distantPitcher: angle == .behindCatcher)
            let exclusion = gate.temporalExclusion(atMs: tsMs)
            let releases = gate.releases
            let candidates = model?.detectTopK(pixelBuffer: pb, timestampMs: tsMs, mode: mode) ?? []
            let ball = model.flatMap { model in
                self.liveCandidate(in: pb, timestampMs: tsMs, candidates: candidates,
                                   gate: gate, model: model, mode: mode, track: track, bins: bins)
            }
            self.videoQueue.async {
                self.inferencePending = false
                guard self.calibrationToken == token, !self.liveSuspended, self.session.isRunning else { return }
                self.liveReleases = releases
                for index in self.liveMotionFrames.indices.reversed() {
                    let delta = self.liveMotionFrames[index].timestampMs - tsMs
                    if delta < -17 { break }
                    if delta <= 45 {
                        self.liveMotionFrames[index].exclusion = exclusion
                    }
                }
                if model != nil { self.updateLiveStaticBins(candidates: candidates) }
                if let ball, self.modelMode == mode {
                    self.appendLiveBall(ball, size: previewSize)
                }
            }
        }
    }

    private func liveCandidate(
        in buffer: CVPixelBuffer, timestampMs: Double, candidates: [BallDetectionSample],
        gate: PitcherPoseGate, model: CoreMLBallDetector, mode: DetectorModelMode,
        track: [BallDetectionSample], bins: Set<Int>
    ) -> BallDetectionSample? {
        let width = CGFloat(CVPixelBufferGetWidth(buffer))
        var selected = selectBestDynamicCandidate(
            candidates: candidates, staticBins: bins, track: track,
            frameWidth: width, primaryConf: mode.defaultConfidence
        )
        if selected == nil, track.count >= 2 {
            let p1 = track[track.count - 2]
            let p2 = track[track.count - 1]
            let gap = timestampMs - p2.timestampMs
            if gap > 0 && gap <= PitchPhysicsEngine.maxSampleGapMs {
                let ratio = CGFloat(gap / max(1, p2.timestampMs - p1.timestampMs))
                selected = model.detectInROI(
                    pixelBuffer: buffer, timestampMs: timestampMs, mode: mode,
                    predX: p2.x + (p2.x - p1.x) * ratio,
                    predY: p2.y + (p2.y - p1.y) * ratio,
                    radius: max(50, width * 0.14)
                )
            }
        }
        guard let ball = selected, !bins.contains(Self.binKey(x: ball.x, y: ball.y)) else { return nil }
        if gate.isInsidePitcherPants(x: ball.x, y: ball.y, atMs: timestampMs,
                                    boxSize: max(ball.width, ball.height), trackCount: track.count) { return nil }
        if track.count < 2 && gate.isBallStillInHand(x: ball.x, y: ball.y, atMs: timestampMs) { return nil }
        return ball
    }

    private func appendLiveBall(_ ball: BallDetectionSample, size: CGSize) {
        if let previous = activeTrack.last {
            let gap = ball.timestampMs - previous.timestampMs
            if gap <= 0 || gap > PitchPhysicsEngine.maxSampleGapMs || ball.timestampMs - activeTrack[0].timestampMs > 1600 {
                activeTrack.removeAll()
            }
        }
        activeTrack.append(ball)
        let dots = activeTrack.map { CGPoint(x: $0.x / size.width, y: $0.y / size.height) }
        DispatchQueue.main.async { self.liveDots = dots }
    }
}
