import AVFoundation
import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct CameraPreviewView: UIViewRepresentable {
    let session: AVCaptureSession

    final class PreviewUIView: UIView {
        override class var layerClass: AnyClass { AVCaptureVideoPreviewLayer.self }
        var previewLayer: AVCaptureVideoPreviewLayer { layer as! AVCaptureVideoPreviewLayer }
    }

    func makeUIView(context: Context) -> PreviewUIView {
        let view = PreviewUIView()
        view.previewLayer.session = session
        view.previewLayer.videoGravity = .resizeAspectFill
        return view
    }

    func updateUIView(_ uiView: PreviewUIView, context: Context) {
        if let connection = uiView.previewLayer.connection, connection.isVideoOrientationSupported {
            connection.videoOrientation = .portrait
        }
    }
}

struct TaperedRibbonOverlay: View {
    let pitch: MeasuredPitch

    var body: some View {
        Canvas { context, size in
            let p0 = CGPoint(x: pitch.ribbon.startX * size.width, y: pitch.ribbon.startY * size.height)
            let p1 = CGPoint(x: pitch.ribbon.ctrlX * size.width, y: pitch.ribbon.ctrlY * size.height)
            let p2 = CGPoint(x: pitch.ribbon.endX * size.width, y: pitch.ribbon.endY * size.height)
            let behindPitcher = pitch.cameraAngle == .behindPitcher
            let startR: CGFloat = behindPitcher ? 18 : 4
            let endR: CGFloat = behindPitcher ? 4 : 18

            let steps = 32
            var pts: [CGPoint] = []
            var radii: [CGFloat] = []
            for i in 0...steps {
                let t = CGFloat(i) / CGFloat(steps)
                let inv = 1 - t
                let x = inv * inv * p0.x + 2 * inv * t * p1.x + t * t * p2.x
                let y = inv * inv * p0.y + 2 * inv * t * p1.y + t * t * p2.y
                pts.append(CGPoint(x: x, y: y))
                radii.append(startR + (endR - startR) * t)
            }

            func ribbonPath(mul: CGFloat) -> Path {
                var left: [CGPoint] = []
                var right: [CGPoint] = []
                for idx in 0..<pts.count {
                    let prev = pts[max(0, idx - 1)]
                    let next = pts[min(pts.count - 1, idx + 1)]
                    let tx = next.x - prev.x
                    let ty = next.y - prev.y
                    let len = max(0.001, hypot(tx, ty))
                    let nx = -ty / len
                    let ny = tx / len
                    let r = radii[idx] * mul
                    left.append(CGPoint(x: pts[idx].x + nx * r, y: pts[idx].y + ny * r))
                    right.append(CGPoint(x: pts[idx].x - nx * r, y: pts[idx].y - ny * r))
                }
                var path = Path()
                guard let first = left.first else { return path }
                path.move(to: first)
                for p in left.dropFirst() { path.addLine(to: p) }
                for p in right.reversed() { path.addLine(to: p) }
                path.closeSubpath()
                return path
            }

            context.fill(ribbonPath(mul: 1.7), with: .color(pitch.accentColor.opacity(0.28)))
            context.fill(ribbonPath(mul: 1.0), with: .color(pitch.accentColor.opacity(0.88)))
            context.fill(ribbonPath(mul: 0.35), with: .color(Color.white.opacity(0.55)))

            if let tip = pts.last {
                let r = (radii.last ?? 5) * 1.15
                let rect = CGRect(x: tip.x - r, y: tip.y - r, width: r * 2, height: r * 2)
                context.fill(Path(ellipseIn: rect), with: .color(.white))
            }
        }
        .allowsHitTesting(false)
    }
}

struct ContentView: View {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var camera = CameraManager()
    @State private var showHistory = false
    @State private var selectedVideoItem: PhotosPickerItem?
    @State private var calibrating = false
    @State private var calibrationPoints: [CGPoint] = []
    @State private var calibrationDistance = ""

    private var measuredDistance: Double? {
        let value = Double(calibrationDistance.replacingOccurrences(of: ",", with: "."))
        return value.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
    }

    private func calibrationOverlay(in viewport: CGSize) -> some View {
        let width = max(1, camera.videoSize.width), height = max(1, camera.videoSize.height)
        let scale = max(viewport.width / width, viewport.height / height)
        let fitted = CGSize(width: width * scale, height: height * scale)
        let inset = CGPoint(x: (viewport.width - fitted.width) / 2, y: (viewport.height - fitted.height) / 2)
        return ZStack {
            Color.clear.contentShape(Rectangle()).gesture(SpatialTapGesture().onEnded { tap in
                guard calibrating, calibrationPoints.count < 2, fitted.width > 0, fitted.height > 0 else { return }
                let point = CGPoint(x: (tap.location.x - inset.x) / fitted.width, y: (tap.location.y - inset.y) / fitted.height)
                guard point.x >= 0, point.x <= 1, point.y >= 0, point.y <= 1 else { return }
                if let first = calibrationPoints.first, hypot(first.x - point.x, first.y - point.y) < 0.08 { return }
                calibrationPoints.append(point)
            })
            ForEach(Array(calibrationPoints.enumerated()), id: \.offset) { _, point in
                Image(systemName: "plus.circle.fill").foregroundStyle(.yellow)
                    .position(x: inset.x + fitted.width * point.x, y: inset.y + fitted.height * point.y)
                    .allowsHitTesting(false)
            }
        }
    }

    var body: some View {
        ZStack {
            if camera.isReviewingImport {
                Color.black.ignoresSafeArea()
                if let frame = camera.reviewFrame, let pitch = camera.currentPitch {
                    ZStack {
                        Image(uiImage: frame).resizable()
                        TaperedRibbonOverlay(pitch: pitch)
                    }
                    .aspectRatio(frame.size.width / max(1, frame.size.height), contentMode: .fit)
                    .ignoresSafeArea()
                }
            } else {
                CameraPreviewView(session: camera.session).ignoresSafeArea()
                if calibrating || calibrationPoints.count == 2 {
                    GeometryReader { geometry in
                        calibrationOverlay(in: geometry.size)
                    }
                    .ignoresSafeArea()
                    .allowsHitTesting(calibrating)
                }
            }

            if !camera.isReviewingImport && !calibrating && calibrationPoints.isEmpty {
                // Match the preview layer's centered resizeAspectFill crop.
                GeometryReader { geo in
                    let source = camera.videoSize
                    let scale = max(geo.size.width / max(1, source.width), geo.size.height / max(1, source.height))
                    let rendered = CGSize(width: source.width * scale, height: source.height * scale)
                    ZStack(alignment: .topLeading) {
                        ForEach(Array(camera.liveDots.enumerated()), id: \.offset) { _, pt in
                            Circle()
                                .fill(Color.red)
                                .frame(width: 10, height: 10)
                                .shadow(color: .red, radius: 4)
                                .position(x: pt.x * rendered.width, y: pt.y * rendered.height)
                        }
                        if let pitch = camera.liveEstimate ?? camera.currentPitch {
                            TaperedRibbonOverlay(pitch: pitch)
                        }
                    }
                    .frame(width: rendered.width, height: rendered.height)
                    .position(x: geo.size.width / 2, y: geo.size.height / 2)
                }
                .ignoresSafeArea()
                .allowsHitTesting(false)
            }

            // HUD Overlay
            VStack(spacing: 10) {
                topBar
                if !camera.isReviewingImport {
                    if calibrating {
                        VStack(spacing: 6) {
                            Text(calibrationPoints.isEmpty ? "點選出手位置" : calibrationPoints.count == 1 ? "點選球通過本壘或球網的位置" : "輸入兩點間的實測飛行距離")
                            TextField("實測飛行距離（公尺）", text: $calibrationDistance)
                                .keyboardType(.decimalPad)
                                .textFieldStyle(.roundedBorder)
                            HStack {
                                Button("開始測速") {
                                    guard calibrationPoints.count == 2, let distance = measuredDistance else { return }
                                    camera.setFlightCalibration(FlightCalibration(
                                        release: calibrationPoints[0], arrival: calibrationPoints[1],
                                        distance: distance, angle: camera.cameraAngle))
                                    calibrating = false
                                }
                                .disabled(calibrationPoints.count != 2 || measuredDistance == nil)
                                Button("取消") {
                                    calibrating = false
                                    calibrationPoints.removeAll()
                                }
                            }
                            .buttonStyle(.bordered)
                        }
                        .padding(10)
                        .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                    } else {
                        Button(calibrationPoints.count == 2 ? "回到自動測速" : "校準測速") {
                            if calibrationPoints.count == 2 {
                                calibrationPoints.removeAll()
                                camera.setFlightCalibration(nil)
                            } else {
                                calibrating = true
                            }
                        }
                        .buttonStyle(.bordered)
                    }
                }
                if camera.isReviewingImport {
                    Button("返回即時相機") {
                        camera.currentPitch = nil
                        camera.returnToCamera()
                    }
                    .buttonStyle(.borderedProminent)
                }
                Spacer()
                if let estimate = camera.liveEstimate, !camera.isReviewingImport, !calibrating, calibrationPoints.isEmpty {
                    VStack(spacing: 4) {
                        Text(String(format: "%.1f km/h", estimate.speedKmh))
                            .font(.system(size: 38, weight: .heavy, design: .rounded))
                        Text(String(format: "即時估算 · 飛行 %.1f ms · 精算中", estimate.flightTimeMs))
                            .font(.caption.weight(.semibold))
                    }
                    .foregroundColor(.white)
                    .padding(14)
                    .background(Color.black.opacity(0.76), in: RoundedRectangle(cornerRadius: 18))
                } else if let pitch = camera.currentPitch, camera.isReviewingImport || (!calibrating && calibrationPoints.isEmpty) {
                    statsCard(pitch)
                } else {
                    Text(camera.statusText)
                        .font(.subheadline.weight(.semibold))
                        .padding(.horizontal, 14)
                        .padding(.vertical, 8)
                        .background(.ultraThinMaterial, in: Capsule())
                        .padding(.bottom, 24)
                }
            }
            .padding(.horizontal, 14)
        }
        .onAppear { camera.start() }
        .onDisappear { camera.stop() }
        .onChange(of: scenePhase) { phase in
            if phase == .active { camera.start() }
            if phase == .background { camera.stop() }
        }
        .sheet(isPresented: $showHistory) {
            historySheet
        }
        .onChange(of: selectedVideoItem) { newItem in
            guard let newItem else { return }
            Task {
                if let movie = try? await newItem.loadTransferable(type: VideoTransferable.self) {
                    camera.analyzeImportedVideo(url: movie.url)
                }
            }
        }
    }

    private var fpsBadgeText: String {
        let telemetry = camera.fpsTelemetry
        return telemetry.isBelowTarget
            ? "實測 \(Int(telemetry.measuredFps.rounded()))fps"
            : "\(camera.activeFps)fps"
    }

    private var fpsBadgeColor: Color {
        if camera.fpsTelemetry.isBelowTarget { return .yellow }
        return camera.activeFps >= 120 ? .orange : .white
    }

    private var topBar: some View {
        HStack(spacing: 6) {
            Button {
                camera.toggleModelMode()
            } label: {
                Label(camera.modelMode.label, systemImage: "cpu.fill")
                    .font(.caption.weight(.bold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.66), in: Capsule())
                    .foregroundColor(camera.modelMode == .highRes640 ? .yellow : .green)
            }

            Button {
                camera.cameraAngle = camera.cameraAngle == .behindPitcher ? .behindCatcher : .behindPitcher
                if calibrating || !calibrationPoints.isEmpty {
                    calibrating = false
                    calibrationPoints.removeAll()
                    camera.setFlightCalibration(nil)
                }
            } label: {
                Text(camera.cameraAngle.label)
                    .font(.caption.weight(.semibold))
                    .padding(.horizontal, 9)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.62), in: Capsule())
            }

            Menu {
                Button("少棒 · 14.0 m") { camera.distanceMeters = 14.0 }
                Button("青少棒 · 16.5 m") { camera.distanceMeters = 16.5 }
                Button("成棒 · 18.44 m") { camera.distanceMeters = 18.44 }
            } label: {
                Text(String(format: "%gm", camera.distanceMeters))
                    .font(.caption.weight(.bold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.62), in: Capsule())
                    .foregroundColor(.cyan)
            }

            Button {
                camera.toggleHighSpeedFps()
            } label: {
                Text(fpsBadgeText)
                    .font(.caption2.weight(.bold))
                    .padding(.horizontal, 7)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.62), in: Capsule())
                    .foregroundColor(fpsBadgeColor)
            }

            Spacer()

            Button {
                camera.autoSaveToPhotos.toggle()
            } label: {
                Image(systemName: camera.autoSaveToPhotos ? "record.circle.fill" : "record.circle")
                    .foregroundColor(camera.autoSaveToPhotos ? .red : .gray)
                    .padding(8)
                    .background(Color.black.opacity(0.62), in: Circle())
            }

            PhotosPicker(selection: $selectedVideoItem, matching: .videos) {
                Image(systemName: "photo.on.rectangle")
                    .foregroundColor(.white)
                    .padding(8)
                    .background(Color.black.opacity(0.62), in: Circle())
            }

            Button {
                showHistory = true
            } label: {
                Text("\(camera.pitchHistory.count) 球")
                    .font(.caption.weight(.bold))
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(Color.black.opacity(0.62), in: Capsule())
            }
        }
        .foregroundColor(.white)
        .padding(.top, 8)
    }

    private func statsCard(_ p: MeasuredPitch) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(String(format: "%.1f", p.speedKmh))
                    .font(.system(size: 38, weight: .heavy, design: .rounded))
                    .foregroundColor(.white)
                Text("km/h")
                    .font(.subheadline.weight(.bold))
                    .foregroundColor(.gray)
                Spacer()
                HStack(spacing: 6) {
                    Circle().fill(p.accentColor).frame(width: 8, height: 8)
                    Text(p.pitchType)
                        .font(.subheadline.weight(.bold))
                        .foregroundColor(.white)
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 6)
                .background(p.accentColor.opacity(0.22), in: Capsule())
                .overlay(Capsule().stroke(p.accentColor, lineWidth: 1))
            }

            Divider().background(Color.white.opacity(0.2))

            LazyVGrid(columns: Array(repeating: GridItem(.flexible()), count: 4), spacing: 10) {
                metricCell("進壘速度", String(format: "%.1f", p.plateSpeedKmh))
                metricCell("垂直變化", String(format: "%+.1f cm", p.verticalBreakCm))
                metricCell("水平變化", String(format: "%+.1f cm", p.horizontalBreakCm))
                metricCell("總轉速", p.totalSpinRpm.map { "\($0)" } ?? "未測得")
                metricCell("有效轉速", p.activeSpinRpm.map { "\($0)" } ?? "未測得")
                metricCell("旋轉效率", p.efficiencyPct.map { "\($0)%" } ?? "未測得")
                metricCell("旋轉方向", p.spinDirection ?? "未測得")
                metricCell("陀螺角度", p.gyroDegree.map { "\($0)°" } ?? "未測得")
            }

            HStack {
                Text(String(format: "飛行 %.1f ms · %d 幀", p.flightTimeMs, p.detectionCount))
                    .font(.caption2)
                    .foregroundColor(.gray)
                Spacer()
                if p.savedToPhotos {
                    Label("已自動存進相簿", systemImage: "checkmark.circle.fill")
                        .font(.caption2.weight(.semibold))
                        .foregroundColor(.green)
                }
            }
        }
        .padding(14)
        .background(Color(red: 0.05, green: 0.07, blue: 0.11).opacity(0.84), in: RoundedRectangle(cornerRadius: 18))
        .overlay(
            RoundedRectangle(cornerRadius: 18)
                .stroke(Color.white.opacity(0.18), lineWidth: 1)
        )
        .padding(.bottom, 12)
    }

    private func metricCell(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title).font(.caption2).foregroundColor(.gray)
            Text(value).font(.subheadline.weight(.bold)).foregroundColor(.white)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var historySheet: some View {
        NavigationStack {
            List(camera.pitchHistory) { pitch in
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("#\(pitch.pitchNumber) · \(pitch.pitchType)")
                            .font(.headline)
                        Text(String(format: "VB %+.1f / HB %+.1f cm", pitch.verticalBreakCm, pitch.horizontalBreakCm) + (pitch.totalSpinRpm.map { " · \($0) rpm" } ?? ""))
                            .font(.caption)
                            .foregroundColor(.secondary)
                    }
                    Spacer()
                    Text(String(format: "%.1f km/h", pitch.speedKmh))
                        .font(.title3.weight(.heavy))
                        .foregroundColor(pitch.accentColor)
                }
                .contentShape(Rectangle())
                .onTapGesture {
                    camera.showPitch(pitch)
                    showHistory = false
                }
                .accessibilityAddTraits(.isButton)
            }
            .navigationTitle("本次投球紀錄")
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Button("完成") { showHistory = false }
                }
            }
        }
    }
}

struct VideoTransferable: Transferable {
    let url: URL
    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let dst = FileManager.default.temporaryDirectory.appendingPathComponent("import_\(UUID().uuidString).mov")
            try FileManager.default.copyItem(at: received.file, to: dst)
            return Self(url: dst)
        }
    }
}
