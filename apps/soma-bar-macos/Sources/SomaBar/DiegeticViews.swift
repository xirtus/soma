import SwiftUI

public enum OrbPowerMode: Equatable, Sendable {
    case live
    case warm
    case offline
}

/// Translucent dark smoked-crystal Spine sphere encircled by tilted luminous
/// cyan (`#38bdf8`) and brushed copper-amber (`#f59e0b`) glass orbital rings,
/// with soft floor reflection glow. Pure vector / SwiftUI `Canvas`.
public struct SpineOrbView: View {
    public var mode: OrbPowerMode

    public init(mode: OrbPowerMode) {
        self.mode = mode
    }

    public var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30.0, paused: mode == .offline)) { timeline in
            let t = mode == .offline ? 0.0 : timeline.date.timeIntervalSinceReferenceDate
            Canvas { ctx, size in
                drawOrb(ctx: &ctx, size: size, time: t)
            }
        }
        .accessibilityLabel("Soma Spine Orb")
    }

    private func drawOrb(ctx: inout GraphicsContext, size: CGSize, time: TimeInterval) {
        let w = size.width
        let h = size.height
        let baseScale = min(w / 140.0, h / 110.0)

        let energy: Double
        let breath: Double
        let floatOffset: CGFloat
        let ringSpeed: Double

        switch mode {
        case .live:
            energy = 1.0
            breath = 0.90 + 0.10 * sin(time * 2.1)
            floatOffset = CGFloat(sin(time * 1.45) * 2.0) * baseScale
            ringSpeed = 0.52
        case .warm:
            energy = 0.72
            breath = 0.80 + 0.20 * sin(time * 1.1)
            floatOffset = CGFloat(sin(time * 0.85) * 1.2) * baseScale
            ringSpeed = 0.24
        case .offline:
            energy = 0.30
            breath = 0.85
            floatOffset = 0
            ringSpeed = 0.0
        }

        let center = CGPoint(x: w * 0.5, y: h * 0.45 + floatOffset)
        let sphereRadius = 31.0 * baseScale
        let rx = 50.5 * baseScale
        let ry = 17.5 * baseScale
        let tiltDeg = 29.0

        // 1. Soft floor reflection glow beneath the orb
        let floorCenter = CGPoint(x: w * 0.5, y: h * 0.88)
        let floorRx = 52.0 * baseScale
        let floorRy = 10.0 * baseScale
        ctx.drawLayer { layer in
            layer.translateBy(x: floorCenter.x, y: floorCenter.y)
            layer.scaleBy(x: 1.0, y: floorRy / floorRx)
            let rect = CGRect(x: -floorRx, y: -floorRx, width: floorRx * 2, height: floorRx * 2)
            layer.fill(
                Path(ellipseIn: rect),
                with: .radialGradient(
                    Gradient(colors: [
                        SomaPalette.cyan.opacity(0.24 * energy * breath),
                        SomaPalette.amber.opacity(0.10 * energy * breath),
                        Color.clear
                    ]),
                    center: .zero,
                    startRadius: 2,
                    endRadius: floorRx
                )
            )
        }

        // 2. Broad soft behind-orb aura
        let auraRadius = sphereRadius * 2.05
        ctx.fill(
            Path(ellipseIn: CGRect(x: center.x - auraRadius, y: center.y - auraRadius, width: auraRadius * 2, height: auraRadius * 2)),
            with: .radialGradient(
                Gradient(colors: [
                    SomaPalette.cyan.opacity(0.17 * energy * breath),
                    SomaPalette.amber.opacity(0.08 * energy * breath),
                    Color.clear
                ]),
                center: center,
                startRadius: sphereRadius * 0.35,
                endRadius: auraRadius
            )
        )

        // 3. Back halves of both tilted orbital glass rings
        drawGlassRingHalf(
            ctx: &ctx,
            center: center,
            rx: rx,
            ry: ry,
            angleDeg: tiltDeg,
            isFront: false,
            palette: .amber,
            energy: energy * breath,
            scale: baseScale,
            cometPhase: nil
        )
        drawGlassRingHalf(
            ctx: &ctx,
            center: center,
            rx: rx,
            ry: ry,
            angleDeg: -tiltDeg,
            isFront: false,
            palette: .cyan,
            energy: energy * breath,
            scale: baseScale,
            cometPhase: nil
        )

        // 4. Translucent dark smoked-crystal central sphere
        let sphereRect = CGRect(
            x: center.x - sphereRadius,
            y: center.y - sphereRadius,
            width: sphereRadius * 2,
            height: sphereRadius * 2
        )
        let spherePath = Path(ellipseIn: sphereRect)

        // Core smoked-glass fill
        ctx.fill(
            spherePath,
            with: .radialGradient(
                Gradient(stops: [
                    .init(color: Color(red: 56 / 255, green: 78 / 255, blue: 102 / 255, opacity: 0.90), location: 0.0),
                    .init(color: Color(red: 16 / 255, green: 26 / 255, blue: 38 / 255, opacity: 0.88), location: 0.48),
                    .init(color: Color(red: 7 / 255, green: 12 / 255, blue: 20 / 255, opacity: 0.94), location: 0.86),
                    .init(color: Color(red: 24 / 255, green: 40 / 255, blue: 56 / 255, opacity: 0.86), location: 1.0)
                ]),
                center: CGPoint(x: center.x - sphereRadius * 0.28, y: center.y - sphereRadius * 0.34),
                startRadius: 2,
                endRadius: sphereRadius * 1.18
            )
        )

        // Internal refracted cyan & warm amber caustics clipped to sphere
        ctx.drawLayer { layer in
            layer.clip(to: spherePath)

            let cyanCenter = CGPoint(x: center.x - sphereRadius * 0.42, y: center.y + sphereRadius * 0.48)
            layer.fill(
                Path(ellipseIn: CGRect(x: cyanCenter.x - sphereRadius, y: cyanCenter.y - sphereRadius * 0.7, width: sphereRadius * 2, height: sphereRadius * 1.4)),
                with: .radialGradient(
                    Gradient(colors: [
                        SomaPalette.cyan.opacity(0.32 * energy * breath),
                        Color.clear
                    ]),
                    center: cyanCenter,
                    startRadius: 2,
                    endRadius: sphereRadius * 0.95
                )
            )

            let amberCenter = CGPoint(x: center.x + sphereRadius * 0.46, y: center.y + sphereRadius * 0.38)
            layer.fill(
                Path(ellipseIn: CGRect(x: amberCenter.x - sphereRadius * 0.85, y: amberCenter.y - sphereRadius * 0.7, width: sphereRadius * 1.7, height: sphereRadius * 1.4)),
                with: .radialGradient(
                    Gradient(colors: [
                        SomaPalette.amber.opacity(0.26 * energy * breath),
                        Color.clear
                    ]),
                    center: amberCenter,
                    startRadius: 2,
                    endRadius: sphereRadius * 0.88
                )
            )

            // Faint upper horizon glass sweep
            let upperCenter = CGPoint(x: center.x + sphereRadius * 0.1, y: center.y - sphereRadius * 0.58)
            layer.fill(
                Path(ellipseIn: CGRect(x: upperCenter.x - sphereRadius * 0.95, y: upperCenter.y - sphereRadius * 0.55, width: sphereRadius * 1.9, height: sphereRadius * 1.1)),
                with: .radialGradient(
                    Gradient(colors: [
                        Color(red: 196 / 255, green: 224 / 255, blue: 248 / 255, opacity: 0.24 * max(energy, 0.5)),
                        Color.clear
                    ]),
                    center: upperCenter,
                    startRadius: 1,
                    endRadius: sphereRadius * 0.85
                )
            )

            // Crisp curved top-left specular crescent reflection
            var crescent = Path()
            crescent.addArc(
                center: CGPoint(x: center.x - sphereRadius * 0.06, y: center.y - sphereRadius * 0.05),
                radius: sphereRadius * 0.78,
                startAngle: .degrees(202),
                endAngle: .degrees(252),
                clockwise: false
            )
            layer.stroke(
                crescent,
                with: .linearGradient(
                    Gradient(colors: [
                        Color.white.opacity(0.05),
                        Color.white.opacity(0.46 * max(energy, 0.55)),
                        Color.white.opacity(0.08)
                    ]),
                    startPoint: CGPoint(x: center.x - sphereRadius * 0.7, y: center.y - sphereRadius * 0.2),
                    endPoint: CGPoint(x: center.x, y: center.y - sphereRadius * 0.8)
                ),
                style: StrokeStyle(lineWidth: 2.2 * baseScale, lineCap: .round)
            )

            // Subtle refracted inner ring ghosts behind crystal face
            drawInnerRefractedRing(
                layer: &layer,
                center: center,
                rx: rx * 0.95,
                ry: ry * 0.95,
                angleDeg: tiltDeg,
                color: SomaPalette.amber.opacity(0.18 * energy),
                lineWidth: 2.2 * baseScale
            )
            drawInnerRefractedRing(
                layer: &layer,
                center: center,
                rx: rx * 0.95,
                ry: ry * 0.95,
                angleDeg: -tiltDeg,
                color: SomaPalette.cyan.opacity(0.20 * energy),
                lineWidth: 2.2 * baseScale
            )
        }

        // Fresnel outer glass rim of the central sphere
        ctx.stroke(
            spherePath,
            with: .linearGradient(
                Gradient(stops: [
                    .init(color: Color(red: 205 / 255, green: 232 / 255, blue: 252 / 255, opacity: 0.45 * max(energy, 0.5)), location: 0.0),
                    .init(color: Color.white.opacity(0.08), location: 0.48),
                    .init(color: SomaPalette.amberWarm.opacity(0.28 * max(energy, 0.4)), location: 0.82),
                    .init(color: SomaPalette.cyan.opacity(0.32 * max(energy, 0.4)), location: 1.0)
                ]),
                startPoint: CGPoint(x: sphereRect.minX, y: sphereRect.minY),
                endPoint: CGPoint(x: sphereRect.maxX, y: sphereRect.maxY)
            ),
            lineWidth: 1.05 * baseScale
        )

        // 5. Front halves of both tilted orbital glass rings (crossing cleanly over the sphere)
        let amberPhase = mode == .offline ? nil : (time * ringSpeed + 0.18).truncatingRemainder(dividingBy: 1.0)
        let cyanPhase = mode == .offline ? nil : (time * ringSpeed * 0.86 + 0.62).truncatingRemainder(dividingBy: 1.0)

        drawGlassRingHalf(
            ctx: &ctx,
            center: center,
            rx: rx,
            ry: ry,
            angleDeg: tiltDeg,
            isFront: true,
            palette: .amber,
            energy: energy * breath,
            scale: baseScale,
            cometPhase: amberPhase
        )
        drawGlassRingHalf(
            ctx: &ctx,
            center: center,
            rx: rx,
            ry: ry,
            angleDeg: -tiltDeg,
            isFront: true,
            palette: .cyan,
            energy: energy * breath,
            scale: baseScale,
            cometPhase: cyanPhase
        )
    }

    private enum RingPalette {
        case cyan
        case amber

        var glow: Color {
            self == .cyan ? SomaPalette.cyan : SomaPalette.amber
        }

        var coreStart: Color {
            self == .cyan
                ? Color(red: 56 / 255, green: 189 / 255, blue: 248 / 255)
                : Color(red: 234 / 255, green: 128 / 255, blue: 52 / 255)
        }

        var coreMid: Color {
            self == .cyan
                ? Color(red: 125 / 255, green: 211 / 255, blue: 252 / 255)
                : Color(red: 251 / 255, green: 191 / 255, blue: 36 / 255)
        }

        var specular: Color {
            self == .cyan
                ? Color(red: 224 / 255, green: 242 / 255, blue: 254 / 255)
                : Color(red: 254 / 255, green: 243 / 255, blue: 199 / 255)
        }
    }

    private func ellipsePoint(rx: CGFloat, ry: CGFloat, t: Double) -> CGPoint {
        CGPoint(x: rx * CGFloat(cos(t)), y: ry * CGFloat(sin(t)))
    }

    private func ringHalfPath(rx: CGFloat, ry: CGFloat, isFront: Bool, steps: Int = 56) -> Path {
        let start = isFront ? 0.0 : Double.pi
        let end = isFront ? Double.pi : Double.pi * 2.0
        var path = Path()
        for i in 0...steps {
            let t = start + (end - start) * Double(i) / Double(steps)
            let p = ellipsePoint(rx: rx, ry: ry, t: t)
            if i == 0 {
                path.move(to: p)
            } else {
                path.addLine(to: p)
            }
        }
        return path
    }

    private func drawInnerRefractedRing(
        layer: inout GraphicsContext,
        center: CGPoint,
        rx: CGFloat,
        ry: CGFloat,
        angleDeg: Double,
        color: Color,
        lineWidth: CGFloat
    ) {
        layer.drawLayer { sub in
            sub.translateBy(x: center.x, y: center.y)
            sub.rotate(by: .degrees(angleDeg))
            let path = ringHalfPath(rx: rx, ry: ry, isFront: false, steps: 40)
            sub.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: lineWidth, lineCap: .round))
        }
    }

    private func drawGlassRingHalf(
        ctx: inout GraphicsContext,
        center: CGPoint,
        rx: CGFloat,
        ry: CGFloat,
        angleDeg: Double,
        isFront: Bool,
        palette: RingPalette,
        energy: Double,
        scale: CGFloat,
        cometPhase: Double?
    ) {
        let depthFade = isFront ? 1.0 : 0.62
        let alpha = min(1.0, max(0.18, energy * depthFade))
        let path = ringHalfPath(rx: rx, ry: ry, isFront: isFront)

        ctx.drawLayer { layer in
            layer.translateBy(x: center.x, y: center.y)
            layer.rotate(by: .degrees(angleDeg))

            // Outer soft bloom
            layer.stroke(
                path,
                with: .color(palette.glow.opacity(0.17 * alpha)),
                style: StrokeStyle(lineWidth: 11.0 * scale, lineCap: .round)
            )
            // Tight mid halo
            layer.stroke(
                path,
                with: .color(palette.glow.opacity(0.32 * alpha)),
                style: StrokeStyle(lineWidth: 6.2 * scale, lineCap: .round)
            )
            // Translucent glass ring body
            layer.stroke(
                path,
                with: .linearGradient(
                    Gradient(colors: [
                        palette.coreStart.opacity(0.86 * alpha),
                        palette.coreMid.opacity(0.92 * alpha),
                        palette.coreStart.opacity(0.76 * alpha)
                    ]),
                    startPoint: CGPoint(x: -rx, y: 0),
                    endPoint: CGPoint(x: rx, y: 0)
                ),
                style: StrokeStyle(lineWidth: 3.6 * scale, lineCap: .round)
            )
            // Crisp glass specular core rim
            layer.stroke(
                path,
                with: .linearGradient(
                    Gradient(colors: [
                        palette.specular.opacity(0.28 * alpha),
                        palette.specular.opacity(isFront ? 0.90 * alpha : 0.45 * alpha),
                        palette.specular.opacity(0.28 * alpha)
                    ]),
                    startPoint: CGPoint(x: -rx, y: 0),
                    endPoint: CGPoint(x: rx, y: 0)
                ),
                style: StrokeStyle(lineWidth: 1.05 * scale, lineCap: .round)
            )

            // Smooth traveling highlight bead along front arc when live/warm
            if isFront, let phase = cometPhase {
                let t = phase * Double.pi
                let pt = ellipsePoint(rx: rx, ry: ry, t: t)
                let beadR = 5.2 * scale
                layer.fill(
                    Path(ellipseIn: CGRect(x: pt.x - beadR, y: pt.y - beadR, width: beadR * 2, height: beadR * 2)),
                    with: .radialGradient(
                        Gradient(colors: [
                            palette.specular.opacity(0.95 * alpha),
                            palette.glow.opacity(0.45 * alpha),
                            Color.clear
                        ]),
                        center: pt,
                        startRadius: 0.5,
                        endRadius: beadR
                    )
                )
            }
        }
    }
}

/// Tactile smoked-glass pill switch with glowing jewel indicator (`LIVE` / `WARM` / `OFF`).
public struct LivePowerPill: View {
    public var mode: OrbPowerMode
    public var label: String
    public var action: () -> Void

    @State private var glowPulse = false

    public init(mode: OrbPowerMode, label: String, action: @escaping () -> Void) {
        self.mode = mode
        self.label = label
        self.action = action
    }

    private var jewelCore: Color {
        switch mode {
        case .live: return Color(red: 196 / 255, green: 252 / 255, blue: 244 / 255)
        case .warm: return Color(red: 254 / 255, green: 240 / 255, blue: 170 / 255)
        case .offline: return Color(red: 88 / 255, green: 100 / 255, blue: 116 / 255)
        }
    }

    private var jewelMid: Color {
        switch mode {
        case .live: return SomaPalette.mintBright
        case .warm: return SomaPalette.amberWarm
        case .offline: return Color(red: 46 / 255, green: 54 / 255, blue: 66 / 255)
        }
    }

    private var jewelHalo: Color {
        switch mode {
        case .live: return SomaPalette.mintBright
        case .warm: return SomaPalette.amber
        case .offline: return Color.clear
        }
    }

    public var body: some View {
        Button(action: action) {
            HStack(spacing: 11) {
                Text(label)
                    .font(SomaFont.sans(12.5, weight: .bold))
                    .tracking(0.6)
                    .foregroundColor(mode == .offline ? SomaPalette.inkMuted : SomaPalette.inkPrimary)
                    .lineLimit(1)

                ZStack {
                    if mode != .offline {
                        Circle()
                            .fill(jewelHalo.opacity(glowPulse ? 0.50 : 0.28))
                            .frame(width: 28, height: 28)
                            .blur(radius: 6)
                    }
                    Circle()
                        .fill(
                            RadialGradient(
                                colors: [jewelCore, jewelMid, jewelMid.opacity(mode == .offline ? 0.9 : 0.65)],
                                center: UnitPoint(x: 0.36, y: 0.34),
                                startRadius: 1,
                                endRadius: 13
                            )
                        )
                        .frame(width: 22, height: 22)
                        .overlay(
                            Circle()
                                .strokeBorder(Color.white.opacity(mode == .offline ? 0.14 : 0.48), lineWidth: 0.7)
                        )
                }
                .frame(width: 24, height: 24)
            }
            .padding(.leading, 14)
            .padding(.trailing, 7)
            .frame(height: 36)
            .background {
                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [
                                Color(red: 40 / 255, green: 49 / 255, blue: 62 / 255, opacity: 0.84),
                                Color(red: 22 / 255, green: 29 / 255, blue: 40 / 255, opacity: 0.92)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
            }
            .overlay(
                Capsule()
                    .strokeBorder(
                        LinearGradient(
                            colors: [
                                Color(red: 190 / 255, green: 215 / 255, blue: 245 / 255, opacity: 0.30),
                                Color(red: 140 / 255, green: 165 / 255, blue: 200 / 255, opacity: 0.10)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 0.85
                    )
            )
            .shadow(color: mode == .offline ? Color.black.opacity(0.28) : jewelHalo.opacity(0.22), radius: 9, x: 0, y: 2)
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .onAppear {
            withAnimation(.easeInOut(duration: 1.7).repeatForever(autoreverses: true)) {
                glowPulse = true
            }
        }
    }
}

/// Recessed smoked-glass telemetry cell with glowing dot, smooth anti-aliased Bezier
/// sparkline + translucent vertical gradient fill, and bold Geist readout (`—` when nil).
public struct MicroScopeTile: View {
    public var title: String
    public var valueText: String
    public var accent: Color
    public var samples: [Double] // normalized 0.0...1.0; empty shows honest flat baseline

    public init(title: String, valueText: String, accent: Color, samples: [Double]) {
        self.title = title
        self.valueText = valueText
        self.accent = accent
        self.samples = samples
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                ZStack {
                    Circle()
                        .fill(accent.opacity(0.35))
                        .frame(width: 11, height: 11)
                        .blur(radius: 2)
                    Circle()
                        .fill(accent)
                        .frame(width: 6.5, height: 6.5)
                }
                .frame(width: 8, height: 8)

                Text(title)
                    .font(SomaFont.sans(11, weight: .medium))
                    .foregroundColor(SomaPalette.inkSecondary)
                    .lineLimit(1)
            }

            Canvas { ctx, size in
                drawCurve(ctx: &ctx, size: size)
            }
            .frame(height: 28)

            Text(valueText)
                .font(SomaFont.sans(18, weight: .bold))
                .monospacedDigit()
                .foregroundColor(valueText == "—" ? SomaPalette.inkMuted : SomaPalette.inkPrimary)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func drawCurve(ctx: inout GraphicsContext, size: CGSize) {
        let w = size.width
        let h = size.height
        let padTop: CGFloat = 5
        let padBottom: CGFloat = 3
        let padRight: CGFloat = 4
        let usableW = max(1, w - padRight)
        let usableH = max(1, h - padTop - padBottom)

        guard !samples.isEmpty else {
            // Honest unpopulated baseline (no fake curve data)
            var baseline = Path()
            let y = h - padBottom - usableH * 0.22
            baseline.move(to: CGPoint(x: 0, y: y))
            baseline.addLine(to: CGPoint(x: usableW, y: y))
            ctx.stroke(
                baseline,
                with: .color(SomaPalette.inkMuted.opacity(0.24)),
                style: StrokeStyle(lineWidth: 1.2, lineCap: .round, dash: [3, 3])
            )
            return
        }

        let pts: [CGPoint]
        if samples.count == 1 {
            let y = padTop + (1.0 - CGFloat(max(0.0, min(1.0, samples[0])))) * usableH
            pts = [CGPoint(x: 0, y: y), CGPoint(x: usableW, y: y)]
        } else {
            pts = samples.enumerated().map { idx, val in
                let x = usableW * CGFloat(idx) / CGFloat(samples.count - 1)
                let clamped = max(0.0, min(1.0, val))
                let y = padTop + (1.0 - CGFloat(clamped)) * usableH
                return CGPoint(x: x, y: y)
            }
        }

        let linePath = smoothPath(points: pts)
        var fillPath = linePath
        fillPath.addLine(to: CGPoint(x: pts.last!.x, y: h))
        fillPath.addLine(to: CGPoint(x: pts.first!.x, y: h))
        fillPath.closeSubpath()

        ctx.fill(
            fillPath,
            with: .linearGradient(
                Gradient(colors: [
                    accent.opacity(0.26),
                    accent.opacity(0.0)
                ]),
                startPoint: CGPoint(x: 0, y: padTop),
                endPoint: CGPoint(x: 0, y: h)
            )
        )

        ctx.stroke(
            linePath,
            with: .color(accent.opacity(0.32)),
            style: StrokeStyle(lineWidth: 4.5, lineCap: .round, lineJoin: .round)
        )
        ctx.stroke(
            linePath,
            with: .color(accent),
            style: StrokeStyle(lineWidth: 1.9, lineCap: .round, lineJoin: .round)
        )

        if let end = pts.last {
            ctx.fill(
                Path(ellipseIn: CGRect(x: end.x - 5, y: end.y - 5, width: 10, height: 10)),
                with: .radialGradient(
                    Gradient(colors: [accent.opacity(0.55), Color.clear]),
                    center: end,
                    startRadius: 1,
                    endRadius: 5
                )
            )
            ctx.fill(
                Path(ellipseIn: CGRect(x: end.x - 2.3, y: end.y - 2.3, width: 4.6, height: 4.6)),
                with: .color(Color.white.opacity(0.95))
            )
        }
    }

    private func smoothPath(points: [CGPoint]) -> Path {
        var path = Path()
        guard let first = points.first else { return path }
        path.move(to: first)
        guard points.count > 1 else { return path }
        if points.count == 2 {
            path.addLine(to: points[1])
            return path
        }
        // Catmull-Rom to cubic Bezier conversion for silky sparklines
        for i in 0..<(points.count - 1) {
            let p0 = points[max(0, i - 1)]
            let p1 = points[i]
            let p2 = points[i + 1]
            let p3 = points[min(points.count - 1, i + 2)]

            let cp1 = CGPoint(
                x: p1.x + (p2.x - p0.x) / 6.0,
                y: p1.y + (p2.y - p0.y) / 6.0
            )
            let cp2 = CGPoint(
                x: p2.x - (p3.x - p1.x) / 6.0,
                y: p2.y - (p3.y - p1.y) / 6.0
            )
            path.addCurve(to: p2, control1: cp1, control2: cp2)
        }
        return path
    }
}

/// Recessed `VRAM` / `Budget` horizontal segmented amber LED bar meter (`—` when unknown).
public struct SegmentedMeterTile: View {
    public var title: String
    public var valueText: String
    public var ratio: Double? // 0.0...1.0 when known; nil keeps all segments subtly dim
    public var accent: Color
    public var segmentCount: Int

    public init(
        title: String,
        valueText: String,
        ratio: Double?,
        accent: Color = SomaPalette.amber,
        segmentCount: Int = 10
    ) {
        self.title = title
        self.valueText = valueText
        self.ratio = ratio
        self.accent = accent
        self.segmentCount = max(4, segmentCount)
    }

    private var litCount: Int {
        guard let ratio, ratio.isFinite, ratio > 0 else { return 0 }
        let clamped = max(0.0, min(1.0, ratio))
        return max(1, Int((clamped * Double(segmentCount)).rounded()))
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                ZStack {
                    Circle()
                        .fill(accent.opacity(0.35))
                        .frame(width: 11, height: 11)
                        .blur(radius: 2)
                    Circle()
                        .fill(accent)
                        .frame(width: 6.5, height: 6.5)
                }
                .frame(width: 8, height: 8)

                Text(title)
                    .font(SomaFont.sans(11, weight: .medium))
                    .foregroundColor(SomaPalette.inkSecondary)
                    .lineLimit(1)
            }

            HStack(spacing: 2.2) {
                ForEach(0..<segmentCount, id: \.self) { idx in
                    let isLit = idx < litCount
                    RoundedRectangle(cornerRadius: 1.4, style: .continuous)
                        .fill(
                            isLit
                                ? LinearGradient(
                                    colors: [SomaPalette.amberWarm, accent],
                                    startPoint: .top,
                                    endPoint: .bottom
                                )
                                : LinearGradient(
                                    colors: [
                                        Color(red: 54 / 255, green: 62 / 255, blue: 74 / 255, opacity: 0.45),
                                        Color(red: 36 / 255, green: 42 / 255, blue: 52 / 255, opacity: 0.45)
                                    ],
                                    startPoint: .top,
                                    endPoint: .bottom
                                )
                        )
                        .frame(maxWidth: .infinity, minHeight: 8, maxHeight: 8)
                        .shadow(color: isLit ? accent.opacity(0.45) : .clear, radius: 2.5, x: 0, y: 0)
                }
            }
            .padding(.horizontal, 2)
            .padding(.vertical, 2)
            .background(
                Capsule()
                    .fill(Color.black.opacity(0.34))
                    .overlay(
                        Capsule()
                            .strokeBorder(SomaPalette.innerHairline, lineWidth: 0.5)
                    )
            )
            .frame(height: 28, alignment: .center)

            Text(valueText)
                .font(SomaFont.sans(18, weight: .bold))
                .monospacedDigit()
                .foregroundColor(valueText == "—" ? SomaPalette.inkMuted : SomaPalette.inkPrimary)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}
