import AppKit
import CoreText
import SwiftUI

/// Typography helper implementing the SexOS / SYMP / PMS VST house style:
/// bundled OFL Geist Sans slightly bolded (Medium / SemiBold / Bold) and
/// GeistMono-Medium, with automatic safe registration and crisp SF fallback.
public enum SomaFont {
    private static let lock = NSLock()
    private static var didRegister = false
    private static var cachedRegisteredCount = 0

    private static var cachedGeistMedium: String?
    private static var cachedGeistSemiBold: String?
    private static var cachedGeistBold: String?
    private static var cachedGeistMono: String?

    @discardableResult
    public static func registerIfNeeded() -> Int {
        lock.lock()
        defer { lock.unlock() }
        if didRegister { return cachedRegisteredCount }
        didRegister = true
        cachedRegisteredCount = registerBundledFonts()
        cachedGeistMedium = resolveFont(candidates: ["Geist-Medium", "GeistSans-Medium", "Geist-Regular", "Geist"])
        cachedGeistSemiBold = resolveFont(candidates: ["Geist-SemiBold", "GeistSans-SemiBold", "Geist-Bold", "Geist-Medium"])
        cachedGeistBold = resolveFont(candidates: ["Geist-Bold", "GeistSans-Bold", "Geist-SemiBold", "Geist-Medium"])
        cachedGeistMono = resolveFont(candidates: ["GeistMono-Medium", "GeistMono-Regular", "GeistMono-SemiBold"])
        return cachedRegisteredCount
    }

    public static var isGeistAvailable: Bool {
        registerIfNeeded()
        return cachedGeistMedium != nil && cachedGeistSemiBold != nil
    }

    public static func sans(_ size: CGFloat, weight: Font.Weight = .medium) -> Font {
        registerIfNeeded()
        let name: String?
        switch weight {
        case .bold, .heavy, .black:
            name = cachedGeistBold
        case .semibold:
            name = cachedGeistSemiBold
        default:
            name = cachedGeistMedium
        }
        if let name {
            return .custom(name, size: size)
        }
        let fallbackWeight: Font.Weight = (weight == .regular) ? .medium : weight
        return .system(size: size, weight: fallbackWeight, design: .default)
    }

    public static func mono(_ size: CGFloat, weight: Font.Weight = .medium) -> Font {
        registerIfNeeded()
        if let name = cachedGeistMono {
            return .custom(name, size: size)
        }
        return .system(size: size, weight: weight, design: .monospaced)
    }

    private static func registerBundledFonts() -> Int {
        var candidateDirs: [URL] = []

        if let resourceURL = Bundle.main.resourceURL {
            candidateDirs.append(resourceURL.appendingPathComponent("Fonts"))
            candidateDirs.append(resourceURL.appendingPathComponent("Resources/Fonts"))
            candidateDirs.append(resourceURL.appendingPathComponent("SomaBar_SomaBar.bundle/Contents/Resources/Resources/Fonts"))
            candidateDirs.append(resourceURL.appendingPathComponent("SomaBar_SomaBar.bundle/Resources/Fonts"))
            candidateDirs.append(resourceURL)
        }

        let mainBundleURL = Bundle.main.bundleURL
        candidateDirs.append(mainBundleURL.appendingPathComponent("SomaBar_SomaBar.bundle/Contents/Resources/Resources/Fonts"))
        candidateDirs.append(mainBundleURL.appendingPathComponent("SomaBar_SomaBar.bundle/Resources/Fonts"))

        if let execDir = Bundle.main.executableURL?.deletingLastPathComponent() {
            candidateDirs.append(execDir.appendingPathComponent("SomaBar_SomaBar.bundle/Contents/Resources/Resources/Fonts"))
            candidateDirs.append(execDir.appendingPathComponent("SomaBar_SomaBar.bundle/Resources/Fonts"))
            candidateDirs.append(execDir.appendingPathComponent("Fonts"))
        }

        if let arg0 = CommandLine.arguments.first, !arg0.isEmpty {
            let binDir = URL(fileURLWithPath: arg0).standardizedFileURL.deletingLastPathComponent()
            candidateDirs.append(binDir.appendingPathComponent("SomaBar_SomaBar.bundle/Contents/Resources/Resources/Fonts"))
            candidateDirs.append(binDir.appendingPathComponent("SomaBar_SomaBar.bundle/Resources/Fonts"))
            candidateDirs.append(binDir.appendingPathComponent("Resources/Fonts"))
        }

        // Also check Bundle.allBundles so `swift test` picks up SomaBar_SomaBar.bundle cleanly.
        for bundle in Bundle.allBundles {
            if let rURL = bundle.resourceURL {
                candidateDirs.append(rURL.appendingPathComponent("Resources/Fonts"))
                candidateDirs.append(rURL.appendingPathComponent("Fonts"))
            }
            candidateDirs.append(bundle.bundleURL.appendingPathComponent("Resources/Fonts"))
        }

        let fm = FileManager.default
        var seenFiles = Set<String>()
        var registeredCount = 0

        for dir in candidateDirs where fm.fileExists(atPath: dir.path) {
            guard let files = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else {
                continue
            }
            for url in files {
                let ext = url.pathExtension.lowercased()
                let name = url.lastPathComponent.lowercased()
                guard (ext == "ttf" || ext == "otf"), name.contains("geist") else { continue }
                let canonical = url.standardizedFileURL.path
                guard seenFiles.insert(canonical).inserted else { continue }
                var error: Unmanaged<CFError>?
                let ok = CTFontManagerRegisterFontsForURL(url as CFURL, .process, &error)
                if ok {
                    registeredCount += 1
                } else if let cfErr = error?.takeRetainedValue() {
                    let code = CFErrorGetCode(cfErr)
                    // kCTFontManagerErrorAlreadyRegistered == 105 (or 305 on newer SDKs)
                    if code == 105 || code == 305 {
                        registeredCount += 1
                    }
                }
            }
        }
        return registeredCount
    }

    private static func resolveFont(candidates: [String]) -> String? {
        for name in candidates {
            if NSFont(name: name, size: 13) != nil {
                return name
            }
        }
        return nil
    }
}

/// Color and surface tokens calibrated to the approved diegetic smoked-glass render.
public enum SomaPalette {
    // Obsidian base fills
    public static let obsidianTop = Color(red: 12 / 255, green: 17 / 255, blue: 26 / 255)      // #0c111a
    public static let obsidianBottom = Color(red: 10 / 255, green: 15 / 255, blue: 24 / 255)   // #0a0f18
    public static let bayTop = Color(red: 28 / 255, green: 36 / 255, blue: 48 / 255, opacity: 0.56)
    public static let bayBottom = Color(red: 16 / 255, green: 22 / 255, blue: 32 / 255, opacity: 0.72)
    public static let recessFill = Color(red: 8 / 255, green: 12 / 255, blue: 19 / 255, opacity: 0.68)

    // Razor-thin specular rims
    public static let rimHighlight = Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: 0.22)
    public static let rimMid = Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: 0.08)
    public static let rimBottom = Color(red: 120 / 255, green: 145 / 255, blue: 180 / 255, opacity: 0.14)
    public static let innerHairline = Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: 0.11)
    public static let divider = Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: 0.10)

    // Diegetic luminous accents
    public static let cyan = Color(red: 56 / 255, green: 189 / 255, blue: 248 / 255)          // #38bdf8
    public static let cyanGlow = Color(red: 34 / 255, green: 211 / 255, blue: 238 / 255)      // #22d3ee
    public static let amber = Color(red: 245 / 255, green: 158 / 255, blue: 11 / 255)         // #f59e0b
    public static let amberWarm = Color(red: 251 / 255, green: 191 / 255, blue: 36 / 255)     // #fbbf24
    public static let amberCopper = Color(red: 234 / 255, green: 128 / 255, blue: 52 / 255)   // #ea8034
    public static let mint = Color(red: 52 / 255, green: 211 / 255, blue: 153 / 255)          // #34d399
    public static let mintBright = Color(red: 94 / 255, green: 234 / 255, blue: 212 / 255)    // #5eead4

    // Typography inks
    public static let inkPrimary = Color(red: 234 / 255, green: 240 / 255, blue: 248 / 255)
    public static let inkSecondary = Color(red: 156 / 255, green: 170 / 255, blue: 188 / 255)
    public static let inkMuted = Color(red: 116 / 255, green: 130 / 255, blue: 148 / 255)
}

public enum GlassPalette {
    public static func specularStroke(colorScheme: ColorScheme, intensity: Double = 1.0) -> LinearGradient {
        if colorScheme == .dark {
            return LinearGradient(
                colors: [
                    Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: 0.24 * intensity),
                    Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: 0.11 * intensity),
                    Color(red: 120 / 255, green: 145 / 255, blue: 180 / 255, opacity: 0.14 * intensity)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        }
        return LinearGradient(
            colors: [
                Color.white.opacity(0.76 * intensity),
                Color.white.opacity(0.22 * intensity),
                Color.primary.opacity(0.16 * intensity)
            ],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
    }

    public static func panelFill(colorScheme: ColorScheme) -> LinearGradient {
        if colorScheme == .dark {
            return LinearGradient(
                colors: [
                    SomaPalette.obsidianTop.opacity(0.84),
                    SomaPalette.obsidianBottom.opacity(0.92)
                ],
                startPoint: .top,
                endPoint: .bottom
            )
        }
        return LinearGradient(
            colors: [
                Color.white.opacity(0.72),
                Color.white.opacity(0.50)
            ],
            startPoint: .topLeading,
            endPoint: .bottomTrailing
        )
    }

    public static func bayFill(colorScheme: ColorScheme) -> LinearGradient {
        if colorScheme == .dark {
            return LinearGradient(
                colors: [
                    SomaPalette.bayTop,
                    SomaPalette.bayBottom
                ],
                startPoint: .top,
                endPoint: .bottom
            )
        }
        return LinearGradient(
            colors: [
                Color.white.opacity(0.62),
                Color.white.opacity(0.42)
            ],
            startPoint: .top,
            endPoint: .bottom
        )
    }

    public static func ambientTint(for statusColor: Color, colorScheme: ColorScheme) -> some View {
        ZStack {
            RadialGradient(
                colors: [
                    SomaPalette.cyan.opacity(colorScheme == .dark ? 0.08 : 0.05),
                    Color.clear
                ],
                center: UnitPoint(x: 0.25, y: 0.22),
                startRadius: 8,
                endRadius: 190
            )
            RadialGradient(
                colors: [
                    SomaPalette.amber.opacity(colorScheme == .dark ? 0.055 : 0.04),
                    Color.clear
                ],
                center: UnitPoint(x: 0.72, y: 0.45),
                startRadius: 10,
                endRadius: 210
            )
            RadialGradient(
                colors: [
                    statusColor.opacity(colorScheme == .dark ? 0.07 : 0.05),
                    Color.clear
                ],
                center: UnitPoint(x: 0.12, y: 0.06),
                startRadius: 4,
                endRadius: 120
            )
        }
        .allowsHitTesting(false)
    }
}

private struct SomaSnapshotModeKey: EnvironmentKey {
    static let defaultValue: Bool = false
}

public extension EnvironmentValues {
    /// True strictly during offscreen `ImageRenderer` captures so platform-backed
    /// `.glassEffect` layers (which `ImageRenderer` drops along with child content)
    /// fall back to the identical vector obsidian panel fill and specular rim.
    var somaSnapshotMode: Bool {
        get { self[SomaSnapshotModeKey.self] }
        set { self[SomaSnapshotModeKey.self] = newValue }
    }
}

public struct LiquidGlassPanelModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.somaSnapshotMode) private var isSnapshotMode
    var cornerRadius: CGFloat
    var glowColor: Color

    public func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        if #available(macOS 26.0, *), !isSnapshotMode {
            content
                .background {
                    ZStack {
                        shape.fill(GlassPalette.panelFill(colorScheme: colorScheme))
                        GlassPalette.ambientTint(for: glowColor, colorScheme: colorScheme)
                            .clipShape(shape)
                    }
                }
                .glassEffect(.regular, in: shape)
                .overlay(
                    shape.strokeBorder(GlassPalette.specularStroke(colorScheme: colorScheme, intensity: 1.0), lineWidth: 0.9)
                )
        } else {
            content
                .background {
                    ZStack {
                        if !isSnapshotMode {
                            shape.fill(.ultraThinMaterial)
                        }
                        shape.fill(GlassPalette.panelFill(colorScheme: colorScheme))
                        GlassPalette.ambientTint(for: glowColor, colorScheme: colorScheme)
                            .clipShape(shape)
                    }
                }
                .clipShape(shape)
                .overlay(
                    shape.strokeBorder(GlassPalette.specularStroke(colorScheme: colorScheme, intensity: 1.0), lineWidth: 0.9)
                )
                .shadow(color: Color.black.opacity(0.42), radius: 22, x: 0, y: 12)
        }
    }
}

/// Recessed smoked-glass module container used for the Hero bay, telemetry strip, API OUT, and quick chat.
public struct DiegeticModuleModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    var cornerRadius: CGFloat
    var borderColor: Color?
    var glowColor: Color?

    public func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        content
            .background {
                ZStack {
                    shape.fill(GlassPalette.bayFill(colorScheme: colorScheme))
                    // Subtle top inner sheen
                    VStack(spacing: 0) {
                        LinearGradient(
                            colors: [
                                Color.white.opacity(colorScheme == .dark ? 0.055 : 0.35),
                                Color.clear
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                        .frame(height: 18)
                        Spacer(minLength: 0)
                    }
                    .clipShape(shape)
                }
            }
            .clipShape(shape)
            .overlay {
                if let borderColor {
                    shape.strokeBorder(borderColor, lineWidth: 1.1)
                } else {
                    shape.strokeBorder(
                        LinearGradient(
                            colors: [
                                Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: colorScheme == .dark ? 0.19 : 0.45),
                                Color(red: 180 / 255, green: 205 / 255, blue: 240 / 255, opacity: colorScheme == .dark ? 0.07 : 0.22)
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        ),
                        lineWidth: 0.75
                    )
                }
            }
            .shadow(
                color: glowColor?.opacity(0.28) ?? Color.black.opacity(colorScheme == .dark ? 0.28 : 0.06),
                radius: glowColor != nil ? 10 : 4,
                x: 0,
                y: 2
            )
    }
}

public struct LiquidGlassTileModifier: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    var isActive: Bool
    var accent: Color
    var cornerRadius: CGFloat

    public func body(content: Content) -> some View {
        let shape = RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
        content
            .background {
                ZStack {
                    shape.fill(.regularMaterial)
                    if isActive {
                        shape.fill(
                            LinearGradient(
                                colors: [
                                    accent.opacity(colorScheme == .dark ? 0.28 : 0.18),
                                    accent.opacity(colorScheme == .dark ? 0.10 : 0.06)
                                ],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                    } else {
                        shape.fill(Color.primary.opacity(colorScheme == .dark ? 0.03 : 0.02))
                    }
                }
            }
            .clipShape(shape)
            .overlay(
                shape.strokeBorder(
                    isActive
                        ? LinearGradient(
                            colors: [accent.opacity(0.9), Color.white.opacity(colorScheme == .dark ? 0.30 : 0.65)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                        : GlassPalette.specularStroke(colorScheme: colorScheme, intensity: 0.75),
                    lineWidth: isActive ? 1.05 : 0.65
                )
            )
            .shadow(
                color: isActive ? accent.opacity(colorScheme == .dark ? 0.26 : 0.16) : Color.black.opacity(colorScheme == .dark ? 0.18 : 0.05),
                radius: isActive ? 9 : 3,
                x: 0,
                y: 2
            )
    }
}

public extension View {
    func liquidGlassPanel(cornerRadius: CGFloat = 18, glowColor: Color = SomaPalette.mint) -> some View {
        modifier(LiquidGlassPanelModifier(cornerRadius: cornerRadius, glowColor: glowColor))
    }

    func diegeticModule(cornerRadius: CGFloat = 13, borderColor: Color? = nil, glowColor: Color? = nil) -> some View {
        modifier(DiegeticModuleModifier(cornerRadius: cornerRadius, borderColor: borderColor, glowColor: glowColor))
    }

    func liquidGlassTile(isActive: Bool = false, accent: Color = SomaPalette.amber, cornerRadius: CGFloat = 12) -> some View {
        modifier(LiquidGlassTileModifier(isActive: isActive, accent: accent, cornerRadius: cornerRadius))
    }
}
