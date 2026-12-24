import AppKit
import SwiftUI

/// Subtle dark blurred obsidian wallpaper frame used strictly by `--snapshot` so
/// `MenuBarView` (whose own visual code stays untouched) is rendered by SwiftUI's
/// real `ImageRenderer` over a realistic dark desktop backdrop.
private struct SnapshotWallpaperFrame<Content: View>: View {
    let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        ZStack {
            LinearGradient(
                colors: [
                    Color(red: 7 / 255, green: 10 / 255, blue: 16 / 255),
                    Color(red: 11 / 255, green: 15 / 255, blue: 24 / 255),
                    Color(red: 6 / 255, green: 9 / 255, blue: 14 / 255)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )

            // Soft out-of-focus desktop wallpaper blooms
            Circle()
                .fill(SomaPalette.cyan.opacity(0.18))
                .frame(width: 300, height: 300)
                .blur(radius: 72)
                .offset(x: -115, y: -120)

            Circle()
                .fill(SomaPalette.amber.opacity(0.14))
                .frame(width: 280, height: 280)
                .blur(radius: 78)
                .offset(x: 130, y: 65)

            Circle()
                .fill(Color(red: 56 / 255, green: 94 / 255, blue: 168 / 255).opacity(0.16))
                .frame(width: 340, height: 340)
                .blur(radius: 85)
                .offset(x: -35, y: 185)

            content
                .shadow(color: Color.black.opacity(0.55), radius: 26, x: 0, y: 16)
                .padding(36)
        }
        .environment(\.colorScheme, .dark)
        .environment(\.somaSnapshotMode, true)
    }
}

public enum SnapshotRunner {
    @MainActor
    public static func run(outputPath: String, demoTelemetry: Bool) -> Int32 {
        let fontCount = SomaFont.registerIfNeeded()

        let suiteName = "com.soma.somabar.snapshot.\(UUID().uuidString)"
        guard let defaults = UserDefaults(suiteName: suiteName) else {
            fputs("FAIL: Could not create isolated UserDefaults suite\n", stderr)
            return 1
        }
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let state = AppState(store: ConfigStore(defaults: defaults))
        state.config.language = .en
        state.config.theme = .dark
        state.config.selectedPreset = .localZebra

        if demoTelemetry {
            seedDemoTelemetry(into: state)
        }

        let frame = SnapshotWallpaperFrame {
            MenuBarView(state: state, openSettingsAction: {})
        }

        let renderer = ImageRenderer(content: frame)
        renderer.scale = 2.0
        renderer.isOpaque = true
        renderer.proposedSize = .unspecified

        guard let cgImage = renderer.cgImage else {
            fputs("FAIL: ImageRenderer returned nil CGImage\n", stderr)
            return 1
        }

        let rep = NSBitmapImageRep(cgImage: cgImage)
        rep.size = NSSize(width: CGFloat(cgImage.width) / 2.0, height: CGFloat(cgImage.height) / 2.0)

        guard let pngData = rep.representation(using: .png, properties: [:]) else {
            fputs("FAIL: Failed to encode PNG data\n", stderr)
            return 1
        }

        let expanded = NSString(string: outputPath).expandingTildeInPath
        let outputURL = URL(fileURLWithPath: expanded).standardizedFileURL
        do {
            try FileManager.default.createDirectory(
                at: outputURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            try pngData.write(to: outputURL, options: .atomic)
        } catch {
            fputs("FAIL: Could not write snapshot to \(outputURL.path): \(error.localizedDescription)\n", stderr)
            return 1
        }

        let modeLabel = demoTelemetry ? "demo" : "standby"
        let fontLabel = SomaFont.isGeistAvailable ? "geist=ok(\(fontCount))" : "geist=fallback(\(fontCount))"
        print(
            "SomaBar snapshot OK path=\(outputURL.path) mode=\(modeLabel) " +
            "size=\(cgImage.width)x\(cgImage.height) bytes=\(pngData.count) \(fontLabel)"
        )
        return 0
    }

    @MainActor
    private static func seedDemoTelemetry(into state: AppState) {
        state.health = .online(modelCount: 1, latencyMs: 14)
        state.availableModels = ["Qwen3-1.7B"]
        state.activeModelName = "Qwen3-1.7B"
        state.activeEpochId = "epoch_0004"
        state.vramUsedGB = 3.1
        state.vramTotalGB = 16.0
        state.budgetUsed = 420
        state.budgetTotal = 1000

        let tpsSamples: [Double] = [
            41.8, 45.2, 43.9, 49.4, 53.7, 51.2, 56.8,
            60.5, 58.1, 63.2, 61.0, 65.4, 62.9, 61.4
        ]
        for sample in tpsSamples {
            state.tokPerSecBuffer.push(sample)
        }

        let criticSamples: [Double] = [
            0.72, 0.75, 0.74, 0.79, 0.82, 0.80, 0.85,
            0.84, 0.88, 0.87, 0.91, 0.93, 0.92, 0.94
        ]
        for sample in criticSamples {
            state.criticProbBuffer.push(sample)
        }
    }
}
