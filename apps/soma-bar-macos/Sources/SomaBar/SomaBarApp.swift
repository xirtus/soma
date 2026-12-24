import AppKit
import SwiftUI

final class SomaBarAppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (() -> Void)?

    func applicationWillTerminate(_ notification: Notification) {
        onTerminate?()
    }
}

public enum SelfTestRunner {
    public static func run() -> Int32 {
        var failures: [String] = []

        if URLNormalizer.normalizeBaseURL("127.0.0.1:8080/") != "http://127.0.0.1:8080/v1" {
            failures.append("URL normalizer failed on bare host:port/")
        }
        if URLNormalizer.normalizeBaseURL("https://example.com/v1/v1/") != "https://example.com/v1" {
            failures.append("URL normalizer failed on duplicate /v1/v1/")
        }

        let baselineKeys = Set(Localization.en.allValues().keys)
        for lang in AppLanguage.supportedCodes {
            let map = Localization.strings(for: lang).allValues()
            if Set(map.keys) != baselineKeys {
                failures.append("Locale \(lang.rawValue) key mismatch")
            }
            for (k, v) in map where v.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                failures.append("Locale \(lang.rawValue) has empty key \(k)")
            }
        }

        if RigPreset.localZebra.defaultBaseURL != "http://127.0.0.1:8080/v1" {
            failures.append("localZebra default URL mismatch")
        }
        if RigPreset.somaDaemon.defaultBaseURL != "http://127.0.0.1:8088/v1" {
            failures.append("somaDaemon default URL mismatch")
        }
        if RigPreset.ollama.defaultBaseURL != "http://127.0.0.1:11434/v1" {
            failures.append("ollama default URL mismatch")
        }

        let fontCount = SomaFont.registerIfNeeded()
        if failures.isEmpty {
            let fontState = SomaFont.isGeistAvailable ? "geist=ok(\(fontCount))" : "geist=fallback(\(fontCount))"
            print("SomaBar self-test OK (\(AppLanguage.supportedCodes.count) locales, \(baselineKeys.count) keys, \(fontState))")
            return 0
        }
        for failure in failures {
            fputs("FAIL: \(failure)\n", stderr)
        }
        return 1
    }
}

@main
struct SomaBarMain {
    static func main() {
        SomaFont.registerIfNeeded()
        let args = CommandLine.arguments
        if args.contains("--self-test") {
            exit(SelfTestRunner.run())
        }
        if let snapshotIndex = args.firstIndex(of: "--snapshot") {
            guard snapshotIndex + 1 < args.count else {
                fputs("Usage: SomaBar --snapshot <output.png> [--demo-telemetry]\n", stderr)
                exit(1)
            }
            let outputPath = args[snapshotIndex + 1]
            let demoTelemetry = args.contains("--demo-telemetry")
            let status = MainActor.assumeIsolated {
                SnapshotRunner.run(outputPath: outputPath, demoTelemetry: demoTelemetry)
            }
            exit(status)
        }
        SomaBarApp.main()
    }
}

struct SomaBarApp: App {
    @NSApplicationDelegateAdaptor(SomaBarAppDelegate.self) private var appDelegate
    @StateObject private var state = AppState()

    var body: some Scene {
        MenuBarExtra {
            MenuBarView(state: state, openSettingsAction: openSettingsWindow)
                .onAppear {
                    let appState = state
                    appDelegate.onTerminate = { [weak appState] in
                        Task { @MainActor in
                            appState?.processManager.terminateAll()
                        }
                    }
                }
        } label: {
            Label {
                Text("SomaBar")
            } icon: {
                Image(systemName: menuBarSymbol)
            }
        }
        .menuBarExtraStyle(.window)

        Settings {
            SettingsView(state: state)
        }
        .windowStyle(.hiddenTitleBar)
        .windowResizability(.contentSize)
    }

    private var menuBarSymbol: String {
        switch state.processManager.status {
        case .running: return "bolt.circle.fill"
        case .starting: return "clock.circle"
        case .error: return "exclamationmark.triangle.fill"
        case .stopped: return "circle.grid.2x2.fill"
        }
    }

    private func openSettingsWindow() {
        NSApp.activate(ignoringOtherApps: true)
        if #available(macOS 14.0, *) {
            NSApp.sendAction(Selector(("showSettingsWindow:")), to: nil, from: nil)
        } else {
            NSApp.sendAction(Selector(("showPreferencesWindow:")), to: nil, from: nil)
        }
    }
}
