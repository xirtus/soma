import AppKit
import Foundation

public struct DiscoveredBinaries: Equatable, Sendable {
    public var zebra: String?
    public var somaDaemon: String?
    public var fnords: String?
    public var vegavisDesktop: String?

    public init(
        zebra: String? = nil,
        somaDaemon: String? = nil,
        fnords: String? = nil,
        vegavisDesktop: String? = nil
    ) {
        self.zebra = zebra
        self.somaDaemon = somaDaemon
        self.fnords = fnords
        self.vegavisDesktop = vegavisDesktop
    }
}

@MainActor
public final class ProcessManager: ObservableObject {
    @Published public private(set) var status: DaemonStatus = .stopped
    @Published public private(set) var binaries: DiscoveredBinaries = DiscoveredBinaries()
    @Published public private(set) var logs: [String] = []
    @Published public private(set) var runningComponents: [String] = []

    private var managedProcesses: [String: Process] = [:]
    private let maxLogLines = 300

    public init() {
        refreshBinaries(config: SomaBarConfig())
    }

    public func refreshBinaries(config: SomaBarConfig) {
        binaries = DiscoveredBinaries(
            zebra: Self.findBinary(name: "zebra", overridePath: config.zebraBinaryOverride),
            somaDaemon: Self.findBinary(name: "soma-daemon", overridePath: config.daemonBinaryOverride),
            fnords: Self.findBinary(name: "fnords", overridePath: config.fnordsBinaryOverride),
            vegavisDesktop: Self.findBinary(name: "vegavis-desktop", overridePath: config.vegavisBinaryOverride)
        )
    }

    public static func findBinary(name: String, overridePath: String = "") -> String? {
        let fm = FileManager.default

        let expandedOverride = NSString(string: overridePath.trimmingCharacters(in: .whitespacesAndNewlines)).expandingTildeInPath
        if !expandedOverride.isEmpty, fm.isExecutableFile(atPath: expandedOverride) {
            return expandedOverride
        }

        var searchDirs: [String] = []

        if let resourceURL = Bundle.main.resourceURL {
            searchDirs.append(resourceURL.appendingPathComponent("bin").path)
            searchDirs.append(resourceURL.path)
        }

        let home = fm.homeDirectoryForCurrentUser.path
        searchDirs.append("\(home)/.local/bin")
        searchDirs.append("/opt/homebrew/bin")
        searchDirs.append("/usr/local/bin")
        searchDirs.append("/usr/bin")

        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            searchDirs.append(contentsOf: pathEnv.split(separator: ":").map(String.init))
        }

        var seen = Set<String>()
        for dir in searchDirs where !dir.isEmpty && seen.insert(dir).inserted {
            let candidate = URL(fileURLWithPath: dir).appendingPathComponent(name).path
            if fm.isExecutableFile(atPath: candidate) {
                return candidate
            }
        }
        return nil
    }

    public func startLocalRig(config: SomaBarConfig) {
        refreshBinaries(config: config)
        guard !status.isActive else { return }

        var launchPlan: [(label: String, executable: String, args: [String])] = []

        if config.launchZebraWithRig, let zebraPath = binaries.zebra {
            var args = ["serve"]
            let modelArg = config.zebraModelArg.trimmingCharacters(in: .whitespacesAndNewlines)
            if !modelArg.isEmpty {
                args.append(modelArg)
            }
            args.append(contentsOf: ["--port", "\(config.zebraPort)"])
            launchPlan.append(("zebra", zebraPath, args))
        }

        if config.launchDaemonWithRig, let daemonPath = binaries.somaDaemon {
            let bundle = NSString(string: config.daemonBundlePath).expandingTildeInPath
            let args = ["--bundle", bundle, "--bind", config.daemonBindAddress]
            launchPlan.append(("soma-daemon", daemonPath, args))
        }

        guard !launchPlan.isEmpty else {
            let msg = "No local rig binaries found (zebra / soma-daemon)."
            appendLog("[SomaBar] \(msg)")
            status = .error(msg)
            return
        }

        status = .starting
        var started: [String] = []
        var errors: [String] = []

        for item in launchPlan {
            do {
                let proc = try spawn(label: item.label, executable: item.executable, args: item.args)
                managedProcesses[item.label] = proc
                started.append(item.label)
            } catch {
                let errMsg = "\(item.label): \(error.localizedDescription)"
                appendLog("[SomaBar] Failed to launch \(errMsg)")
                errors.append(errMsg)
            }
        }

        runningComponents = started
        if started.isEmpty {
            status = .error(errors.joined(separator: "; "))
        } else {
            status = .running
            if !errors.isEmpty {
                appendLog("[SomaBar] Partial start warnings: \(errors.joined(separator: "; "))")
            }
        }
    }

    public func stopLocalRig() {
        let targets = managedProcesses
        managedProcesses.removeAll()
        for (label, process) in targets {
            if process.isRunning {
                appendLog("[SomaBar] Stopping \(label) (pid \(process.processIdentifier))…")
                process.terminate()
            }
        }
        runningComponents = []
        status = .stopped
    }

    public func terminateAll() {
        stopLocalRig()
    }

    @discardableResult
    public func launchVegavis(config: SomaBarConfig) -> Bool {
        refreshBinaries(config: config)
        guard let path = binaries.vegavisDesktop else {
            appendLog("[SomaBar] vegavis-desktop not found.")
            return false
        }
        do {
            _ = try spawnDetached(label: "vegavis-desktop", executable: path, args: [])
            return true
        } catch {
            appendLog("[SomaBar] Failed to launch vegavis-desktop: \(error.localizedDescription)")
            return false
        }
    }

    @discardableResult
    public func launchFnordsUI(config: SomaBarConfig) -> Bool {
        refreshBinaries(config: config)
        guard let path = binaries.fnords else {
            appendLog("[SomaBar] fnords not found.")
            return false
        }
        var args = ["ui"]
        let recipes = config.recipesDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if !recipes.isEmpty {
            args.append(contentsOf: ["--recipes-dir", NSString(string: recipes).expandingTildeInPath])
        }
        do {
            _ = try spawnDetached(label: "fnords", executable: path, args: args)
            return true
        } catch {
            appendLog("[SomaBar] Failed to launch fnords ui: \(error.localizedDescription)")
            return false
        }
    }

    public func clearLogs() {
        logs.removeAll()
    }

    public var formattedLogs: String {
        logs.joined(separator: "\n")
    }

    private func spawn(label: String, executable: String, args: [String]) throws -> Process {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args

        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe

        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let chunk = String(data: data, encoding: .utf8) else { return }
            Task { @MainActor [weak self] in
                guard let self else { return }
                for line in chunk.split(whereSeparator: \.isNewline) {
                    self.appendLog("[\(label)] \(line)")
                }
            }
        }

        process.terminationHandler = { [weak self] proc in
            pipe.fileHandleForReading.readabilityHandler = nil
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.appendLog("[\(label)] exited with status \(proc.terminationStatus)")
                if self.managedProcesses[label] === proc {
                    self.managedProcesses.removeValue(forKey: label)
                    self.runningComponents = Array(self.managedProcesses.keys).sorted()
                    if self.managedProcesses.isEmpty && self.status != .stopped {
                        self.status = proc.terminationStatus == 0
                            ? .stopped
                            : .error("\(label) exited (\(proc.terminationStatus))")
                    }
                }
            }
        }

        appendLog("[SomaBar] Starting \(label): \(executable) \(args.joined(separator: " "))")
        try process.run()
        return process
    }

    private func spawnDetached(label: String, executable: String, args: [String]) throws -> Process {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        appendLog("[SomaBar] Launching \(label): \(executable) \(args.joined(separator: " "))")
        try process.run()
        return process
    }

    private func appendLog(_ line: String) {
        let stamp = Self.timeFormatter.string(from: Date())
        logs.append("\(stamp) \(line)")
        if logs.count > maxLogLines {
            logs.removeFirst(logs.count - maxLogLines)
        }
    }

    private static let timeFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        return f
    }()
}
