import Foundation

public enum AppTheme: String, CaseIterable, Codable, Identifiable, Sendable {
    case system = "system"
    case dark = "dark"
    case light = "light"

    public var id: String { rawValue }
}

public enum AppLanguage: String, CaseIterable, Codable, Identifiable, Sendable {
    case system = "system"
    case en = "en"
    case es = "es"
    case ja = "ja"
    case fr = "fr"
    case de = "de"
    case zh = "zh"

    public static let supportedCodes: [AppLanguage] = [.en, .es, .ja, .fr, .de, .zh]

    public var id: String { rawValue }

    public var badge: String {
        switch self {
        case .system: return "AUTO"
        case .en: return "EN"
        case .es: return "ES"
        case .ja: return "JA"
        case .fr: return "FR"
        case .de: return "DE"
        case .zh: return "ZH"
        }
    }

    public var displayName: String {
        switch self {
        case .system: return "System Auto"
        case .en: return "English"
        case .es: return "Español"
        case .ja: return "日本語"
        case .fr: return "Français"
        case .de: return "Deutsch"
        case .zh: return "中文"
        }
    }

    public func resolved(preferredLanguages: [String] = Locale.preferredLanguages) -> AppLanguage {
        if self != .system { return self }
        for tag in preferredLanguages {
            let prefix = tag.lowercased().split(separator: "-").first.map(String.init) ?? tag.lowercased()
            if let match = AppLanguage(rawValue: prefix), match != .system {
                return match
            }
        }
        return .en
    }
}

public enum RigPreset: String, CaseIterable, Codable, Identifiable, Sendable {
    case localZebra = "localZebra"
    case somaDaemon = "somaDaemon"
    case remoteVLLM = "remoteVLLM"
    case ollama = "ollama"
    case custom = "custom"

    public static let primaryBank: [RigPreset] = [.localZebra, .somaDaemon, .remoteVLLM, .ollama]

    public var id: String { rawValue }

    public var defaultBaseURL: String {
        switch self {
        case .localZebra: return "http://127.0.0.1:8080/v1"
        case .somaDaemon: return "http://127.0.0.1:8088/v1"
        case .remoteVLLM: return "https://your-a100-endpoint.example.com/v1"
        case .ollama: return "http://127.0.0.1:11434/v1"
        case .custom: return "http://127.0.0.1:8080/v1"
        }
    }

    public var defaultHealthURL: String {
        switch self {
        case .localZebra: return "http://127.0.0.1:8080/health"
        case .somaDaemon: return "http://127.0.0.1:8088/health"
        case .remoteVLLM: return "https://your-a100-endpoint.example.com/health"
        case .ollama: return "http://127.0.0.1:11434/api/tags"
        case .custom: return "http://127.0.0.1:8080/health"
        }
    }

    public var defaultModel: String {
        switch self {
        case .localZebra: return "default"
        case .somaDaemon: return "soma-daemon"
        case .remoteVLLM: return ""
        case .ollama: return "llama3.2"
        case .custom: return ""
        }
    }

    public var bankLabel: String {
        switch self {
        case .localZebra: return "M5"
        case .somaDaemon: return "Soma"
        case .remoteVLLM: return "A100"
        case .ollama: return "Ollama"
        case .custom: return "Custom"
        }
    }

    public var symbolName: String {
        switch self {
        case .localZebra: return "cpu.fill"
        case .somaDaemon: return "bolt.horizontal.circle.fill"
        case .remoteVLLM: return "cloud.fill"
        case .ollama: return "shippingbox.fill"
        case .custom: return "slider.horizontal.3"
        }
    }

    public var isLocalManaged: Bool {
        self == .localZebra || self == .somaDaemon
    }
}

public enum DaemonStatus: Equatable, Sendable {
    case stopped
    case starting
    case running
    case error(String)

    public var isActive: Bool {
        switch self {
        case .starting, .running: return true
        case .stopped, .error: return false
        }
    }
}

public enum HealthState: Equatable, Sendable {
    case unknown
    case checking
    case online(modelCount: Int, latencyMs: Int)
    case offline(String)
}

public struct ChatMessage: Identifiable, Equatable, Sendable {
    public enum Role: String, Sendable {
        case user
        case assistant
        case system
    }

    public let id: UUID
    public let role: Role
    public let content: String
    public let timestamp: Date

    public init(id: UUID = UUID(), role: Role, content: String, timestamp: Date = Date()) {
        self.id = id
        self.role = role
        self.content = content
        self.timestamp = timestamp
    }
}

/// Fixed-capacity rolling ring buffer for real measured telemetry samples.
/// Never seeds or synthesizes fake values.
public struct TelemetryRingBuffer: Equatable, Sendable {
    public let capacity: Int
    public private(set) var samples: [Double] = []

    public init(capacity: Int = 24) {
        self.capacity = max(1, capacity)
    }

    public mutating func push(_ value: Double) {
        guard value.isFinite else { return }
        samples.append(value)
        if samples.count > capacity {
            samples.removeFirst(samples.count - capacity)
        }
    }

    public mutating func clear() {
        samples.removeAll()
    }

    public var latest: Double? {
        samples.last
    }

    public var isEmpty: Bool {
        samples.isEmpty
    }

    /// Normalizes samples into `[0.0, 1.0]`. If an explicit range is omitted, auto-scales with subtle padding.
    public func normalized(minBound: Double? = nil, maxBound: Double? = nil) -> [Double] {
        guard !samples.isEmpty else { return [] }
        let lo = minBound ?? (samples.min() ?? 0)
        let hi = maxBound ?? (samples.max() ?? lo)
        let span = hi - lo
        if span <= 1e-9 {
            return Array(repeating: 0.5, count: samples.count)
        }
        return samples.map { max(0.0, min(1.0, ($0 - lo) / span)) }
    }
}

/// Honest formatting and calculation helpers for real telemetry readouts.
public enum TelemetryMath {
    public static func tokensPerSecond(completionTokens: Int?, elapsedSeconds: Double) -> Double? {
        guard let tokens = completionTokens, tokens > 0, elapsedSeconds.isFinite, elapsedSeconds > 0 else {
            return nil
        }
        return Double(tokens) / elapsedSeconds
    }

    public static func formatTokPerSec(_ value: Double?, decimals: Int = 1) -> String {
        guard let value, value.isFinite, value >= 0 else { return "—" }
        return String(format: "%.\(decimals)f", value)
    }

    public static func formatHeroTokPerSec(_ value: Double?, rigLabel: String) -> String {
        guard let value, value.isFinite, value >= 0 else {
            return "— · \(rigLabel)"
        }
        let rounded = Int(value.rounded())
        return "\(rounded) tok/s · \(rigLabel)"
    }

    public static func formatPercent(_ probability: Double?) -> String {
        guard let probability, probability.isFinite else { return "—" }
        let clamped = max(0.0, min(1.0, probability))
        return "\(Int((clamped * 100.0).rounded()))%"
    }

    public static func formatVRAM(usedGB: Double?) -> String {
        guard let usedGB, usedGB.isFinite, usedGB >= 0 else { return "—" }
        return String(format: "%.1fG", usedGB)
    }

    public static func formatBudget(_ used: Int?) -> String {
        guard let used, used >= 0 else { return "—" }
        if used >= 1_000_000 {
            return String(format: "%.1fM", Double(used) / 1_000_000.0)
        }
        if used >= 1_000 {
            return String(format: "%.1fk", Double(used) / 1_000.0)
        }
        return "\(used)"
    }

    public static func meterRatio(used: Double?, total: Double?) -> Double? {
        guard let used, let total, used.isFinite, total.isFinite, total > 0, used >= 0 else {
            return nil
        }
        return max(0.0, min(1.0, used / total))
    }

    public static func formatEpoch(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }
        if trimmed.lowercased().hasPrefix("epoch_") {
            let suffix = trimmed.dropFirst("epoch_".count)
            return "Epoch \(suffix)"
        }
        if trimmed.lowercased().hasPrefix("epoch ") {
            return trimmed
        }
        if let num = Int(trimmed) {
            return String(format: "Epoch %04d", num)
        }
        return "Epoch \(trimmed)"
    }
}

public struct SomaBarConfig: Codable, Equatable, Sendable {
    public var language: AppLanguage
    public var theme: AppTheme
    public var selectedPreset: RigPreset
    public var customBaseURL: String
    public var remoteVLLMBaseURL: String
    public var modelOverride: String
    /// Environment variable name holding an optional Bearer API key (never the raw secret).
    public var apiKeyEnvVarName: String
    public var launchZebraWithRig: Bool
    public var launchDaemonWithRig: Bool
    public var zebraModelArg: String
    public var zebraPort: Int
    public var daemonBundlePath: String
    public var daemonBindAddress: String
    public var zebraBinaryOverride: String
    public var daemonBinaryOverride: String
    public var fnordsBinaryOverride: String
    public var vegavisBinaryOverride: String
    public var recipesDir: String

    public init(
        language: AppLanguage = .system,
        theme: AppTheme = .system,
        selectedPreset: RigPreset = .localZebra,
        customBaseURL: String = "http://127.0.0.1:8080/v1",
        remoteVLLMBaseURL: String = "https://your-a100-endpoint.example.com/v1",
        modelOverride: String = "",
        apiKeyEnvVarName: String = "OPENAI_API_KEY",
        launchZebraWithRig: Bool = true,
        launchDaemonWithRig: Bool = true,
        zebraModelArg: String = "",
        zebraPort: Int = 8080,
        daemonBundlePath: String = "~/.soma",
        daemonBindAddress: String = "127.0.0.1:8088",
        zebraBinaryOverride: String = "",
        daemonBinaryOverride: String = "",
        fnordsBinaryOverride: String = "",
        vegavisBinaryOverride: String = "",
        recipesDir: String = ""
    ) {
        self.language = language
        self.theme = theme
        self.selectedPreset = selectedPreset
        self.customBaseURL = customBaseURL
        self.remoteVLLMBaseURL = remoteVLLMBaseURL
        self.modelOverride = modelOverride
        self.apiKeyEnvVarName = apiKeyEnvVarName
        self.launchZebraWithRig = launchZebraWithRig
        self.launchDaemonWithRig = launchDaemonWithRig
        self.zebraModelArg = zebraModelArg
        self.zebraPort = zebraPort
        self.daemonBundlePath = daemonBundlePath
        self.daemonBindAddress = daemonBindAddress
        self.zebraBinaryOverride = zebraBinaryOverride
        self.daemonBinaryOverride = daemonBinaryOverride
        self.fnordsBinaryOverride = fnordsBinaryOverride
        self.vegavisBinaryOverride = vegavisBinaryOverride
        self.recipesDir = recipesDir
    }

    public var effectiveBaseURL: String {
        let raw: String
        switch selectedPreset {
        case .localZebra:
            raw = "http://127.0.0.1:\(zebraPort)/v1"
        case .somaDaemon:
            raw = "http://\(daemonBindAddress)/v1"
        case .remoteVLLM:
            raw = remoteVLLMBaseURL.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? RigPreset.remoteVLLM.defaultBaseURL
                : remoteVLLMBaseURL
        case .ollama:
            raw = RigPreset.ollama.defaultBaseURL
        case .custom:
            raw = customBaseURL
        }
        return URLNormalizer.normalizeBaseURL(raw)
    }

    /// Compact host:port/v1 display string for the diegetic `API OUT` readout.
    public var shortEndpointDisplay: String {
        var value = effectiveBaseURL
        if value.lowercased().hasPrefix("http://") {
            value = String(value.dropFirst("http://".count))
        } else if value.lowercased().hasPrefix("https://") {
            value = String(value.dropFirst("https://".count))
        }
        return value
    }

    public var effectiveModel: String {
        let trimmed = modelOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? selectedPreset.defaultModel : trimmed
    }

    public var openAIBaseURLExport: String {
        "export OPENAI_BASE_URL=\"\(effectiveBaseURL)\""
    }
}

public enum URLNormalizer {
    /// Trims whitespace, ensures an `http://` or `https://` scheme, strips trailing slashes,
    /// and ensures a single `/v1` suffix for OpenAI-compatible endpoints.
    public static func normalizeBaseURL(_ raw: String) -> String {
        var value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.isEmpty {
            return RigPreset.localZebra.defaultBaseURL
        }
        if !value.lowercased().hasPrefix("http://") && !value.lowercased().hasPrefix("https://") {
            value = "http://\(value)"
        }
        while value.hasSuffix("/") {
            value.removeLast()
        }
        // Remove duplicate /v1 suffixes if pasted twice.
        while value.lowercased().hasSuffix("/v1/v1") {
            value = String(value.dropLast(3))
        }
        if value.lowercased().hasSuffix("/health") {
            value = String(value.dropLast("/health".count))
        }
        if value.lowercased().hasSuffix("/chat/completions") {
            value = String(value.dropLast("/chat/completions".count))
        }
        if value.lowercased().hasSuffix("/models") {
            value = String(value.dropLast("/models".count))
        }
        while value.hasSuffix("/") {
            value.removeLast()
        }
        if !value.lowercased().hasSuffix("/v1") {
            value += "/v1"
        }
        return value
    }

    /// Derives the root origin + base path without `/v1`, useful for `/health`.
    public static func rootURL(fromBaseURL raw: String) -> String {
        var normalized = normalizeBaseURL(raw)
        if normalized.lowercased().hasSuffix("/v1") {
            normalized = String(normalized.dropLast(3))
        }
        return normalized
    }

    public static func endpointURL(baseURL: String, path: String) -> URL? {
        let base = normalizeBaseURL(baseURL)
        let cleanPath = path.hasPrefix("/") ? path : "/\(path)"
        if cleanPath == "/health" {
            return URL(string: rootURL(fromBaseURL: base) + "/health")
        }
        if cleanPath.hasPrefix("/v1/") {
            let suffix = String(cleanPath.dropFirst(3))
            return URL(string: base + suffix)
        }
        return URL(string: base + cleanPath)
    }

    /// Returns a validated environment variable name (never a raw secret value).
    public static func sanitizeEnvVarName(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "_"))
        guard trimmed.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
            return ""
        }
        return trimmed
    }
}

public final class ConfigStore {
    public static let storageKey = "com.soma.somabar.config.v1"

    private let defaults: UserDefaults

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    public func load() -> SomaBarConfig {
        guard let data = defaults.data(forKey: Self.storageKey),
              let decoded = try? JSONDecoder().decode(SomaBarConfig.self, from: data) else {
            return SomaBarConfig()
        }
        var sanitized = decoded
        sanitized.apiKeyEnvVarName = URLNormalizer.sanitizeEnvVarName(sanitized.apiKeyEnvVarName)
        return sanitized
    }

    public func save(_ config: SomaBarConfig) {
        var sanitized = config
        sanitized.apiKeyEnvVarName = URLNormalizer.sanitizeEnvVarName(sanitized.apiKeyEnvVarName)
        if let data = try? JSONEncoder().encode(sanitized) {
            defaults.set(data, forKey: Self.storageKey)
        }
    }
}
