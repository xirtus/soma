import XCTest
@testable import SomaBar

final class SomaBarTests: XCTestCase {
    func testURLNormalization() {
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("127.0.0.1:8080"), "http://127.0.0.1:8080/v1")
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("http://127.0.0.1:8080/"), "http://127.0.0.1:8080/v1")
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("http://127.0.0.1:8080/v1/"), "http://127.0.0.1:8080/v1")
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("https://gpu.example.com/v1/v1"), "https://gpu.example.com/v1")
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("https://gpu.example.com/v1/chat/completions"), "https://gpu.example.com/v1")
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("http://127.0.0.1:8088/health"), "http://127.0.0.1:8088/v1")
        XCTAssertEqual(URLNormalizer.normalizeBaseURL("   "), "http://127.0.0.1:8080/v1")
        XCTAssertEqual(URLNormalizer.rootURL(fromBaseURL: "http://127.0.0.1:8080/v1"), "http://127.0.0.1:8080")
        XCTAssertEqual(
            URLNormalizer.endpointURL(baseURL: "http://127.0.0.1:8080/v1", path: "/health")?.absoluteString,
            "http://127.0.0.1:8080/health"
        )
        XCTAssertEqual(
            URLNormalizer.endpointURL(baseURL: "http://127.0.0.1:8080", path: "/v1/models")?.absoluteString,
            "http://127.0.0.1:8080/v1/models"
        )
    }

    func testAllSixLocalesCompleteAndNonEmpty() {
        let supported = AppLanguage.supportedCodes
        XCTAssertEqual(supported, [.en, .es, .ja, .fr, .de, .zh])

        let baselineKeys = Set(Localization.en.allValues().keys)
        XCTAssertGreaterThanOrEqual(baselineKeys.count, 35)

        for lang in supported {
            let values = Localization.strings(for: lang).allValues()
            XCTAssertEqual(Set(values.keys), baselineKeys, "Key mismatch for \(lang.rawValue)")
            for (key, value) in values {
                XCTAssertFalse(
                    value.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                    "Empty translation for \(lang.rawValue).\(key)"
                )
            }
        }
    }

    func testLanguageAutoDetection() {
        XCTAssertEqual(AppLanguage.system.resolved(preferredLanguages: ["ja-JP", "en-US"]), .ja)
        XCTAssertEqual(AppLanguage.system.resolved(preferredLanguages: ["es-MX"]), .es)
        XCTAssertEqual(AppLanguage.system.resolved(preferredLanguages: ["fr-FR"]), .fr)
        XCTAssertEqual(AppLanguage.system.resolved(preferredLanguages: ["de-DE"]), .de)
        XCTAssertEqual(AppLanguage.system.resolved(preferredLanguages: ["zh-Hans-CN"]), .zh)
        XCTAssertEqual(AppLanguage.system.resolved(preferredLanguages: ["ko-KR"]), .en)
        XCTAssertEqual(AppLanguage.de.resolved(preferredLanguages: ["ja-JP"]), .de)
    }

    func testRigPresetDefaults() {
        XCTAssertEqual(RigPreset.localZebra.defaultBaseURL, "http://127.0.0.1:8080/v1")
        XCTAssertEqual(RigPreset.somaDaemon.defaultBaseURL, "http://127.0.0.1:8088/v1")
        XCTAssertEqual(RigPreset.ollama.defaultBaseURL, "http://127.0.0.1:11434/v1")
        XCTAssertTrue(RigPreset.localZebra.isLocalManaged)
        XCTAssertTrue(RigPreset.somaDaemon.isLocalManaged)
        XCTAssertFalse(RigPreset.remoteVLLM.isLocalManaged)
        XCTAssertFalse(RigPreset.ollama.isLocalManaged)
        XCTAssertFalse(RigPreset.custom.isLocalManaged)
        XCTAssertEqual(RigPreset.primaryBank, [.localZebra, .somaDaemon, .remoteVLLM, .ollama])
        XCTAssertEqual(RigPreset.localZebra.bankLabel, "M5")
    }

    func testEnvVarSanitizationAndConfigPersistence() {
        XCTAssertEqual(URLNormalizer.sanitizeEnvVarName("OPENAI_API_KEY"), "OPENAI_API_KEY")
        XCTAssertEqual(URLNormalizer.sanitizeEnvVarName("sk-raw-secret-123"), "")
        XCTAssertEqual(URLNormalizer.sanitizeEnvVarName("  "), "")

        let suiteName = "com.soma.somabar.tests.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let store = ConfigStore(defaults: defaults)
        var config = SomaBarConfig()
        config.language = .ja
        config.selectedPreset = .ollama
        config.apiKeyEnvVarName = "sk-should-not-persist"
        store.save(config)

        let loaded = store.load()
        XCTAssertEqual(loaded.language, .ja)
        XCTAssertEqual(loaded.selectedPreset, .ollama)
        XCTAssertEqual(loaded.apiKeyEnvVarName, "")
        XCTAssertEqual(loaded.effectiveBaseURL, "http://127.0.0.1:11434/v1")
        XCTAssertEqual(loaded.shortEndpointDisplay, "127.0.0.1:11434/v1")
        XCTAssertEqual(loaded.openAIBaseURLExport, "export OPENAI_BASE_URL=\"http://127.0.0.1:11434/v1\"")
    }

    func testGeistFontsAndThemeDefaults() {
        let count = SomaFont.registerIfNeeded()
        XCTAssertGreaterThanOrEqual(count, 0)
        XCTAssertEqual(SomaBarConfig().theme, .system)
        XCTAssertEqual(AppTheme.allCases, [.system, .dark, .light])
    }

    func testTelemetryRingBufferHonestDefaultsAndTokPerSecMath() {
        var ring = TelemetryRingBuffer(capacity: 3)
        XCTAssertTrue(ring.isEmpty)
        XCTAssertNil(ring.latest)
        XCTAssertEqual(ring.normalized(), [])

        // Honest `—` defaults when no live sample exists
        XCTAssertEqual(TelemetryMath.formatTokPerSec(nil), "—")
        XCTAssertEqual(TelemetryMath.formatHeroTokPerSec(nil, rigLabel: "M5"), "— · M5")
        XCTAssertEqual(TelemetryMath.formatPercent(nil), "—")
        XCTAssertEqual(TelemetryMath.formatVRAM(usedGB: nil), "—")
        XCTAssertEqual(TelemetryMath.formatBudget(nil), "—")
        XCTAssertNil(TelemetryMath.meterRatio(used: nil, total: 16.0))
        XCTAssertNil(TelemetryMath.meterRatio(used: 3.1, total: nil))
        XCTAssertNil(TelemetryMath.meterRatio(used: 3.1, total: 0))

        // tok/s calculation rejects invalid/zero inputs
        XCTAssertNil(TelemetryMath.tokensPerSecond(completionTokens: nil, elapsedSeconds: 2.0))
        XCTAssertNil(TelemetryMath.tokensPerSecond(completionTokens: 0, elapsedSeconds: 2.0))
        XCTAssertNil(TelemetryMath.tokensPerSecond(completionTokens: 60, elapsedSeconds: 0.0))
        let measured = TelemetryMath.tokensPerSecond(completionTokens: 120, elapsedSeconds: 2.0)
        XCTAssertEqual(measured ?? 0, 60.0, accuracy: 1e-6)
        XCTAssertEqual(TelemetryMath.formatTokPerSec(61.4), "61.4")
        XCTAssertEqual(TelemetryMath.formatHeroTokPerSec(61.4, rigLabel: "M5"), "61 tok/s · M5")
        XCTAssertEqual(TelemetryMath.formatPercent(0.94), "94%")
        XCTAssertEqual(TelemetryMath.formatVRAM(usedGB: 3.12), "3.1G")
        XCTAssertEqual(TelemetryMath.formatBudget(1540), "1.5k")
        XCTAssertEqual(TelemetryMath.formatEpoch("epoch_0002"), "Epoch 0002")
        XCTAssertEqual(TelemetryMath.formatEpoch("3"), "Epoch 0003")

        // Ring buffer caps capacity, ignores non-finite values, and normalizes cleanly
        ring.push(10)
        ring.push(Double.nan)
        ring.push(20)
        ring.push(30)
        ring.push(50)
        XCTAssertEqual(ring.samples, [20, 30, 50])
        XCTAssertEqual(ring.latest, 50)
        let norm = ring.normalized()
        XCTAssertEqual(norm.count, 3)
        XCTAssertEqual(norm[0], 0.0, accuracy: 1e-6)
        XCTAssertEqual(norm[1], 1.0 / 3.0, accuracy: 1e-6)
        XCTAssertEqual(norm[2], 1.0, accuracy: 1e-6)

        // Daemon JSON telemetry extraction
        let json = """
        {"epoch_id":"epoch_0004","pass_prob":0.91,"budget_used":420,"vram_used_bytes":3328599654,"vram_total_bytes":17179869184,"model":"Qwen3-1.7B"}
        """.data(using: .utf8)!
        let parsed = APIClient.extractTelemetry(from: json)
        XCTAssertEqual(parsed.epochId, "epoch_0004")
        XCTAssertEqual(parsed.passProb ?? 0, 0.91, accuracy: 1e-6)
        XCTAssertEqual(parsed.budgetUsed, 420)
        XCTAssertEqual(parsed.vramUsedGB ?? 0, 3.1, accuracy: 0.05)
        XCTAssertEqual(parsed.vramTotalGB ?? 0, 16.0, accuracy: 0.01)
        XCTAssertEqual(parsed.model, "Qwen3-1.7B")

        ring.clear()
        XCTAssertTrue(ring.isEmpty)
    }
}
