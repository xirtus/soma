import Foundation

public enum APIClientError: LocalizedError, Sendable {
    case invalidURL(String)
    case httpStatus(Int, String)
    case decodingFailed(String)
    case emptyReply

    public var errorDescription: String? {
        switch self {
        case .invalidURL(let url):
            return "Invalid URL: \(url)"
        case .httpStatus(let code, let body):
            let snippet = body.trimmingCharacters(in: .whitespacesAndNewlines)
            if snippet.isEmpty {
                return "HTTP \(code)"
            }
            return "HTTP \(code): \(snippet.prefix(160))"
        case .decodingFailed(let detail):
            return "Response decode failed: \(detail)"
        case .emptyReply:
            return "Empty completion reply"
        }
    }
}

public struct ModelInfo: Identifiable, Equatable, Sendable {
    public let id: String
}

/// Optional real telemetry extracted from health/status or chat completion JSON payloads.
/// Every field remains `nil` unless genuinely reported or directly measured.
public struct TelemetrySample: Equatable, Sendable {
    public var tokensPerSecond: Double?
    public var passProb: Double?
    public var epochId: String?
    public var budgetUsed: Int?
    public var budgetTotal: Int?
    public var vramUsedGB: Double?
    public var vramTotalGB: Double?
    public var model: String?

    public init(
        tokensPerSecond: Double? = nil,
        passProb: Double? = nil,
        epochId: String? = nil,
        budgetUsed: Int? = nil,
        budgetTotal: Int? = nil,
        vramUsedGB: Double? = nil,
        vramTotalGB: Double? = nil,
        model: String? = nil
    ) {
        self.tokensPerSecond = tokensPerSecond
        self.passProb = passProb
        self.epochId = epochId
        self.budgetUsed = budgetUsed
        self.budgetTotal = budgetTotal
        self.vramUsedGB = vramUsedGB
        self.vramTotalGB = vramTotalGB
        self.model = model
    }
}

public struct HealthProbeResult: Equatable, Sendable {
    public let state: HealthState
    public let models: [ModelInfo]
    public let telemetry: TelemetrySample

    public init(state: HealthState, models: [ModelInfo] = [], telemetry: TelemetrySample = TelemetrySample()) {
        self.state = state
        self.models = models
        self.telemetry = telemetry
    }
}

public struct ChatCompletionResult: Equatable, Sendable {
    public let text: String
    public let telemetry: TelemetrySample

    public init(text: String, telemetry: TelemetrySample = TelemetrySample()) {
        self.text = text
        self.telemetry = telemetry
    }
}

public actor APIClient {
    private let session: URLSession

    public init(timeoutSeconds: TimeInterval = 15) {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = timeoutSeconds
        config.timeoutIntervalForResource = max(timeoutSeconds * 4, 60)
        self.session = URLSession(configuration: config)
    }

    public func checkHealth(baseURL: String, preset: RigPreset, apiKeyEnvVar: String) async -> HealthState {
        await probeHealth(baseURL: baseURL, preset: preset, apiKeyEnvVar: apiKeyEnvVar).state
    }

    public func probeHealth(baseURL: String, preset: RigPreset, apiKeyEnvVar: String) async -> HealthProbeResult {
        let start = Date()
        let healthURL: URL?
        if preset == .ollama {
            let root = URLNormalizer.rootURL(fromBaseURL: baseURL)
            healthURL = URL(string: root + "/api/tags")
        } else {
            healthURL = URLNormalizer.endpointURL(baseURL: baseURL, path: "/health")
        }

        var healthOK = false
        var telemetry = TelemetrySample()

        if let healthURL {
            var req = URLRequest(url: healthURL)
            req.timeoutInterval = 4
            applyAuthHeader(to: &req, envVarName: apiKeyEnvVar)
            if let (data, response) = try? await session.data(for: req),
               let http = response as? HTTPURLResponse,
               (200..<300).contains(http.statusCode) {
                healthOK = true
                telemetry = Self.extractTelemetry(from: data)
            }
        }

        let models = (try? await fetchModels(baseURL: baseURL, apiKeyEnvVar: apiKeyEnvVar)) ?? []
        let modelsReachable = !models.isEmpty
        if telemetry.model == nil {
            telemetry.model = models.first?.id
        }
        let latencyMs = max(1, Int(Date().timeIntervalSince(start) * 1000))

        if healthOK || modelsReachable {
            return HealthProbeResult(
                state: .online(modelCount: models.count, latencyMs: latencyMs),
                models: models,
                telemetry: telemetry
            )
        }
        return HealthProbeResult(state: .offline("Unreachable"), models: [], telemetry: TelemetrySample())
    }

    public func fetchModels(baseURL: String, apiKeyEnvVar: String) async throws -> [ModelInfo] {
        guard let url = URLNormalizer.endpointURL(baseURL: baseURL, path: "/v1/models") else {
            throw APIClientError.invalidURL(baseURL)
        }
        var request = URLRequest(url: url)
        request.timeoutInterval = 5
        applyAuthHeader(to: &request, envVarName: apiKeyEnvVar)

        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw APIClientError.decodingFailed("Non-HTTP response")
        }
        guard (200..<300).contains(http.statusCode) else {
            throw APIClientError.httpStatus(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }

        struct ModelsEnvelope: Decodable {
            struct Entry: Decodable { let id: String }
            let data: [Entry]
        }
        let decoded = try JSONDecoder().decode(ModelsEnvelope.self, from: data)
        return decoded.data.map { ModelInfo(id: $0.id) }
    }

    public func sendChatCompletion(
        baseURL: String,
        model: String,
        messages: [ChatMessage],
        apiKeyEnvVar: String
    ) async throws -> String {
        let result = try await sendChatCompletionDetailed(
            baseURL: baseURL,
            model: model,
            messages: messages,
            apiKeyEnvVar: apiKeyEnvVar
        )
        return result.text
    }

    public func sendChatCompletionDetailed(
        baseURL: String,
        model: String,
        messages: [ChatMessage],
        apiKeyEnvVar: String
    ) async throws -> ChatCompletionResult {
        guard let url = URLNormalizer.endpointURL(baseURL: baseURL, path: "/v1/chat/completions") else {
            throw APIClientError.invalidURL(baseURL)
        }

        struct Payload: Encodable {
            struct Msg: Encodable {
                let role: String
                let content: String
            }
            let model: String
            let messages: [Msg]
            let stream: Bool
        }

        let resolvedModel = model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "default" : model
        let payload = Payload(
            model: resolvedModel,
            messages: messages.map { .init(role: $0.role.rawValue, content: $0.content) },
            stream: false
        )

        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 60
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        applyAuthHeader(to: &request, envVarName: apiKeyEnvVar)
        request.httpBody = try JSONEncoder().encode(payload)

        let startedAt = Date()
        let (data, response) = try await session.data(for: request)
        let elapsedSeconds = Date().timeIntervalSince(startedAt)

        guard let http = response as? HTTPURLResponse else {
            throw APIClientError.decodingFailed("Non-HTTP response")
        }
        guard (200..<300).contains(http.statusCode) else {
            throw APIClientError.httpStatus(http.statusCode, String(data: data, encoding: .utf8) ?? "")
        }

        struct CompletionEnvelope: Decodable {
            struct Choice: Decodable {
                struct Msg: Decodable { let content: String? }
                let message: Msg?
                let text: String?
            }
            struct Usage: Decodable {
                let completion_tokens: Int?
                let total_tokens: Int?
                let prompt_tokens: Int?
            }
            let model: String?
            let choices: [Choice]
            let usage: Usage?
        }

        let decoded: CompletionEnvelope
        do {
            decoded = try JSONDecoder().decode(CompletionEnvelope.self, from: data)
        } catch {
            throw APIClientError.decodingFailed(error.localizedDescription)
        }

        guard let text = decoded.choices.first?.message?.content ?? decoded.choices.first?.text,
              !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw APIClientError.emptyReply
        }

        var telemetry = Self.extractTelemetry(from: data)
        if telemetry.model == nil {
            telemetry.model = decoded.model
        }
        if telemetry.tokensPerSecond == nil {
            let completionTokens: Int? = decoded.usage?.completion_tokens ?? {
                guard let total = decoded.usage?.total_tokens, let prompt = decoded.usage?.prompt_tokens else { return nil }
                return max(0, total - prompt)
            }()
            telemetry.tokensPerSecond = TelemetryMath.tokensPerSecond(
                completionTokens: completionTokens,
                elapsedSeconds: elapsedSeconds
            )
        }

        return ChatCompletionResult(text: text, telemetry: telemetry)
    }

    /// Parses optional telemetry keys emitted by `soma-daemon`, `zebra`, or OpenAI-compatible servers.
    public static func extractTelemetry(from data: Data) -> TelemetrySample {
        guard let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return TelemetrySample()
        }

        // Check both top-level and nested `telemetry` / `soma` dictionaries.
        let nested = (obj["telemetry"] as? [String: Any]) ?? (obj["soma"] as? [String: Any]) ?? [:]
        func lookupDouble(_ keys: [String]) -> Double? {
            for dict in [nested, obj] {
                for key in keys {
                    if let n = dict[key] as? NSNumber {
                        let d = n.doubleValue
                        if d.isFinite { return d }
                    } else if let s = dict[key] as? String, let d = Double(s), d.isFinite {
                        return d
                    }
                }
            }
            return nil
        }

        func lookupInt(_ keys: [String]) -> Int? {
            for dict in [nested, obj] {
                for key in keys {
                    if let n = dict[key] as? NSNumber { return n.intValue }
                    if let s = dict[key] as? String, let i = Int(s) { return i }
                }
            }
            return nil
        }

        func lookupString(_ keys: [String]) -> String? {
            for dict in [nested, obj] {
                for key in keys {
                    if let s = dict[key] as? String, !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        return s
                    }
                }
            }
            return nil
        }

        var vramUsedGB = lookupDouble(["vram_used_gb", "vram_gb"])
        if vramUsedGB == nil, let usedBytes = lookupDouble(["vram_used_bytes", "memory_used_bytes"]) {
            vramUsedGB = usedBytes / 1_073_741_824.0
        }
        var vramTotalGB = lookupDouble(["vram_total_gb"])
        if vramTotalGB == nil, let totalBytes = lookupDouble(["vram_total_bytes", "memory_total_bytes"]) {
            vramTotalGB = totalBytes / 1_073_741_824.0
        }

        return TelemetrySample(
            tokensPerSecond: lookupDouble(["tokens_per_second", "tok_per_s", "tps"]),
            passProb: lookupDouble(["pass_prob", "critic_prob", "critic_score"]),
            epochId: lookupString(["epoch_id", "epoch"]),
            budgetUsed: lookupInt(["budget_used"]),
            budgetTotal: lookupInt(["budget_total", "budget_limit"]),
            vramUsedGB: vramUsedGB,
            vramTotalGB: vramTotalGB,
            model: lookupString(["model", "active_model"])
        )
    }

    private func applyAuthHeader(to request: inout URLRequest, envVarName: String) {
        let sanitized = URLNormalizer.sanitizeEnvVarName(envVarName)
        guard !sanitized.isEmpty,
              let token = ProcessInfo.processInfo.environment[sanitized]?.trimmingCharacters(in: .whitespacesAndNewlines),
              !token.isEmpty else {
            return
        }
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
    }
}
