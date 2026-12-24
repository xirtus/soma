import AppKit
import SwiftUI

@MainActor
public final class AppState: ObservableObject {
    @Published public var config: SomaBarConfig {
        didSet {
            store.save(config)
            processManager.refreshBinaries(config: config)
        }
    }
    @Published public var health: HealthState = .unknown
    @Published public var availableModels: [String] = []
    @Published public var chatMessages: [ChatMessage] = []
    @Published public var draftPrompt: String = ""
    @Published public var isSendingChat: Bool = false
    @Published public var chatError: String?

    // Real rolling telemetry — stays empty (`—`) until measured or reported by the active server.
    @Published public var tokPerSecBuffer = TelemetryRingBuffer(capacity: 20)
    @Published public var criticProbBuffer = TelemetryRingBuffer(capacity: 20)
    @Published public var activeEpochId: String?
    @Published public var activeModelName: String?
    @Published public var vramUsedGB: Double?
    @Published public var vramTotalGB: Double?
    @Published public var budgetUsed: Int?
    @Published public var budgetTotal: Int?

    public let processManager: ProcessManager
    private let apiClient: APIClient
    private let store: ConfigStore

    public init(store: ConfigStore = ConfigStore(), processManager: ProcessManager? = nil, apiClient: APIClient = APIClient()) {
        self.store = store
        let loaded = store.load()
        self.config = loaded
        self.processManager = processManager ?? ProcessManager()
        self.apiClient = apiClient
        self.processManager.refreshBinaries(config: loaded)
    }

    public var strings: LocalizedStrings {
        Localization.strings(for: config.language)
    }

    public var effectiveLanguageBadge: String {
        config.language.resolved().badge
    }

    public var preferredColorScheme: ColorScheme? {
        switch config.theme {
        case .system: return nil
        case .dark: return .dark
        case .light: return .light
        }
    }

    public func refreshHealth() {
        health = .checking
        let baseURL = config.effectiveBaseURL
        let preset = config.selectedPreset
        let envVar = config.apiKeyEnvVarName
        Task {
            let result = await apiClient.probeHealth(baseURL: baseURL, preset: preset, apiKeyEnvVar: envVar)
            self.health = result.state
            if !result.models.isEmpty {
                self.availableModels = result.models.map(\.id)
            }
            self.ingestTelemetry(result.telemetry)
        }
    }

    public func resetTelemetry() {
        tokPerSecBuffer.clear()
        criticProbBuffer.clear()
        activeEpochId = nil
        activeModelName = nil
        vramUsedGB = nil
        vramTotalGB = nil
        budgetUsed = nil
        budgetTotal = nil
    }

    public func ingestTelemetry(_ sample: TelemetrySample) {
        if let tps = sample.tokensPerSecond, tps.isFinite, tps >= 0 {
            tokPerSecBuffer.push(tps)
        }
        if let pass = sample.passProb, pass.isFinite {
            criticProbBuffer.push(max(0.0, min(1.0, pass)))
        }
        if let epoch = sample.epochId, !epoch.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            activeEpochId = epoch
        }
        if let model = sample.model, !model.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            activeModelName = model
        }
        if let used = sample.vramUsedGB {
            vramUsedGB = used
        }
        if let total = sample.vramTotalGB {
            vramTotalGB = total
        }
        if let bUsed = sample.budgetUsed {
            budgetUsed = bUsed
        }
        if let bTotal = sample.budgetTotal {
            budgetTotal = bTotal
        }
    }

    public func toggleLocalRig() {
        if processManager.status.isActive {
            processManager.stopLocalRig()
            health = .offline("Stopped")
        } else {
            processManager.startLocalRig(config: config)
            Task {
                try? await Task.sleep(nanoseconds: 900_000_000)
                refreshHealth()
            }
        }
    }

    public func sendChat() {
        let prompt = draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty, !isSendingChat else { return }

        chatError = nil
        draftPrompt = ""
        chatMessages.append(ChatMessage(role: .user, content: prompt))
        isSendingChat = true

        let baseURL = config.effectiveBaseURL
        let model = config.effectiveModel.isEmpty ? (availableModels.first ?? "default") : config.effectiveModel
        let envVar = config.apiKeyEnvVarName
        let snapshot = chatMessages

        Task {
            do {
                let result = try await apiClient.sendChatCompletionDetailed(
                    baseURL: baseURL,
                    model: model,
                    messages: snapshot,
                    apiKeyEnvVar: envVar
                )
                self.chatMessages.append(ChatMessage(role: .assistant, content: result.text))
                self.ingestTelemetry(result.telemetry)
            } catch {
                self.chatError = error.localizedDescription
            }
            self.isSendingChat = false
        }
    }

    public func clearChat() {
        chatMessages.removeAll()
        chatError = nil
    }

    public func copyToPasteboard(_ text: String) {
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
    }
}

public struct MenuBarView: View {
    @ObservedObject var state: AppState
    @ObservedObject var processManager: ProcessManager
    var openSettingsAction: () -> Void

    @State private var didCopyEndpoint = false
    @State private var didCopyReply = false
    @State private var isHoveringReply = false

    public init(state: AppState, openSettingsAction: @escaping () -> Void) {
        self.state = state
        self.processManager = state.processManager
        self.openSettingsAction = openSettingsAction
    }

    private var s: LocalizedStrings { state.strings }

    public var body: some View {
        VStack(spacing: 12) {
            topHeader
            Rectangle()
                .fill(SomaPalette.divider)
                .frame(height: 0.75)
                .padding(.horizontal, -14)

            heroDiegeticBay
            telemetryStrip
            rigBankBar
            apiOutModule
            quickChatSlot

            footerBar
        }
        .padding(.horizontal, 14)
        .padding(.top, 12)
        .padding(.bottom, 12)
        .frame(width: 352)
        .liquidGlassPanel(cornerRadius: 18, glowColor: statusDotColor)
        .preferredColorScheme(state.preferredColorScheme)
        .onAppear {
            state.refreshHealth()
        }
    }

    // MARK: - 1. Minimal Top Header

    private var topHeader: some View {
        HStack(spacing: 8) {
            ZStack {
                if powerMode != .offline {
                    Circle()
                        .fill(statusDotColor.opacity(0.35))
                        .frame(width: 14, height: 14)
                        .blur(radius: 3)
                }
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 8.5, height: 8.5)
                    .overlay(
                        Circle()
                            .strokeBorder(Color.white.opacity(powerMode == .offline ? 0.14 : 0.42), lineWidth: 0.5)
                    )
            }
            .frame(width: 14, height: 14)

            Text(s.brandShort)
                .font(SomaFont.sans(15.5, weight: .semibold))
                .tracking(-0.2)
                .foregroundColor(SomaPalette.inkPrimary)

            Spacer()

            // Expand -> launches vegavis-desktop
            Button {
                _ = processManager.launchVegavis(config: state.config)
            } label: {
                Image(systemName: "arrow.up.left.and.arrow.down.right")
                    .font(.system(size: 13.5, weight: .regular))
                    .foregroundColor(
                        processManager.binaries.vegavisDesktop != nil
                            ? SomaPalette.inkSecondary
                            : SomaPalette.inkMuted.opacity(0.55)
                    )
                    .frame(width: 24, height: 24)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .disabled(processManager.binaries.vegavisDesktop == nil)
            .help(processManager.binaries.vegavisDesktop ?? s.binaryNotFound)

            // Gear -> opens hidden-titlebar Settings (context menu offers Quick Quit / Custom / Language)
            Button {
                openSettingsAction()
            } label: {
                Image(systemName: "gearshape")
                    .font(.system(size: 14.5, weight: .regular))
                    .foregroundColor(SomaPalette.inkSecondary)
                    .frame(width: 24, height: 24)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(s.settings)
            .contextMenu {
                Button(s.settings) { openSettingsAction() }
                Button(s.refreshHealth) { state.refreshHealth() }
                Divider()
                Menu(s.rigPreset) {
                    ForEach(RigPreset.allCases) { preset in
                        Button {
                            selectPreset(preset)
                        } label: {
                            HStack {
                                Text(s.presetLabel(preset))
                                if state.config.selectedPreset == preset {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                }
                Menu(s.language) {
                    ForEach(AppLanguage.allCases) { lang in
                        Button {
                            state.config.language = lang
                        } label: {
                            HStack {
                                Text(lang.displayName)
                                if state.config.language == lang {
                                    Image(systemName: "checkmark")
                                }
                            }
                        }
                    }
                }
                Divider()
                Button(s.quit) {
                    processManager.terminateAll()
                    NSApp.terminate(nil)
                }
            }
        }
        .contextMenu {
            Button(s.refreshHealth) { state.refreshHealth() }
            Button(s.settings) { openSettingsAction() }
            Divider()
            Button(s.quit) {
                processManager.terminateAll()
                NSApp.terminate(nil)
            }
        }
    }

    // MARK: - 2. Hero Diegetic Bay (Spine Orb + Power Pill)

    private var heroDiegeticBay: some View {
        HStack(spacing: 10) {
            SpineOrbView(mode: powerMode)
                .frame(width: 156, height: 112)
                .frame(maxWidth: .infinity, alignment: .center)

            VStack(alignment: .center, spacing: 10) {
                LivePowerPill(mode: powerMode, label: powerPillLabel) {
                    if state.config.selectedPreset.isLocalManaged {
                        state.toggleLocalRig()
                    } else {
                        state.refreshHealth()
                    }
                }

                Text(heroReadoutText)
                    .font(SomaFont.sans(12, weight: .medium))
                    .foregroundColor(SomaPalette.inkSecondary)
                    .monospacedDigit()
                    .lineLimit(1)
            }
            .frame(width: 132)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 12)
        .frame(height: 136)
        .diegeticModule(cornerRadius: 13)
        .overlay(alignment: .bottomLeading) {
            if case .error(let msg) = processManager.status {
                Text(msg)
                    .font(SomaFont.sans(9.5, weight: .medium))
                    .foregroundColor(SomaPalette.amberWarm)
                    .lineLimit(1)
                    .padding(.horizontal, 12)
                    .padding(.bottom, 6)
            }
        }
    }

    // MARK: - 3. 3-Tile Micro Telemetry Strip

    private var telemetryStrip: some View {
        HStack(spacing: 0) {
            MicroScopeTile(
                title: s.metricTokPerSec,
                valueText: TelemetryMath.formatTokPerSec(state.tokPerSecBuffer.latest),
                accent: SomaPalette.cyan,
                samples: state.tokPerSecBuffer.normalized()
            )
            .padding(.horizontal, 11)
            .padding(.vertical, 10)

            telemetryDivider

            MicroScopeTile(
                title: s.metricCritic,
                valueText: TelemetryMath.formatPercent(state.criticProbBuffer.latest),
                accent: SomaPalette.mint,
                samples: state.criticProbBuffer.normalized(minBound: 0.0, maxBound: 1.0)
            )
            .padding(.horizontal, 11)
            .padding(.vertical, 10)

            telemetryDivider

            SegmentedMeterTile(
                title: meterTileTitle,
                valueText: meterTileValue,
                ratio: meterTileRatio,
                accent: SomaPalette.amber,
                segmentCount: 10
            )
            .padding(.horizontal, 11)
            .padding(.vertical, 10)
        }
        .diegeticModule(cornerRadius: 13)
    }

    private var telemetryDivider: some View {
        Rectangle()
            .fill(SomaPalette.divider)
            .frame(width: 0.75)
            .padding(.vertical, 10)
    }

    // MARK: - 4. 4-Segment Rig Bank Bar

    private var rigBankBar: some View {
        HStack(spacing: 0) {
            ForEach(Array(RigPreset.primaryBank.enumerated()), id: \.element.id) { index, preset in
                let isSelected = state.config.selectedPreset == preset

                Button {
                    selectPreset(preset)
                } label: {
                    Text(preset.bankLabel)
                        .font(SomaFont.sans(12.5, weight: isSelected ? .semibold : .medium))
                        .foregroundColor(isSelected ? SomaPalette.inkPrimary : SomaPalette.inkSecondary)
                        .lineLimit(1)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background {
                            if isSelected {
                                RoundedRectangle(cornerRadius: 9, style: .continuous)
                                    .fill(
                                        LinearGradient(
                                            colors: [
                                                SomaPalette.amber.opacity(0.24),
                                                SomaPalette.amber.opacity(0.08)
                                            ],
                                            startPoint: .top,
                                            endPoint: .bottom
                                        )
                                    )
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 9, style: .continuous)
                                            .strokeBorder(
                                                LinearGradient(
                                                    colors: [SomaPalette.amberWarm, SomaPalette.amberCopper],
                                                    startPoint: .top,
                                                    endPoint: .bottom
                                                ),
                                                lineWidth: 1.35
                                            )
                                    )
                                    .shadow(color: SomaPalette.amber.opacity(0.45), radius: 7, x: 0, y: 0)
                            }
                        }
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help(s.presetLabel(preset))

                if index < RigPreset.primaryBank.count - 1 {
                    let nextPreset = RigPreset.primaryBank[index + 1]
                    Rectangle()
                        .fill(isSelected || state.config.selectedPreset == nextPreset ? Color.clear : SomaPalette.divider)
                        .frame(width: 0.75)
                        .padding(.vertical, 8)
                }
            }
        }
        .frame(height: 36)
        .padding(2)
        .diegeticModule(cornerRadius: 11)
        .contextMenu {
            ForEach(RigPreset.allCases) { preset in
                Button {
                    selectPreset(preset)
                } label: {
                    HStack {
                        Text(s.presetLabel(preset))
                        if state.config.selectedPreset == preset {
                            Image(systemName: "checkmark")
                        }
                    }
                }
            }
        }
    }

    // MARK: - 5. Recessed `API OUT` Output Module

    private var apiOutModule: some View {
        HStack(spacing: 11) {
            ZStack {
                Circle()
                    .fill(Color.black.opacity(0.38))
                    .frame(width: 24, height: 24)
                    .overlay(
                        Circle()
                            .strokeBorder(SomaPalette.innerHairline, lineWidth: 0.6)
                    )
                if powerMode != .offline {
                    Circle()
                        .fill(statusDotColor.opacity(0.35))
                        .frame(width: 14, height: 14)
                        .blur(radius: 3)
                }
                Circle()
                    .fill(statusDotColor)
                    .frame(width: 8.5, height: 8.5)
            }
            .frame(width: 24, height: 24)

            VStack(alignment: .leading, spacing: 2) {
                Text(s.apiOut)
                    .font(SomaFont.sans(10, weight: .semibold))
                    .tracking(0.8)
                    .foregroundColor(SomaPalette.inkMuted)
                Text(state.config.shortEndpointDisplay)
                    .font(SomaFont.mono(13.5, weight: .medium))
                    .foregroundColor(SomaPalette.inkPrimary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
            }

            Spacer(minLength: 4)

            Button {
                state.copyToPasteboard(state.config.effectiveBaseURL)
                flashEndpointCopied()
            } label: {
                Image(systemName: didCopyEndpoint ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 13.5, weight: didCopyEndpoint ? .semibold : .regular))
                    .foregroundColor(didCopyEndpoint ? SomaPalette.mint : SomaPalette.inkSecondary)
                    .frame(width: 26, height: 26)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(didCopyEndpoint ? s.copied : s.copyURL)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .diegeticModule(cornerRadius: 12)
        .contextMenu {
            Button(s.copyURL) {
                state.copyToPasteboard(state.config.effectiveBaseURL)
                flashEndpointCopied()
            }
            Button(s.copyExport) {
                state.copyToPasteboard(state.config.openAIBaseURLExport)
                flashEndpointCopied()
            }
        }
    }

    // MARK: - 6. Compact Quick Chat Slot

    private var quickChatSlot: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 7) {
                Circle()
                    .fill(statusLineDotColor)
                    .frame(width: 6.5, height: 6.5)

                Text(chatStatusLine)
                    .font(SomaFont.sans(12, weight: .medium))
                    .foregroundColor(state.chatError != nil ? SomaPalette.amberWarm : SomaPalette.inkSecondary)
                    .lineLimit(isHoveringReply && latestAssistantReply != nil ? 4 : 1)
                    .truncationMode(.tail)
                    .frame(maxWidth: .infinity, alignment: .leading)

                if let reply = latestAssistantReply, isHoveringReply {
                    Button {
                        state.copyToPasteboard(reply)
                        flashReplyCopied()
                    } label: {
                        Image(systemName: didCopyReply ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 10.5, weight: .medium))
                            .foregroundColor(didCopyReply ? SomaPalette.mint : SomaPalette.inkSecondary)
                    }
                    .buttonStyle(.plain)
                    .help(s.copyReply)
                }
            }
            .onHover { hovering in
                withAnimation(.easeInOut(duration: 0.14)) {
                    isHoveringReply = hovering
                }
            }
            .contextMenu {
                if let reply = latestAssistantReply {
                    Button(s.copyReply) {
                        state.copyToPasteboard(reply)
                        flashReplyCopied()
                    }
                }
                if !state.chatMessages.isEmpty {
                    Button(s.clear) { state.clearChat() }
                }
            }

            HStack(spacing: 8) {
                TextField("", text: $state.draftPrompt, prompt: Text(s.chatPlaceholder).foregroundColor(SomaPalette.inkMuted))
                    .textFieldStyle(.plain)
                    .font(SomaFont.sans(12.5, weight: .medium))
                    .foregroundColor(SomaPalette.inkPrimary)
                    .onSubmit {
                        state.sendChat()
                    }

                Button {
                    state.sendChat()
                } label: {
                    Group {
                        if state.isSendingChat {
                            ProgressView()
                                .controlSize(.mini)
                                .tint(SomaPalette.cyan)
                        } else {
                            Image(systemName: "paperplane.fill")
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundColor(canSendPrompt ? SomaPalette.cyan : SomaPalette.cyan.opacity(0.45))
                                .shadow(color: canSendPrompt ? SomaPalette.cyan.opacity(0.55) : .clear, radius: 5, x: 0, y: 0)
                        }
                    }
                    .frame(width: 22, height: 22)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!canSendPrompt || state.isSendingChat)
                .help(s.send)
            }
            .padding(.horizontal, 11)
            .padding(.vertical, 8)
            .background(
                RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                    .fill(SomaPalette.recessFill)
                    .overlay(
                        RoundedRectangle(cornerRadius: 8.5, style: .continuous)
                            .strokeBorder(SomaPalette.innerHairline, lineWidth: 0.7)
                    )
            )
        }
        .padding(11)
        .diegeticModule(cornerRadius: 12)
    }

    // MARK: - 7. Minimal Bottom Footer

    private var footerBar: some View {
        HStack(spacing: 10) {
            Button {
                state.refreshHealth()
            } label: {
                HStack(spacing: 5) {
                    Text(footerEpochText)
                        .font(SomaFont.sans(11.5, weight: .medium))
                        .foregroundColor(SomaPalette.inkSecondary)
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 10.5, weight: .medium))
                        .foregroundColor(SomaPalette.inkMuted)
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 5)
                .background(
                    Capsule()
                        .fill(Color(red: 28 / 255, green: 36 / 255, blue: 48 / 255, opacity: 0.52))
                        .overlay(
                            Capsule()
                                .strokeBorder(SomaPalette.innerHairline, lineWidth: 0.7)
                        )
                )
            }
            .buttonStyle(.plain)
            .help(s.refreshHealth)

            Spacer()

            Button {
                _ = processManager.launchFnordsUI(config: state.config)
            } label: {
                Text(s.footerFnords)
                    .font(SomaFont.sans(12, weight: .medium))
                    .foregroundColor(
                        processManager.binaries.fnords != nil
                            ? SomaPalette.inkSecondary
                            : SomaPalette.inkMuted.opacity(0.6)
                    )
            }
            .buttonStyle(.plain)
            .disabled(processManager.binaries.fnords == nil)
            .help(processManager.binaries.fnords ?? s.binaryNotFound)

            Button {
                _ = processManager.launchVegavis(config: state.config)
            } label: {
                HStack(spacing: 3) {
                    Text(s.footerStudio)
                    Image(systemName: "arrow.up.right")
                        .font(.system(size: 10, weight: .medium))
                }
                .font(SomaFont.sans(12, weight: .medium))
                .foregroundColor(
                    processManager.binaries.vegavisDesktop != nil
                        ? SomaPalette.inkSecondary
                        : SomaPalette.inkMuted.opacity(0.6)
                )
            }
            .buttonStyle(.plain)
            .disabled(processManager.binaries.vegavisDesktop == nil)
            .help(processManager.binaries.vegavisDesktop ?? s.binaryNotFound)
        }
        .padding(.top, 1)
    }

    // MARK: - Derived State Helpers

    private var powerMode: OrbPowerMode {
        if case .online = state.health { return .live }
        if processManager.status == .running { return .live }
        if processManager.status == .starting || state.health == .checking { return .warm }
        return .offline
    }

    private var powerPillLabel: String {
        switch powerMode {
        case .live: return s.powerLive
        case .warm: return s.powerWarm
        case .offline: return s.powerOff
        }
    }

    private var statusDotColor: Color {
        switch powerMode {
        case .live: return SomaPalette.mint
        case .warm: return SomaPalette.amberWarm
        case .offline:
            if case .error = processManager.status { return Color(red: 248 / 255, green: 113 / 255, blue: 113 / 255) }
            return SomaPalette.inkMuted
        }
    }

    private var heroReadoutText: String {
        TelemetryMath.formatHeroTokPerSec(
            state.tokPerSecBuffer.latest,
            rigLabel: state.config.selectedPreset.bankLabel
        )
    }

    private var meterTileTitle: String {
        if state.vramUsedGB == nil, state.budgetUsed != nil {
            return s.metricBudget
        }
        return s.metricVRAM
    }

    private var meterTileValue: String {
        if let vram = state.vramUsedGB {
            return TelemetryMath.formatVRAM(usedGB: vram)
        }
        if let budget = state.budgetUsed {
            return TelemetryMath.formatBudget(budget)
        }
        return "—"
    }

    private var meterTileRatio: Double? {
        if let used = state.vramUsedGB, let total = state.vramTotalGB {
            return TelemetryMath.meterRatio(used: used, total: total)
        }
        if let bUsed = state.budgetUsed, let bTotal = state.budgetTotal {
            return TelemetryMath.meterRatio(used: Double(bUsed), total: Double(bTotal))
        }
        return nil
    }

    private var footerEpochText: String {
        TelemetryMath.formatEpoch(state.activeEpochId) ?? s.bundleLabel
    }

    private var latestAssistantReply: String? {
        state.chatMessages.last(where: { $0.role == .assistant })?.content
    }

    private var statusLineDotColor: Color {
        if state.chatError != nil { return SomaPalette.amberWarm }
        if latestAssistantReply != nil { return SomaPalette.cyan }
        if powerMode == .live { return SomaPalette.inkSecondary }
        return SomaPalette.inkMuted
    }

    private var chatStatusLine: String {
        if let err = state.chatError {
            return err
        }
        if let reply = latestAssistantReply {
            return reply.replacingOccurrences(of: "\n", with: " ")
        }
        switch state.health {
        case .online:
            let modelName = state.activeModelName
                ?? state.availableModels.first
                ?? (state.config.effectiveModel.isEmpty ? nil : state.config.effectiveModel)
            let epochText = TelemetryMath.formatEpoch(state.activeEpochId)
            if let modelName, let epochText {
                return "\(s.readyOnPrefix) \(modelName) · \(epochText)"
            }
            if let modelName {
                return "\(s.readyOnPrefix) \(modelName)"
            }
            if let epochText {
                return "\(s.healthOnline) · \(epochText)"
            }
            return "\(s.healthOnline) · \(state.config.selectedPreset.bankLabel)"
        case .checking:
            return s.healthChecking
        case .offline:
            return "\(s.healthOffline) · \(state.config.shortEndpointDisplay)"
        case .unknown:
            return "\(s.presetLabel(state.config.selectedPreset)) · \(state.config.shortEndpointDisplay)"
        }
    }

    private var canSendPrompt: Bool {
        !state.draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private func selectPreset(_ preset: RigPreset) {
        withAnimation(.easeInOut(duration: 0.16)) {
            state.config.selectedPreset = preset
            state.resetTelemetry()
        }
        state.refreshHealth()
    }

    private func flashEndpointCopied() {
        withAnimation(.easeInOut(duration: 0.14)) {
            didCopyEndpoint = true
        }
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            withAnimation(.easeInOut(duration: 0.18)) {
                didCopyEndpoint = false
            }
        }
    }

    private func flashReplyCopied() {
        withAnimation(.easeInOut(duration: 0.14)) {
            didCopyReply = true
        }
        Task {
            try? await Task.sleep(nanoseconds: 1_500_000_000)
            withAnimation(.easeInOut(duration: 0.18)) {
                didCopyReply = false
            }
        }
    }
}
