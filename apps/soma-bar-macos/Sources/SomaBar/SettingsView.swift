import SwiftUI

private enum SettingsTab: String, CaseIterable, Identifiable {
    case general
    case paths
    case logs

    var id: String { rawValue }
}

public struct SettingsView: View {
    @ObservedObject var state: AppState
    @ObservedObject var processManager: ProcessManager
    @State private var selectedTab: SettingsTab = .general

    public init(state: AppState) {
        self.state = state
        self.processManager = state.processManager
    }

    private var s: LocalizedStrings { state.strings }

    public var body: some View {
        VStack(spacing: 12) {
            customHeader
            Group {
                switch selectedTab {
                case .general: generalTab
                case .paths: pathsTab
                case .logs: logsTab
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .padding(16)
        .frame(width: 520, height: 450)
        .liquidGlassPanel(cornerRadius: 20, glowColor: .accentColor)
        .preferredColorScheme(state.preferredColorScheme)
    }

    private var customHeader: some View {
        HStack(spacing: 10) {
            HStack(spacing: 7) {
                Image(systemName: "slider.horizontal.3")
                    .font(.system(size: 13, weight: .bold))
                    .foregroundColor(.accentColor)
                Text(s.appTitle)
                    .font(SomaFont.sans(14, weight: .bold))
                    .tracking(-0.2)
            }

            Spacer()

            HStack(spacing: 4) {
                ForEach(SettingsTab.allCases) { tab in
                    let isSelected = selectedTab == tab
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) {
                            selectedTab = tab
                        }
                    } label: {
                        Label(tabLabel(tab), systemImage: tabSymbol(tab))
                            .font(SomaFont.sans(10.5, weight: .bold))
                            .padding(.horizontal, 10)
                            .padding(.vertical, 6)
                            .liquidGlassTile(isActive: isSelected, accent: .accentColor, cornerRadius: 9)
                    }
                    .buttonStyle(.plain)
                }
            }
        }
        .padding(.bottom, 2)
    }

    private var generalTab: some View {
        ScrollView {
            VStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle("Interface")
                    HStack {
                        Text(s.language)
                            .font(SomaFont.sans(12, weight: .semibold))
                        Spacer()
                        Picker("", selection: $state.config.language) {
                            ForEach(AppLanguage.allCases) { lang in
                                Text("\(lang.displayName) (\(lang.badge))").tag(lang)
                            }
                        }
                        .labelsHidden()
                        .frame(width: 190)
                    }
                    HStack {
                        Text("Theme")
                            .font(SomaFont.sans(12, weight: .semibold))
                        Spacer()
                        Picker("", selection: $state.config.theme) {
                            Text("System").tag(AppTheme.system)
                            Text("Dark").tag(AppTheme.dark)
                            Text("Light").tag(AppTheme.light)
                        }
                        .pickerStyle(.segmented)
                        .frame(width: 190)
                    }
                }
                .padding(12)
                .liquidGlassTile(cornerRadius: 14)

                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle(s.rigPreset)
                    labeledField(s.remoteURL, text: $state.config.remoteVLLMBaseURL)
                    labeledField(s.customURL, text: $state.config.customBaseURL)
                    labeledField(s.modelOverride, text: $state.config.modelOverride)
                    labeledField(s.apiKeyEnvLabel, text: $state.config.apiKeyEnvVarName)
                    Text(s.apiKeyEnvHint)
                        .font(SomaFont.sans(10, weight: .medium))
                        .foregroundColor(.secondary)
                }
                .padding(12)
                .liquidGlassTile(cornerRadius: 14)

                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle(s.localRigComponents)
                    Toggle(s.launchZebra, isOn: $state.config.launchZebraWithRig)
                        .font(SomaFont.sans(12, weight: .semibold))
                    HStack {
                        Text("Zebra Port")
                            .font(SomaFont.sans(12, weight: .semibold))
                        Spacer()
                        Stepper("\(state.config.zebraPort)", value: $state.config.zebraPort, in: 1024...65535)
                            .font(SomaFont.mono(11.5, weight: .semibold))
                    }
                    labeledField("Zebra Model Arg", text: $state.config.zebraModelArg)
                    Toggle(s.launchDaemon, isOn: $state.config.launchDaemonWithRig)
                        .font(SomaFont.sans(12, weight: .semibold))
                    labeledField("Daemon Bundle", text: $state.config.daemonBundlePath)
                    labeledField("Daemon Bind", text: $state.config.daemonBindAddress)
                }
                .padding(12)
                .liquidGlassTile(cornerRadius: 14)
            }
        }
    }

    private var pathsTab: some View {
        ScrollView {
            VStack(spacing: 10) {
                VStack(alignment: .leading, spacing: 10) {
                    HStack {
                        sectionTitle("Discovered Binaries")
                        Spacer()
                        Button(s.refreshHealth) {
                            processManager.refreshBinaries(config: state.config)
                        }
                        .font(SomaFont.sans(10.5, weight: .bold))
                        .buttonStyle(.plain)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .liquidGlassTile(cornerRadius: 8)
                    }
                    binaryRow(name: "zebra", discovered: processManager.binaries.zebra, overrideBinding: $state.config.zebraBinaryOverride)
                    binaryRow(name: "soma-daemon", discovered: processManager.binaries.somaDaemon, overrideBinding: $state.config.daemonBinaryOverride)
                    binaryRow(name: "fnords", discovered: processManager.binaries.fnords, overrideBinding: $state.config.fnordsBinaryOverride)
                    binaryRow(name: "vegavis-desktop", discovered: processManager.binaries.vegavisDesktop, overrideBinding: $state.config.vegavisBinaryOverride)
                }
                .padding(12)
                .liquidGlassTile(cornerRadius: 14)

                VStack(alignment: .leading, spacing: 8) {
                    sectionTitle("Fnords UI")
                    labeledField("Recipes Dir", text: $state.config.recipesDir)
                }
                .padding(12)
                .liquidGlassTile(cornerRadius: 14)
            }
        }
    }

    private var logsTab: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                sectionTitle(s.tabLogs)
                Spacer()
                Button(s.copyLogs) {
                    state.copyToPasteboard(processManager.formattedLogs)
                }
                .font(SomaFont.sans(10.5, weight: .bold))
                .buttonStyle(.plain)
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .liquidGlassTile(cornerRadius: 8)
                .disabled(processManager.logs.isEmpty)

                Button(s.clearLogs) {
                    processManager.clearLogs()
                }
                .font(SomaFont.sans(10.5, weight: .bold))
                .buttonStyle(.plain)
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .liquidGlassTile(cornerRadius: 8)
                .disabled(processManager.logs.isEmpty)
            }

            ScrollView {
                if processManager.logs.isEmpty {
                    Text(s.noLogsYet)
                        .font(SomaFont.sans(11.5, weight: .medium))
                        .foregroundColor(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                } else {
                    Text(processManager.formattedLogs)
                        .font(SomaFont.mono(10.5, weight: .medium))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(10)
                }
            }
            .liquidGlassTile(cornerRadius: 14)
        }
    }

    private func sectionTitle(_ title: String) -> some View {
        Text(title)
            .font(SomaFont.sans(10.5, weight: .bold))
            .tracking(0.35)
            .textCase(.uppercase)
            .foregroundColor(.secondary)
    }

    private func labeledField(_ label: String, text: Binding<String>) -> some View {
        HStack(spacing: 10) {
            Text(label)
                .font(SomaFont.sans(11.5, weight: .semibold))
                .frame(width: 145, alignment: .leading)
            TextField("", text: text)
                .textFieldStyle(.plain)
                .font(SomaFont.mono(11, weight: .medium))
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
    }

    private func binaryRow(name: String, discovered: String?, overrideBinding: Binding<String>) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(name)
                    .font(SomaFont.mono(11.5, weight: .semibold))
                Spacer()
                Text(discovered ?? s.binaryNotFound)
                    .font(SomaFont.sans(10.5, weight: .semibold))
                    .foregroundColor(discovered == nil ? .secondary : .green)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
            TextField("Override path (optional)", text: overrideBinding)
                .textFieldStyle(.plain)
                .font(SomaFont.mono(10.5, weight: .medium))
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
    }

    private func tabLabel(_ tab: SettingsTab) -> String {
        switch tab {
        case .general: return s.tabGeneral
        case .paths: return s.tabPaths
        case .logs: return s.tabLogs
        }
    }

    private func tabSymbol(_ tab: SettingsTab) -> String {
        switch tab {
        case .general: return "gearshape.fill"
        case .paths: return "folder.fill"
        case .logs: return "doc.text.fill"
        }
    }
}
