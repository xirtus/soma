import Foundation

public struct LocalizedStrings: Sendable {
    public let appTitle: String
    public let brandShort: String
    public let statusStopped: String
    public let statusStarting: String
    public let statusRunning: String
    public let statusError: String
    public let powerLive: String
    public let powerWarm: String
    public let powerOff: String
    public let startRig: String
    public let stopRig: String
    public let systemEndpoint: String
    public let apiOut: String
    public let copyURL: String
    public let copyExport: String
    public let copied: String
    public let rigPreset: String
    public let presetLocalZebra: String
    public let presetSomaDaemon: String
    public let presetRemoteVLLM: String
    public let presetOllama: String
    public let presetCustom: String
    public let healthOnline: String
    public let healthOffline: String
    public let healthChecking: String
    public let refreshHealth: String
    public let metricTokPerSec: String
    public let metricCritic: String
    public let metricVRAM: String
    public let metricBudget: String
    public let bundleLabel: String
    public let readyOnPrefix: String
    public let miniChatTitle: String
    public let chatPlaceholder: String
    public let send: String
    public let clear: String
    public let copyReply: String
    public let quickLaunch: String
    public let openVegavis: String
    public let openFnords: String
    public let footerFnords: String
    public let footerStudio: String
    public let settings: String
    public let quit: String
    public let binaryNotFound: String
    public let language: String
    public let tabGeneral: String
    public let tabPaths: String
    public let tabLogs: String
    public let apiKeyEnvLabel: String
    public let apiKeyEnvHint: String
    public let modelOverride: String
    public let customURL: String
    public let remoteURL: String
    public let localRigComponents: String
    public let launchZebra: String
    public let launchDaemon: String
    public let clearLogs: String
    public let copyLogs: String
    public let noLogsYet: String

    public func allValues() -> [String: String] {
        [
            "appTitle": appTitle,
            "brandShort": brandShort,
            "statusStopped": statusStopped,
            "statusStarting": statusStarting,
            "statusRunning": statusRunning,
            "statusError": statusError,
            "powerLive": powerLive,
            "powerWarm": powerWarm,
            "powerOff": powerOff,
            "startRig": startRig,
            "stopRig": stopRig,
            "systemEndpoint": systemEndpoint,
            "apiOut": apiOut,
            "copyURL": copyURL,
            "copyExport": copyExport,
            "copied": copied,
            "rigPreset": rigPreset,
            "presetLocalZebra": presetLocalZebra,
            "presetSomaDaemon": presetSomaDaemon,
            "presetRemoteVLLM": presetRemoteVLLM,
            "presetOllama": presetOllama,
            "presetCustom": presetCustom,
            "healthOnline": healthOnline,
            "healthOffline": healthOffline,
            "healthChecking": healthChecking,
            "refreshHealth": refreshHealth,
            "metricTokPerSec": metricTokPerSec,
            "metricCritic": metricCritic,
            "metricVRAM": metricVRAM,
            "metricBudget": metricBudget,
            "bundleLabel": bundleLabel,
            "readyOnPrefix": readyOnPrefix,
            "miniChatTitle": miniChatTitle,
            "chatPlaceholder": chatPlaceholder,
            "send": send,
            "clear": clear,
            "copyReply": copyReply,
            "quickLaunch": quickLaunch,
            "openVegavis": openVegavis,
            "openFnords": openFnords,
            "footerFnords": footerFnords,
            "footerStudio": footerStudio,
            "settings": settings,
            "quit": quit,
            "binaryNotFound": binaryNotFound,
            "language": language,
            "tabGeneral": tabGeneral,
            "tabPaths": tabPaths,
            "tabLogs": tabLogs,
            "apiKeyEnvLabel": apiKeyEnvLabel,
            "apiKeyEnvHint": apiKeyEnvHint,
            "modelOverride": modelOverride,
            "customURL": customURL,
            "remoteURL": remoteURL,
            "localRigComponents": localRigComponents,
            "launchZebra": launchZebra,
            "launchDaemon": launchDaemon,
            "clearLogs": clearLogs,
            "copyLogs": copyLogs,
            "noLogsYet": noLogsYet
        ]
    }

    public func presetLabel(_ preset: RigPreset) -> String {
        switch preset {
        case .localZebra: return presetLocalZebra
        case .somaDaemon: return presetSomaDaemon
        case .remoteVLLM: return presetRemoteVLLM
        case .ollama: return presetOllama
        case .custom: return presetCustom
        }
    }
}

public enum Localization {
    public static func strings(for language: AppLanguage) -> LocalizedStrings {
        switch language.resolved() {
        case .es: return es
        case .ja: return ja
        case .fr: return fr
        case .de: return de
        case .zh: return zh
        case .en, .system: return en
        }
    }

    public static let en = LocalizedStrings(
        appTitle: "SomaBar",
        brandShort: "Soma",
        statusStopped: "Stopped",
        statusStarting: "Starting…",
        statusRunning: "Running",
        statusError: "Error",
        powerLive: "LIVE",
        powerWarm: "WARM",
        powerOff: "OFF",
        startRig: "Start Local Rig",
        stopRig: "Stop Local Rig",
        systemEndpoint: "System Endpoint",
        apiOut: "API OUT",
        copyURL: "Copy URL",
        copyExport: "Copy OPENAI_BASE_URL",
        copied: "Copied",
        rigPreset: "Rig Preset",
        presetLocalZebra: "Local Zebra (M5)",
        presetSomaDaemon: "Soma Daemon",
        presetRemoteVLLM: "Remote A100/vLLM",
        presetOllama: "Ollama",
        presetCustom: "Custom",
        healthOnline: "Online",
        healthOffline: "Offline",
        healthChecking: "Checking…",
        refreshHealth: "Refresh",
        metricTokPerSec: "Tok/s",
        metricCritic: "Critic",
        metricVRAM: "VRAM",
        metricBudget: "Budget",
        bundleLabel: "Bundle",
        readyOnPrefix: "Ready on",
        miniChatTitle: "Mini Chat",
        chatPlaceholder: "Ask Soma…",
        send: "Send",
        clear: "Clear",
        copyReply: "Copy",
        quickLaunch: "Quick Launch",
        openVegavis: "Open Vegavis",
        openFnords: "Open Fnords UI",
        footerFnords: "Fnords",
        footerStudio: "Studio",
        settings: "Settings…",
        quit: "Quit SomaBar",
        binaryNotFound: "Not found",
        language: "Language",
        tabGeneral: "General",
        tabPaths: "Binaries",
        tabLogs: "Logs",
        apiKeyEnvLabel: "API Key Env Var",
        apiKeyEnvHint: "Reads Bearer token from this environment variable. Raw secrets are never saved.",
        modelOverride: "Model Override",
        customURL: "Custom Base URL",
        remoteURL: "Remote A100/vLLM URL",
        localRigComponents: "Local Rig Processes",
        launchZebra: "Start zebra serve",
        launchDaemon: "Start soma-daemon",
        clearLogs: "Clear Logs",
        copyLogs: "Copy Logs",
        noLogsYet: "No process output yet."
    )

    public static let es = LocalizedStrings(
        appTitle: "SomaBar",
        brandShort: "Soma",
        statusStopped: "Detenido",
        statusStarting: "Iniciando…",
        statusRunning: "En ejecución",
        statusError: "Error",
        powerLive: "VIVO",
        powerWarm: "LISTO",
        powerOff: "OFF",
        startRig: "Iniciar rig local",
        stopRig: "Detener rig local",
        systemEndpoint: "Endpoint del sistema",
        apiOut: "API OUT",
        copyURL: "Copiar URL",
        copyExport: "Copiar OPENAI_BASE_URL",
        copied: "Copiado",
        rigPreset: "Perfil del rig",
        presetLocalZebra: "Zebra local (M5)",
        presetSomaDaemon: "Soma Daemon",
        presetRemoteVLLM: "A100/vLLM remoto",
        presetOllama: "Ollama",
        presetCustom: "Personalizado",
        healthOnline: "En línea",
        healthOffline: "Sin conexión",
        healthChecking: "Comprobando…",
        refreshHealth: "Actualizar",
        metricTokPerSec: "Tok/s",
        metricCritic: "Crítico",
        metricVRAM: "VRAM",
        metricBudget: "Presup.",
        bundleLabel: "Paquete",
        readyOnPrefix: "Listo en",
        miniChatTitle: "Mini chat",
        chatPlaceholder: "Pregunta a Soma…",
        send: "Enviar",
        clear: "Limpiar",
        copyReply: "Copiar",
        quickLaunch: "Acceso rápido",
        openVegavis: "Abrir Vegavis",
        openFnords: "Abrir Fnords UI",
        footerFnords: "Fnords",
        footerStudio: "Studio",
        settings: "Ajustes…",
        quit: "Salir de SomaBar",
        binaryNotFound: "No encontrado",
        language: "Idioma",
        tabGeneral: "General",
        tabPaths: "Binarios",
        tabLogs: "Registros",
        apiKeyEnvLabel: "Variable de entorno API Key",
        apiKeyEnvHint: "Lee el token Bearer de esta variable. Nunca se guardan secretos sin cifrar.",
        modelOverride: "Modelo personalizado",
        customURL: "URL base personalizada",
        remoteURL: "URL remota A100/vLLM",
        localRigComponents: "Procesos locales",
        launchZebra: "Iniciar zebra serve",
        launchDaemon: "Iniciar soma-daemon",
        clearLogs: "Limpiar registros",
        copyLogs: "Copiar registros",
        noLogsYet: "Aún no hay salida de procesos."
    )

    public static let ja = LocalizedStrings(
        appTitle: "SomaBar",
        brandShort: "Soma",
        statusStopped: "停止中",
        statusStarting: "起動中…",
        statusRunning: "稼働中",
        statusError: "エラー",
        powerLive: "LIVE",
        powerWarm: "待機",
        powerOff: "OFF",
        startRig: "ローカルリグを起動",
        stopRig: "ローカルリグを停止",
        systemEndpoint: "システムエンドポイント",
        apiOut: "API OUT",
        copyURL: "URLをコピー",
        copyExport: "OPENAI_BASE_URLをコピー",
        copied: "コピー完了",
        rigPreset: "リグプリセット",
        presetLocalZebra: "ローカル Zebra (M5)",
        presetSomaDaemon: "Soma Daemon",
        presetRemoteVLLM: "リモート A100/vLLM",
        presetOllama: "Ollama",
        presetCustom: "カスタム",
        healthOnline: "オンライン",
        healthOffline: "オフライン",
        healthChecking: "確認中…",
        refreshHealth: "更新",
        metricTokPerSec: "Tok/s",
        metricCritic: "評価",
        metricVRAM: "VRAM",
        metricBudget: "予算",
        bundleLabel: "バンドル",
        readyOnPrefix: "待機中:",
        miniChatTitle: "ミニチャット",
        chatPlaceholder: "Somaに質問…",
        send: "送信",
        clear: "クリア",
        copyReply: "コピー",
        quickLaunch: "クイック起動",
        openVegavis: "Vegavisを開く",
        openFnords: "Fnords UIを開く",
        footerFnords: "Fnords",
        footerStudio: "Studio",
        settings: "設定…",
        quit: "SomaBarを終了",
        binaryNotFound: "未検出",
        language: "言語",
        tabGeneral: "一般",
        tabPaths: "バイナリ",
        tabLogs: "ログ",
        apiKeyEnvLabel: "APIキー環境変数名",
        apiKeyEnvHint: "指定した環境変数からBearerトークンを読み込みます。秘密値は保存されません。",
        modelOverride: "モデル指定",
        customURL: "カスタムベースURL",
        remoteURL: "リモート A100/vLLM URL",
        localRigComponents: "ローカルプロセス",
        launchZebra: "zebra serveを起動",
        launchDaemon: "soma-daemonを起動",
        clearLogs: "ログをクリア",
        copyLogs: "ログをコピー",
        noLogsYet: "プロセス出力はまだありません。"
    )

    public static let fr = LocalizedStrings(
        appTitle: "SomaBar",
        brandShort: "Soma",
        statusStopped: "Arrêté",
        statusStarting: "Démarrage…",
        statusRunning: "En cours",
        statusError: "Erreur",
        powerLive: "LIVE",
        powerWarm: "PRÊT",
        powerOff: "OFF",
        startRig: "Démarrer le rig local",
        stopRig: "Arrêter le rig local",
        systemEndpoint: "Point de terminaison",
        apiOut: "API OUT",
        copyURL: "Copier l'URL",
        copyExport: "Copier OPENAI_BASE_URL",
        copied: "Copié",
        rigPreset: "Profil du rig",
        presetLocalZebra: "Zebra local (M5)",
        presetSomaDaemon: "Soma Daemon",
        presetRemoteVLLM: "A100/vLLM distant",
        presetOllama: "Ollama",
        presetCustom: "Personnalisé",
        healthOnline: "En ligne",
        healthOffline: "Hors ligne",
        healthChecking: "Vérification…",
        refreshHealth: "Actualiser",
        metricTokPerSec: "Tok/s",
        metricCritic: "Critique",
        metricVRAM: "VRAM",
        metricBudget: "Budget",
        bundleLabel: "Bundle",
        readyOnPrefix: "Prêt sur",
        miniChatTitle: "Mini chat",
        chatPlaceholder: "Demander à Soma…",
        send: "Envoyer",
        clear: "Effacer",
        copyReply: "Copier",
        quickLaunch: "Lancement rapide",
        openVegavis: "Ouvrir Vegavis",
        openFnords: "Ouvrir Fnords UI",
        footerFnords: "Fnords",
        footerStudio: "Studio",
        settings: "Réglages…",
        quit: "Quitter SomaBar",
        binaryNotFound: "Introuvable",
        language: "Langue",
        tabGeneral: "Général",
        tabPaths: "Binaires",
        tabLogs: "Journaux",
        apiKeyEnvLabel: "Variable d'env clé API",
        apiKeyEnvHint: "Lit le jeton Bearer depuis cette variable. Aucun secret brut n'est stocké.",
        modelOverride: "Modèle forcé",
        customURL: "URL de base personnalisée",
        remoteURL: "URL distante A100/vLLM",
        localRigComponents: "Processus locaux",
        launchZebra: "Lancer zebra serve",
        launchDaemon: "Lancer soma-daemon",
        clearLogs: "Effacer les journaux",
        copyLogs: "Copier les journaux",
        noLogsYet: "Aucune sortie de processus."
    )

    public static let de = LocalizedStrings(
        appTitle: "SomaBar",
        brandShort: "Soma",
        statusStopped: "Gestoppt",
        statusStarting: "Startet…",
        statusRunning: "Läuft",
        statusError: "Fehler",
        powerLive: "LIVE",
        powerWarm: "WARM",
        powerOff: "AUS",
        startRig: "Lokales Rig starten",
        stopRig: "Lokales Rig stoppen",
        systemEndpoint: "System-Endpunkt",
        apiOut: "API OUT",
        copyURL: "URL kopieren",
        copyExport: "OPENAI_BASE_URL kopieren",
        copied: "Kopiert",
        rigPreset: "Rig-Voreinstellung",
        presetLocalZebra: "Lokales Zebra (M5)",
        presetSomaDaemon: "Soma Daemon",
        presetRemoteVLLM: "Remote A100/vLLM",
        presetOllama: "Ollama",
        presetCustom: "Benutzerdefiniert",
        healthOnline: "Online",
        healthOffline: "Offline",
        healthChecking: "Prüfe…",
        refreshHealth: "Aktualisieren",
        metricTokPerSec: "Tok/s",
        metricCritic: "Kritik",
        metricVRAM: "VRAM",
        metricBudget: "Budget",
        bundleLabel: "Bundle",
        readyOnPrefix: "Bereit auf",
        miniChatTitle: "Mini-Chat",
        chatPlaceholder: "Soma fragen…",
        send: "Senden",
        clear: "Leeren",
        copyReply: "Kopieren",
        quickLaunch: "Schnellstart",
        openVegavis: "Vegavis öffnen",
        openFnords: "Fnords UI öffnen",
        footerFnords: "Fnords",
        footerStudio: "Studio",
        settings: "Einstellungen…",
        quit: "SomaBar beenden",
        binaryNotFound: "Nicht gefunden",
        language: "Sprache",
        tabGeneral: "Allgemein",
        tabPaths: "Binärdateien",
        tabLogs: "Protokolle",
        apiKeyEnvLabel: "API-Key Umgebungsvariable",
        apiKeyEnvHint: "Liest Bearer-Token aus dieser Variable. Klartext-Secrets werden nie gespeichert.",
        modelOverride: "Modell-Überschreibung",
        customURL: "Eigene Basis-URL",
        remoteURL: "Remote A100/vLLM URL",
        localRigComponents: "Lokale Prozesse",
        launchZebra: "zebra serve starten",
        launchDaemon: "soma-daemon starten",
        clearLogs: "Protokolle leeren",
        copyLogs: "Protokolle kopieren",
        noLogsYet: "Noch keine Prozessausgabe."
    )

    public static let zh = LocalizedStrings(
        appTitle: "SomaBar",
        brandShort: "Soma",
        statusStopped: "已停止",
        statusStarting: "正在启动…",
        statusRunning: "运行中",
        statusError: "错误",
        powerLive: "在线",
        powerWarm: "待命",
        powerOff: "关闭",
        startRig: "启动本地节点",
        stopRig: "停止本地节点",
        systemEndpoint: "系统端点",
        apiOut: "API OUT",
        copyURL: "复制 URL",
        copyExport: "复制 OPENAI_BASE_URL",
        copied: "已复制",
        rigPreset: "节点预设",
        presetLocalZebra: "本地 Zebra (M5)",
        presetSomaDaemon: "Soma Daemon",
        presetRemoteVLLM: "远程 A100/vLLM",
        presetOllama: "Ollama",
        presetCustom: "自定义",
        healthOnline: "在线",
        healthOffline: "离线",
        healthChecking: "检查中…",
        refreshHealth: "刷新",
        metricTokPerSec: "Tok/s",
        metricCritic: "评分",
        metricVRAM: "VRAM",
        metricBudget: "预算",
        bundleLabel: "Bundle",
        readyOnPrefix: "就绪于",
        miniChatTitle: "迷你对话",
        chatPlaceholder: "询问 Soma…",
        send: "发送",
        clear: "清空",
        copyReply: "复制",
        quickLaunch: "快捷启动",
        openVegavis: "打开 Vegavis",
        openFnords: "打开 Fnords UI",
        footerFnords: "Fnords",
        footerStudio: "Studio",
        settings: "设置…",
        quit: "退出 SomaBar",
        binaryNotFound: "未找到",
        language: "语言",
        tabGeneral: "通用",
        tabPaths: "可执行文件",
        tabLogs: "日志",
        apiKeyEnvLabel: "API 密钥环境变量",
        apiKeyEnvHint: "从此环境变量读取 Bearer 令牌，绝不保存明文密钥。",
        modelOverride: "模型覆盖",
        customURL: "自定义基础 URL",
        remoteURL: "远程 A100/vLLM URL",
        localRigComponents: "本地进程",
        launchZebra: "启动 zebra serve",
        launchDaemon: "启动 soma-daemon",
        clearLogs: "清空日志",
        copyLogs: "复制日志",
        noLogsYet: "暂无进程输出。"
    )
}
