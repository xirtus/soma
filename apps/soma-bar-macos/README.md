# SomaBar (macOS Menu-Bar App)

Lightweight native SwiftUI `MenuBarExtra` companion for **Soma**, built with Swift Package Manager
(zero Xcode project required) targeting **macOS 13+**.

## Features

- **Liquid Glass & Geist Sans UI**: frameless translucent glass popover (`.ultraThinMaterial` + specular hairline borders on macOS 13–25, native `.glassEffect` on macOS 26+) with bundled OFL Geist fonts (`Geist-Medium`, `Geist-SemiBold`, `Geist-Bold`, `GeistMono-Medium`, registered via `CTFontManagerRegisterFontsForURL`, with clean SF fallback).
- **1-click Local Rig control**: starts/stops `zebra serve` and/or `soma-daemon` with clean shutdown on quit.
- **System Endpoint card**: displays the active OpenAI-compatible URL (e.g. `http://127.0.0.1:8080/v1`) with 1-click **Copy URL** and **Copy `OPENAI_BASE_URL`** actions.
- **Rig Presets**: Local Zebra (`:8080/v1`), Soma Daemon (`:8088/v1`), Remote A100/vLLM, Ollama (`:11434/v1`), and Custom.
- **Optional Bearer auth**: reads API keys only from a user-specified environment variable name (never stores raw secrets in `UserDefaults`).
- **Mini Chat**: quick `/v1/chat/completions` prompt/reply popover with copy & clear.
- **Quick Launchers**: launches `vegavis-desktop` and `fnords ui` when discovered on `PATH`, `~/.local/bin`, `/opt/homebrew/bin`, app bundle `Resources/`, or overridden in Settings.
- **6 Languages**: English (`en`), Spanish (`es`), Japanese (`ja`), French (`fr`), German (`de`), and Chinese (`zh`), auto-detected from `Locale.preferredLanguages` with an in-app override badge.

## Build & Test

```sh
cd apps/soma-bar-macos
swift build -c release
swift test
./.build/release/SomaBar --self-test
```

## Bundle as `SomaBar.app`

```sh
mkdir -p SomaBar.app/Contents/MacOS SomaBar.app/Contents/Resources
cp .build/release/SomaBar SomaBar.app/Contents/MacOS/SomaBar
cat > SomaBar.app/Contents/Info.plist <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>SomaBar</string>
  <key>CFBundleDisplayName</key><string>SomaBar</string>
  <key>CFBundleIdentifier</key><string>ai.soma.SomaBar</string>
  <key>CFBundleVersion</key><string>0.1.0</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleExecutable</key><string>SomaBar</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>LSUIElement</key><true/>
</dict>
</plist>
PLIST
open SomaBar.app
```

> **Note:** Local builds and GitHub Actions artifacts are unsigned (`ad-hoc` or unsigned). For distribution outside Gatekeeper warnings, sign with a Developer ID certificate (`codesign`) and notarize with `xcrun notarytool`.
