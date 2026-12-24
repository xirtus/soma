# Vegavis Desktop

Cross-platform SwiftUI-styled Rust desktop & mini tray companion for **Vegavis**, **Zebra**, **Soma**, and **Fnords**.

This crate is its own standalone Cargo workspace (`[workspace]` in `Cargo.toml`) and links directly to `soma-core` (`path = "../../crates/soma-core", features = ["std"]`) for pure-Rust `.soma` bundle verification, epoch inspection, and atomic rollback.

## Features

- **Dual-Mode Interface**
  - **Mini / Tray Mode (`--mini`, ~380×580)**: status pill, active epoch chip, 1-click Start/Stop Local Rig, system endpoint sharing (`Copy URL`, `Copy env`), quick chat, and footer launchers.
  - **Full Vegavis Mode (`--full`, ~1080×720)**: macOS-style sidebar with **Chat** (including live `soma_telemetry` chips), **Rigs & Ports**, **Soma Bundle**, **Fnords**, and **Settings**.
- **Liquid Glass & Typography** (`src/theme.rs`): borderless rounded Liquid Glass shell (no OS title/top bar, draggable top chrome strip, custom vector icons, specular hairline rims, adaptive `System`, `Light`, and `Dark` modes), embedded SIL OFL **Geist Sans** (`Medium` default, `SemiBold`, `Bold`) and **Geist Mono Medium** (`assets/fonts/`, `OFL.txt`), WCAG-verified contrast, and best-effort OS CJK fallback font loading.
- **6-Language Localization** (`src/i18n.rs`): `en`, `es`, `ja`, `fr`, `de`, `zh` with automatic detection from `LC_ALL`, `LANG`, `LANGUAGE` and instant in-app switching.
- **Real Local Process Manager & Non-Blocking HTTP Client** (`src/runtime.rs`): auto-discovers `zebra`, `soma-daemon`, and `fnords` across `PATH`, `~/.local/bin`, `../../target/release`, and `../../dist`; streams stdout/stderr into a ring buffer; cleans up child processes on exit.
- **Pure-Rust `.soma` Integration** (`src/soma_view.rs`): verifies bundles, displays active epoch, parent chain, crafts, handbooks, journal entries, and supports two-step confirmed atomic rollback via `soma_core::epoch::rollback`.

## Build & Run

```bash
cd release-prep/apps/vegavis-desktop
cargo test
cargo build --release
./target/release/vegavis-desktop --self-test
./target/release/vegavis-desktop --full
./target/release/vegavis-desktop --mini --lang ja
```

### CLI Options

| Flag | Description |
| --- | --- |
| `--mini` | Launch in compact Mini / Tray popover mode (~380×580) |
| `--full` | Launch in full Vegavis desktop workspace (~1080×720) |
| `--lang <code>` | Override UI language (`en`, `es`, `ja`, `fr`, `de`, `zh`) |
| `--bundle <path>` | Open a `.soma` bundle directory on launch |
| `--url <url>` | Override OpenAI-compatible base URL |
| `--self-test` | Run headless config/i18n/theme check and exit 0 |
| `-h`, `--help` | Print help and exit |
| `-V`, `--version` | Print version and exit |

## Config File Locations

- **macOS**: `~/Library/Application Support/vegavis-desktop/config.json`
- **Linux**: `${XDG_CONFIG_HOME:-~/.config}/vegavis-desktop/config.json`
- **Windows**: `%APPDATA%\vegavis-desktop\config.json`

## Optional System Tray Feature & Platform Dependencies

Enable the optional `tray-icon` dependency with:

```bash
cargo build --release --features system-tray
```

### Platform Runtime / Build Dependencies

- **macOS**: No extra system packages required (default build uses `glow` + Cocoa/AppKit).
- **Linux (Debian / Ubuntu)**:
  - Base GUI: `libx11-dev libxcursor-dev libxrandr-dev libxi-dev libgl1-mesa-dev libwayland-dev libxkbcommon-dev`
  - With `--features system-tray`: `libgtk-3-dev libayatana-appindicator3-dev`
  - CJK fonts (optional, for `ja`/`zh`): `fonts-noto-cjk`
- **Linux (Arch)**:
  - Base GUI: `libx11 libxcursor libxrandr libxi mesa wayland libxkbcommon`
  - With `--features system-tray`: `gtk3 libayatana-appindicator`
  - CJK fonts (optional, for `ja`/`zh`): `noto-fonts-cjk`
- **Windows**: No extra system packages required (uses standard Win32 + OpenGL; CJK falls back to `msyh.ttc` / `YuGothM.ttc`).
